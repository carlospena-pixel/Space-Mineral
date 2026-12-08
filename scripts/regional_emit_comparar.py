"""Compara logistica y XGBoost con y sin EMIT, solo en ventanas con EMIT.

- Mismos 5 folds por grupo que `regional_dl.py` (misma funcion `preparar`).
- Mismo conjunto de pixeles para las dos variantes: solo pixeles donde las 17
  features de Sentinel-2 + DEM y las 11 de EMIT son finitas, tanto para
  entrenar como para evaluar. Asi la diferencia sale de las features, no del
  area.
- La prueba final no se carga.

Uso:
    python scripts/regional_emit_comparar.py

Salidas:
    outputs/regional/emit_comparacion.csv
    outputs/regional/emit_comparacion_por_ventana.csv
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import regional_dl as R  # noqa: E402

from mineralmap.algorithms.supervised import (
    LogisticDetector,
    XGBoostDetector,
)  # noqa: E402
from mineralmap.regional import evaluacion as ev  # noqa: E402
from mineralmap.regional.emit import NOMBRES_EMIT  # noqa: E402

OUT = "outputs/regional"
RADIO = 10_000.0


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def ruta_emit(info):
    return info.ruta[:-4] + "_emit.npz"


def cargar_conjunto(info):
    d = ev.cargar(info.ruta)
    with np.load(ruta_emit(info)) as z:
        emit = z["emit"]
    cubo = np.concatenate([d["cubo"], emit]).astype(np.float32)
    d["cubo"] = cubo
    d["con_emit"] = np.all(np.isfinite(emit), axis=0)
    return d


def muestrear(info, rng, max_pos=3000, max_neg=30000):
    d = cargar_conjunto(info)
    lab = d["etiqueta"].copy()
    lab[~(d["con_emit"] & np.all(np.isfinite(d["cubo"]), axis=0))] = 255
    v = info.ventana
    px, py = v.coords_pixeles()
    idx, ys = [], []
    for clase, tope in ((1, max_pos), (0, max_neg)):
        i = np.flatnonzero(lab.ravel() == clase)
        if len(i) > tope:
            i = rng.choice(i, tope, replace=False)
        idx.append(i)
        ys.append(np.full(len(i), clase, np.int8))
    idx = np.concatenate(idx)
    if len(idx) == 0:
        return None
    n = d["cubo"].shape[0]
    df = pd.DataFrame(
        d["cubo"].reshape(n, -1)[:, idx].T, columns=[f"f{k}" for k in range(n)]
    )
    df["y"] = np.concatenate(ys)
    df["x"] = px.ravel()[idx]
    df["yy"] = py.ravel()[idx]
    df["ventana"] = info.id
    return df


def main():
    sitios, sp, infos, clave, folds = R.preparar()
    con = [i for i in infos if os.path.exists(ruta_emit(i))]
    n_grupo = sum(1 for i in con if i.tipo == "grupo")
    log(
        f"ventanas con EMIT: {len(con)} ({n_grupo} de grupo) de {len(infos)} entrenables"
    )
    propios = ev.sitios_propios()
    rng = np.random.default_rng(42)
    t = pd.concat(
        [x for x in (muestrear(i, rng) for i in con) if x is not None],
        ignore_index=True,
    )
    t = t[ev.lejos_de(t["x"], t["yy"], sp["x"], sp["y"], RADIO)]
    n_s2 = 17
    cols_s2 = [f"f{k}" for k in range(n_s2)]
    cols_all = [f"f{k}" for k in range(n_s2 + len(NOMBRES_EMIT))]
    log(f"tabla: {len(t)} pixeles, {int(t['y'].sum())} positivos")

    filas = []
    for k in R.FOLDS:
        tr = [i for i in con if folds[clave[i.id]] != k]
        va = [i for i in con if folds[clave[i.id]] == k and i.tipo == "grupo"]
        if not va:
            continue
        s_va = sitios[sitios["grupo"].isin({i.grupo for i in va})]
        tt = t[t["ventana"].isin({i.id for i in tr})]
        tt = tt[ev.lejos_de(tt["x"], tt["yy"], s_va["x"], s_va["y"], RADIO)]
        tt = ev.submuestrear(tt, 10, np.random.default_rng(k))
        if tt["y"].nunique() < 2:
            continue
        y = tt["y"].to_numpy(int)
        mods = {}
        for nom, cols in (("s2", cols_s2), ("s2+emit", cols_all)):
            X = tt[cols].to_numpy(np.float64)
            mods[f"logistica_{nom}"] = (LogisticDetector().fit_table(X, y), len(cols))
            mods[f"xgboost_{nom}"] = (
                XGBoostDetector(max_depth=4).fit_table(X, y),
                len(cols),
            )
        for info in va:
            d = cargar_conjunto(info)
            so = sitios[sitios["sitio_id"].isin(propios[info.id])]
            area = d["con_emit"] & np.all(np.isfinite(d["cubo"]), axis=0)
            d_eval = dict(d)
            d_eval["sin_dato"] = d["sin_dato"] | ~area
            h, w = area.shape
            for nombre, (m, nc) in list(mods.items()) + [("azar", (None, 0))]:
                if nombre == "azar":
                    sc = ev.puntuar(
                        "azar", d["cubo"], np.random.default_rng(hash(info.id) % 2**32)
                    )
                else:
                    sc = m.score_table(d["cubo"][:nc].reshape(nc, -1).T).reshape(h, w)
                r = ev.evaluar_mapa(sc, d_eval, info.ventana, so["x"], so["y"])
                r.update(
                    modelo=nombre,
                    fold=k,
                    grupo=info.grupo,
                    ventana=info.id,
                    frac_area_emit=float(area.mean()),
                )
                filas.append(r)
        log(
            f"fold {k}: {len(va)} ventanas de validacion, {len(y)} pixeles de entrenamiento"
        )
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(OUT, "emit_comparacion_por_ventana.csv"), index=False)
    res = ev.resumir(df)
    res["n_ventanas_emit"] = len(con)
    res["n_ventanas_grupo_emit"] = n_grupo
    orden = [
        "azar",
        "logistica_s2",
        "logistica_s2+emit",
        "xgboost_s2",
        "xgboost_s2+emit",
    ]
    res["o"] = res["modelo"].map({m: i for i, m in enumerate(orden)})
    res = res.sort_values("o").drop(columns="o")
    res.to_csv(os.path.join(OUT, "emit_comparacion.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
