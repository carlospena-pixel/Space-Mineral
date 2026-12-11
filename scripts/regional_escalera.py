"""Escalera regional con dejar un grupo fuera: azar, b11_b12, logistica, XGBoost.

Uso:
    python scripts/regional_escalera.py

Salidas:
    outputs/regional/escalera.csv            captura agregada por modelo
    outputs/regional/escalera_por_grupo.csv  una fila por modelo y grupo

La prueba final (configs/regional_split.yaml) no se toca: sus ventanas no se
usan y los pixeles a menos de 10 km de sus sitios se descartan del
entrenamiento.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from mineralmap.algorithms.supervised import LogisticDetector, XGBoostDetector
from mineralmap.regional import evaluacion as ev
from mineralmap.regional.features import NOMBRES
from mineralmap.regional.grupos import cargar_prueba_final, grupos_entrenables

RADIO_EXCL = 10_000.0
RATIO = 10


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def main():
    sitios = pd.read_csv("outputs/regional/sitios.csv")
    pf = cargar_prueba_final()
    infos = [i for i in ev.listar_ventanas() if not i.prueba_final]
    assert not any(i.grupo in pf for i in infos), "una ventana de prueba final se colo"
    entren = grupos_entrenables(sitios["grupo"].to_numpy(), pf)
    con_ventana = sorted({i.grupo for i in infos if i.tipo == "grupo"})
    entren = [g for g in entren if g in con_ventana]
    log(f"{len(infos)} ventanas utilizables, {len(entren)} grupos entrenables")

    rng = np.random.default_rng(42)
    tablas = [t for t in (ev.muestrear_ventana(i, rng) for i in infos) if t is not None]
    tabla = pd.concat(tablas, ignore_index=True)
    del tablas
    sp = sitios[sitios["prueba_final"]]
    tabla = tabla[ev.lejos_de(tabla["x"], tabla["yy"], sp["x"], sp["y"], RADIO_EXCL)]
    cols = [c for c in tabla.columns if c.startswith("f")]
    log(f"tabla: {len(tabla)} pixeles, {int(tabla['y'].sum())} positivos")

    propios = ev.sitios_propios()
    i_b11b12 = NOMBRES.index("B11_B12")
    filas = []
    for g in entren:
        t0 = time.time()
        sg = sitios[sitios["grupo"] == g]
        tr = tabla[
            (tabla["grupo"] != g)
            & ev.lejos_de(tabla["x"], tabla["yy"], sg["x"], sg["y"], RADIO_EXCL)
        ]
        tr = ev.submuestrear(tr, RATIO, np.random.default_rng(42 + int(g)))
        X, y = tr[cols].to_numpy(np.float64), tr["y"].to_numpy(int)
        modelos = {
            "azar": "azar",
            "b11_b12": i_b11b12,
            "logistica": LogisticDetector(C=1.0).fit_table(X, y),
            "xgboost": XGBoostDetector(max_depth=4).fit_table(X, y),
        }
        for info in [i for i in infos if i.grupo == g]:
            d = ev.cargar(info.ruta)
            so = sitios[sitios["sitio_id"].isin(propios[info.id])]
            for nombre, m in modelos.items():
                score = ev.puntuar(m, d["cubo"], np.random.default_rng(int(g)))
                r = ev.evaluar_mapa(score, d, info.ventana, so["x"], so["y"])
                r.update(
                    modelo=nombre,
                    grupo=int(g),
                    ventana=info.id,
                    n_train=len(y),
                    n_train_pos=int(y.sum()),
                )
                filas.append(r)
        log(
            f"grupo {g}: {time.time() - t0:.0f}s  "
            + " ".join(
                f"{f['modelo']}={f['n_capturados']}/{f['n_evaluados']}"
                for f in filas[-4:]
            )
        )

    por_grupo = pd.DataFrame(filas)
    os.makedirs("outputs/regional", exist_ok=True)
    por_grupo.to_csv("outputs/regional/escalera_por_grupo.csv", index=False)
    res = ev.resumir(por_grupo)
    res.to_csv("outputs/regional/escalera.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
