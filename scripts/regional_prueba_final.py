"""Fase 5: evaluacion UNICA del mejor modelo en los grupos de prueba final.

1. El mejor modelo se elige SOLO con outputs/regional/escalera_completa.csv
   (5 folds sin la prueba final): mayor captura; empate -> mayor AUC medio.
   El azar no participa.
2. Se reentrena con todas las ventanas entrenables (nunca las de prueba final).
3. Se puntua cada ventana de prueba final y se mide la captura de sus sitios.

Un candado (outputs/regional/prueba_final.lock) impide correrlo dos veces.

Uso:
    python scripts/regional_prueba_final.py
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

from mineralmap.algorithms.supervised import LogisticDetector, XGBoostDetector
from mineralmap.regional import evaluacion as ev
from mineralmap.regional.features import NOMBRES
from mineralmap.regional.grupos import cargar_prueba_final

OUT = "outputs/regional"
CANDADO = os.path.join(OUT, "prueba_final.lock")


def main():
    if os.path.exists(CANDADO):
        sys.exit(
            f"La prueba final ya se evaluo ({open(CANDADO).read()}). No se repite."
        )
    esc = pd.read_csv(os.path.join(OUT, "escalera_completa.csv"))
    mejor = ev.elegir_mejor(esc)
    print("mejor modelo segun la validacion cruzada:", mejor)

    sitios = pd.read_csv(os.path.join(OUT, "sitios.csv"))
    pf = cargar_prueba_final()
    todas = ev.listar_ventanas()
    entren = [i for i in todas if not i.prueba_final and i.grupo not in pf]
    prueba = [i for i in todas if i.prueba_final or i.grupo in pf]
    sp = sitios[sitios["prueba_final"]]
    propios = ev.sitios_propios()

    if mejor in ("logistica", "xgboost"):
        rng = np.random.default_rng(42)
        t = pd.concat(
            [
                x
                for x in (ev.muestrear_ventana(i, rng) for i in entren)
                if x is not None
            ],
            ignore_index=True,
        )
        t = t[ev.lejos_de(t["x"], t["yy"], sp["x"], sp["y"], 10_000.0)]
        t = ev.submuestrear(t, 10, np.random.default_rng(7))
        cols = [c for c in t.columns if c.startswith("f")]
        X, y = t[cols].to_numpy(np.float64), t["y"].to_numpy(int)
        modelo = (
            LogisticDetector() if mejor == "logistica" else XGBoostDetector(max_depth=4)
        ).fit_table(X, y)
        puntuar = lambda c: ev.puntuar(modelo, c)  # noqa: E731
        n_train = len(y)
    elif mejor == "b11_b12":
        i_b = NOMBRES.index("B11_B12")
        puntuar = lambda c: ev.puntuar(i_b, c)  # noqa: E731
        n_train = 0
    else:
        from regional_dl_final import entrenar_y_puntuador  # red: ver ese modulo

        puntuar, n_train = entrenar_y_puntuador(mejor, entren, sitios, sp)

    filas = []
    for info in prueba:
        if info.tipo != "grupo":
            continue
        d = ev.cargar(info.ruta)
        so = sitios[sitios["sitio_id"].isin(propios[info.id])]
        for nombre, fn in (
            (mejor, puntuar),
            (
                "azar",
                lambda c, s=hash(info.id) % 2**32: ev.puntuar(
                    "azar", c, np.random.default_rng(s)
                ),
            ),
        ):
            score = fn(d["cubo"])
            r = ev.evaluar_mapa(score, d, info.ventana, so["x"], so["y"])
            r.update(
                modelo=nombre,
                grupo=info.grupo,
                ventana=info.id,
                sitios=";".join(so["nombre"].astype(str)),
            )
            filas.append(r)
            if nombre == mejor:
                np.save(
                    os.path.join("data/regional", f"puntaje_final_{info.id}.npy"),
                    score.astype(np.float32),
                )
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(OUT, "prueba_final_por_ventana.csv"), index=False)
    res = ev.resumir(df)
    res["n_train"] = n_train
    res.to_csv(os.path.join(OUT, "prueba_final.csv"), index=False)
    with open(CANDADO, "w") as f:
        f.write(
            json.dumps({"modelo": mejor, "hora": time.strftime("%Y-%m-%d %H:%M:%S")})
        )
    print(df.to_string(index=False))
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
