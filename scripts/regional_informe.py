"""Genera las tablas del informe regional desde los CSV de salida.

Uso:
    python scripts/regional_informe.py   # escribe outputs/regional/tablas_informe.md

Las cifras de docs/es/resultados_regional.md se copian de este archivo
generado, nunca a mano.
"""

from __future__ import annotations

import os

import pandas as pd

OUT = "outputs/regional"
NOMBRE = {
    "azar": "Azar",
    "b11_b12": "Índice B11/B12",
    "logistica": "Logística",
    "xgboost": "XGBoost",
    "cnn1d": "CNN 1D espectral",
    "unet": "SmallUNet",
    "logistica_s2": "Logística, Sentinel-2 + DEM",
    "logistica_s2+emit": "Logística, Sentinel-2 + DEM + EMIT",
    "xgboost_s2": "XGBoost, Sentinel-2 + DEM",
    "xgboost_s2+emit": "XGBoost, Sentinel-2 + DEM + EMIT",
}


def f2(x):
    return "n/a" if pd.isna(x) else f"{x:.2f}".replace(".", ",")


def tabla_completa(df):
    filas = [
        "| Modelo | Capturados / evaluados | Captura | Lift | Rango entre folds "
        "| AUC píxeles | Captura en entrenamiento | Sobreajuste |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        ent = (
            "n/a"
            if pd.isna(r.captura_entrenamiento)
            else f"{int(r.cap_entren)}/{int(r.eval_entren)} ({f2(r.captura_entrenamiento)})"
        )
        sob = "sí" if r.sobreajuste is True or str(r.sobreajuste) == "True" else "no"
        if pd.isna(r.captura_entrenamiento):
            sob = "n/a"
        fsc = getattr(r, "folds_sobreajuste_curvas", float("nan"))
        if not pd.isna(fsc):
            sob += f" (curvas: {int(fsc)} de 5 folds)"
        filas.append(
            f"| {NOMBRE.get(r.modelo, r.modelo)} | {r.n_capturados}/{r.n_evaluados} "
            f"| {f2(r.captura)} | {f2(r.lift)} | {f2(r.captura_fold_min)} a "
            f"{f2(r.captura_fold_max)} | {f2(r.auc_medio)} | {ent} | {sob} |"
        )
    return "\n".join(filas)


def tabla_lgo(df):
    filas = [
        "| Modelo | Capturados / evaluados | Captura | Lift | AUC píxeles |",
        "|---|---|---|---|---|",
    ]
    for r in df.itertuples():
        filas.append(
            f"| {NOMBRE.get(r.modelo, r.modelo)} | {r.n_capturados}/{r.n_evaluados} "
            f"| {f2(r.captura)} | {f2(r.lift)} | {f2(r.auc_medio)} |"
        )
    return "\n".join(filas)


def main():
    partes = []
    p = os.path.join(OUT, "escalera_completa.csv")
    if os.path.exists(p):
        partes += [
            "## Escalera completa (5 folds por grupo)",
            "",
            "Fuente: `outputs/regional/escalera_completa.csv`.",
            "",
            tabla_completa(pd.read_csv(p)),
            "",
        ]
    p = os.path.join(OUT, "escalera.csv")
    if os.path.exists(p):
        partes += [
            "## Escalera de la Fase 1 (dejar un grupo fuera)",
            "",
            "Fuente: `outputs/regional/escalera.csv`.",
            "",
            tabla_lgo(pd.read_csv(p)),
            "",
        ]
    p = os.path.join(OUT, "prueba_final.csv")
    if os.path.exists(p):
        partes += [
            "## Prueba final (una sola evaluación)",
            "",
            "Fuente: `outputs/regional/prueba_final.csv` y "
            "`outputs/regional/prueba_final_por_ventana.csv`.",
            "",
            tabla_lgo(pd.read_csv(p)),
            "",
        ]
        pv = pd.read_csv(os.path.join(OUT, "prueba_final_por_ventana.csv"))
        partes += [
            "| Ventana | Sitios | Modelo | Capturados / evaluados | Inválidos "
            "| AUC píxeles |",
            "|---|---|---|---|---|---|",
        ]
        for r in pv.itertuples():
            partes.append(
                f"| {r.ventana} | {r.sitios} | {NOMBRE.get(r.modelo, r.modelo)} "
                f"| {r.n_capturados}/{r.n_evaluados} | {r.n_invalidos} | {f2(r.auc)} |"
            )
        partes.append("")
    p = os.path.join(OUT, "emit_comparacion.csv")
    if os.path.exists(p):
        e = pd.read_csv(p)
        partes += [
            "## Comparación con y sin EMIT",
            "",
            f"Fuente: `outputs/regional/emit_comparacion.csv`. Ventanas con EMIT: "
            f"{int(e.n_ventanas_emit.iloc[0])} ({int(e.n_ventanas_grupo_emit.iloc[0])} "
            "de grupo).",
            "",
            tabla_lgo(e),
            "",
        ]
    with open(os.path.join(OUT, "tablas_informe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(partes))
    print("\n".join(partes))


if __name__ == "__main__":
    main()
