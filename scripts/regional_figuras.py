"""Figuras regionales en espanol (una idea por figura).

Uso:
    python scripts/regional_figuras.py revision      # 3 ventanas con mas huella minera
    python scripts/regional_figuras.py presentacion  # mapa, ejemplo, escalera, curva

Salidas en outputs/figures/presentacion/.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mineralmap.regional import evaluacion as ev  # noqa: E402
from mineralmap.regional.features import NOMBRES  # noqa: E402
from mineralmap.regional.grilla import Ventana, utm_a_lonlat  # noqa: E402

OUT = "outputs/figures/presentacion"
GDB = (
    "data/regional/fuentes/usgs_sir2010_5090z/extraido/sir20105090z_gis.zip/"
    "USGS_global_copper.gdb"
)
plt.rcParams.update(
    {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
)
NOMBRE_MODELO = {
    "azar": "Azar",
    "b11_b12": "Índice B11/B12",
    "logistica": "Logística",
    "xgboost": "XGBoost",
    "cnn1d": "CNN 1D espectral",
    "unet": "SmallUNet",
}


def rgb(cubo):
    idx = [NOMBRES.index(b) for b in ("B04", "B03", "B02")]
    x = np.stack([cubo[i] for i in idx], -1).astype(np.float32)
    lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
    return np.nan_to_num(np.clip((x - lo) / (hi - lo + 1e-9), 0, 1))


def puntos_ventana(v: Ventana, sitios):
    xmin, ymin, xmax, ymax = v.bounds
    s = sitios[
        (sitios.x >= xmin)
        & (sitios.x <= xmax)
        & (sitios.y >= ymin)
        & (sitios.y <= ymax)
    ]
    rc = v.a_pixel(s.x, s.y)
    return s, rc


def revision():
    res = pd.read_csv("data/regional/resumen_etiquetas.csv")
    sitios = pd.read_csv("outputs/regional/sitios.csv")
    top = res.sort_values("frac_minero", ascending=False).head(3)
    for k, fila in enumerate(top.itertuples(), 1):
        ruta = f"data/regional/ventanas/{fila.id}.npz"
        d = ev.cargar(ruta)
        with np.load(ruta) as z:
            v = Ventana(float(z["x0"]), float(z["y0"]))
        s, rc = puntos_ventana(v, sitios)
        fig, ax = plt.subplots(1, 2, figsize=(11, 5.6))
        ax[0].imshow(rgb(d["cubo"]))
        ax[0].set_title("Sentinel-2 color natural")
        ax[1].imshow(rgb(d["cubo"]))
        over = np.zeros(d["minero"].shape + (4,))
        over[d["minero"]] = (1, 0, 0, 0.45)
        ax[1].imshow(over)
        ax[1].set_title(
            f"Máscara minera OSM + 150 m ({100 * fila.frac_minero:.1f} % de la ventana)"
        )
        for a in ax:
            a.scatter(rc[:, 1], rc[:, 0], marker="^", s=70, c="yellow", edgecolors="k")
            a.set_xticks([])
            a.set_yticks([])
        fig.suptitle(
            f"Revisión de la máscara minera · ventana {fila.id} "
            f"({', '.join(s.nombre.astype(str))})",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"revision_mascara_minera_{k}.png"), dpi=130)
        plt.close(fig)
        print("revision", fila.id, fila.frac_minero)


def mapa_yacimientos():
    import geopandas as gpd

    sitios = pd.read_csv("outputs/regional/sitios.csv")
    plan = pd.read_csv("data/regional/plan_ventanas.csv")
    fig, ax = plt.subplots(figsize=(6.4, 9))
    try:
        paises = gpd.read_file(GDB, layer="world_political_boundaries").to_crs(4326)
        paises = paises.cx[-73:-65, -29.5:-16.5]
        paises.plot(ax=ax, color="#f2efe9", edgecolor="#9a9a9a", linewidth=0.6)
    except Exception as e:  # noqa: BLE001
        print("sin limites politicos:", e)
    for f in plan.itertuples():
        v = Ventana(f.x0, f.y0)
        xmin, ymin, xmax, ymax = v.bounds
        lon, lat = utm_a_lonlat(
            [xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin]
        )
        color = (
            "#b0b0b0"
            if f.tipo == "fondo"
            else ("#c0392b" if f.prueba_final else "#2c6fbb")
        )
        ax.plot(lon, lat, color=color, lw=0.8)
    entren = sitios[~sitios.prueba_final]
    prueba = sitios[sitios.prueba_final]
    for est, mk in (("yacimiento", "o"), ("prospecto", "^")):
        e = entren[entren.estado == est]
        ax.scatter(
            e.lon,
            e.lat,
            marker=mk,
            s=38,
            c="#2c6fbb",
            edgecolors="k",
            lw=0.4,
            label=f"{est.capitalize()} (entrenamiento)",
            zorder=3,
        )
    ax.scatter(
        prueba.lon,
        prueba.lat,
        marker="*",
        s=150,
        c="#c0392b",
        edgecolors="k",
        lw=0.4,
        label="Prueba final (escondida)",
        zorder=4,
    )
    ax.plot([], [], color="#b0b0b0", label="Ventana de fondo (20 km)")
    ax.set_xlim(-71.6, -66.9)
    ax.set_ylim(-28.2, -17.8)
    ax.set_aspect(1 / np.cos(np.radians(23)))
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.set_title(
        f"{len(sitios)} pórfidos cupríferos USGS en el norte de Chile\n"
        f"{sitios.grupo.nunique()} grupos; 5 escondidos para la prueba final",
        fontsize=12,
    )
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mapa_yacimientos.png"), dpi=150)
    plt.close(fig)


def escalera():
    df = pd.read_csv("outputs/regional/escalera_completa.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    nombres = [NOMBRE_MODELO.get(m, m) for m in df.modelo]
    colores = ["#9a9a9a" if m == "azar" else "#2c6fbb" for m in df.modelo]
    ax.bar(nombres, df.captura, color=colores)
    if {"captura_fold_min", "captura_fold_max"} <= set(df.columns):
        ax.errorbar(
            nombres,
            df.captura,
            yerr=[df.captura - df.captura_fold_min, df.captura_fold_max - df.captura],
            fmt="none",
            ecolor="k",
            capsize=4,
            lw=1,
        )
    ax.axhline(0.10, color="#c0392b", ls="--", lw=1.2)
    ax.text(
        len(df) - 0.5,
        0.105,
        "azar teórico = 0,10",
        color="#c0392b",
        ha="right",
        va="bottom",
        fontsize=9,
    )
    for i, f in enumerate(df.itertuples()):
        ax.text(
            i,
            f.captura + 0.01,
            f"{f.n_capturados}/{f.n_evaluados}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Captura: yacimientos escondidos\ndentro del 10 % de mayor puntaje")
    ax.set_ylim(
        0,
        max(
            0.5,
            float(
                np.nanmax(
                    df.captura_fold_max if "captura_fold_max" in df else df.captura
                )
            )
            + 0.1,
        ),
    )
    ax.set_title(
        "Escalera de modelos con 5 folds por grupo (barras: rango entre folds)",
        fontsize=12,
    )
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "escalera.png"), dpi=150)
    plt.close(fig)


def curva_unet():
    c = pd.read_csv("outputs/regional/curvas_unet.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, sub in c.groupby("fold"):
        ax.plot(
            sub.epoca,
            sub.perdida_entrenamiento,
            color="#2c6fbb",
            alpha=0.7,
            label="Entrenamiento" if k == 0 else None,
        )
        ax.plot(
            sub.epoca,
            sub.perdida_validacion,
            color="#e67e22",
            alpha=0.8,
            label="Validación (parada temprana)" if k == 0 else None,
        )
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida BCE ponderada")
    ax.set_title("SmallUNet: pérdida por época en los 5 folds", fontsize=12)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "curva_entrenamiento_unet.png"), dpi=150)
    plt.close(fig)


def ejemplo_ventana(id_ventana: str, score: np.ndarray, titulo_modelo: str, sufijo=""):
    sitios = pd.read_csv("outputs/regional/sitios.csv")
    ruta = f"data/regional/ventanas/{id_ventana}.npz"
    d = ev.cargar(ruta)
    with np.load(ruta) as z:
        v = Ventana(float(z["x0"]), float(z["y0"]))
    s, rc = puntos_ventana(v, sitios)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
    ax[0].imshow(rgb(d["cubo"]))
    ax[0].set_title("Sentinel-2 color natural")
    lab = d["etiqueta"]
    img = np.zeros(lab.shape + (3,))
    img[lab == 0] = (0.93, 0.93, 0.93)
    img[lab == 1] = (0.17, 0.44, 0.73)
    img[lab == 255] = (0.75, 0.75, 0.75)
    img[d["minero"]] = (0.75, 0.22, 0.17)
    ax[1].imshow(img)
    ax[1].set_title("Etiqueta: anillo 2 km (azul), gris, mina (rojo)")
    sc = score.copy()
    valido = ev.valido_eval(d) & np.isfinite(sc)
    sc[~valido] = np.nan
    umbral = np.nanpercentile(sc, 90)
    im = ax[2].imshow(sc, cmap="magma")
    ax[2].contour(
        np.nan_to_num(sc, nan=-1) >= umbral, levels=[0.5], colors="cyan", linewidths=0.6
    )
    ax[2].set_title(f"Puntaje {titulo_modelo}\n(contorno cian: 10 % superior)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    for a in ax:
        a.scatter(rc[:, 1], rc[:, 0], marker="^", s=80, c="yellow", edgecolors="k")
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(
        f"Ventana {id_ventana} ({', '.join(s.nombre.astype(str))}) · 20 × 20 km",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(OUT, f"ejemplo_ventana{sufijo}.png"), dpi=130)
    plt.close(fig)


def emit_vs_s2():
    """Captura y AUC de logistica y XGBoost con y sin EMIT, mismas ventanas."""
    df = pd.read_csv("outputs/regional/emit_comparacion.csv").set_index("modelo")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    familias = ["logistica", "xgboost"]
    etiquetas = ["Logística", "XGBoost"]
    x = np.arange(len(familias))
    for j, (col, titulo) in enumerate(
        (("captura", "Captura (10 % superior)"), ("auc_medio", "AUC de píxeles medio"))
    ):
        a = ax[j]
        s2 = [df.loc[f"{f}_s2", col] for f in familias]
        em = [df.loc[f"{f}_s2+emit", col] for f in familias]
        a.bar(x - 0.18, s2, 0.36, color="#9db8d9", label="Sentinel-2 + DEM")
        a.bar(x + 0.18, em, 0.36, color="#2c6fbb", label="Sentinel-2 + DEM + EMIT")
        ref = 0.10 if col == "captura" else 0.5
        a.axhline(ref, color="#c0392b", ls="--", lw=1.1)
        a.text(1.45, ref, " azar", color="#c0392b", va="bottom", fontsize=9)
        if col == "captura":
            for i, f in enumerate(familias):
                for dx, k in ((-0.18, f"{f}_s2"), (0.18, f"{f}_s2+emit")):
                    r = df.loc[k]
                    a.text(
                        i + dx,
                        r["captura"] + 0.01,
                        f"{int(r.n_capturados)}/{int(r.n_evaluados)}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )
        a.set_xticks(x)
        a.set_xticklabels(etiquetas)
        a.set_title(titulo)
        if col == "captura":
            a.set_ylim(0, max(0.6, float(np.nanmax(s2 + em)) + 0.1))
        else:
            a.set_ylim(0.3, 0.9)
    ax[0].legend(loc="upper left", fontsize=9)
    nv = int(df["n_ventanas_emit"].iloc[0])
    ng = int(df["n_ventanas_grupo_emit"].iloc[0])
    fig.suptitle(
        f"¿Agregar EMIT mejora? Mismas {nv} ventanas con EMIT ({ng} de grupo), "
        "5 folds por grupo",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, "emit_vs_s2.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    que = sys.argv[1] if len(sys.argv) > 1 else "presentacion"
    if que == "revision":
        revision()
    elif que == "emit":
        emit_vs_s2()
    else:
        mapa_yacimientos()
        escalera()
        if os.path.exists("outputs/regional/curvas_unet.csv"):
            curva_unet()
