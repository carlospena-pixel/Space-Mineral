"""Figuras del informe de los modelos de la noche (Prithvi y autoencoder EMIT).

Lee solo los CSV de outputs/regional/ y escribe en outputs/figures/presentacion/:
    curva_entrenamiento_prithvi.png   perdida por epoca, 5 pliegues
    curva_entrenamiento_ae_emit.png   perdida por epoca, 5 pliegues
    captura_modelos_noche.png         captura con IC 95 % (Wilson) y linea del azar

Ademas imprime las pruebas de significancia que cita
docs/es/resultados_modelos_noche.md (binomial contra el azar, signo y Wilcoxon
pareados por ventana).

Uso (desde la raiz del repo):
    python scripts/figuras_noche.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mineralmap.regional import evaluacion as ev  # noqa: E402

REG = "outputs/regional"
OUT = "outputs/figures/presentacion"
AZUL, NARANJA = "#257de0", "#f47230"  # serie 1 y 2 de la paleta de referencia
GRIS, TEXTO, TEXTO2 = "#b4b4b4", "#191919", "#666666"
AZAR = 0.10


def mejor_epoca(perdidas, tol=1e-5):
    """Igual que dl.ParadaTemprana: primera epoca que mejora en mas de tol."""
    mejor, ep = np.inf, -1
    for i, v in enumerate(perdidas):
        if v < mejor - tol:
            mejor, ep = v, i
    return ep


def estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRIS)
    ax.tick_params(colors=TEXTO2, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def coma(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def curvas(nombre_csv, titulo, etiqueta_y, archivo, log=False):
    c = pd.read_csv(os.path.join(REG, nombre_csv))
    folds = sorted(c["fold"].unique())
    fig, axs = plt.subplots(1, len(folds), figsize=(3.0 * len(folds), 3.0))
    fig.text(
        0.01,
        0.02,
        "Punto: época elegida por la parada temprana.",
        fontsize=7,
        color=TEXTO2,
    )
    for ax, k in zip(np.atleast_1d(axs), folds):
        g = c[c["fold"] == k].sort_values("epoca")
        ep = g["epoca"].to_numpy()
        tr = g["perdida_entrenamiento"].to_numpy()
        va = g["perdida_validacion"].to_numpy()
        ax.plot(ep, tr, color=AZUL, lw=2, label="Entrenamiento")
        ax.plot(ep, va, color=NARANJA, lw=2, label="Parada temprana")
        b = mejor_epoca(va)
        ax.plot(ep[b], va[b], "o", ms=8, mfc=NARANJA, mec="white", mew=2, zorder=3)
        if log:
            ax.set_yscale("log")
        ax.set_title(
            f"Pliegue {k}: {len(g)} épocas, mejor {ep[b]}", fontsize=9, color=TEXTO
        )
        ax.set_xlabel("Época", fontsize=8, color=TEXTO2)
        estilo(ax)
    np.atleast_1d(axs)[0].set_ylabel(etiqueta_y, fontsize=8, color=TEXTO2)
    h, l_ = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(titulo, fontsize=11, color=TEXTO, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(os.path.join(OUT, archivo), dpi=150)
    plt.close(fig)


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def tabla_captura():
    p = pd.read_csv(os.path.join(REG, "folds_prithvi.csv"))
    pv = p[p["parte"] == "validacion"]
    c = pd.read_csv(os.path.join(REG, "folds_clasicos.csv"))
    cv = c[(c["parte"] == "validacion") & c["ventana"].isin(set(pv["ventana"]))]
    a = pd.read_csv(os.path.join(REG, "folds_ae_emit.csv"))
    av = a[a["parte"] == "validacion"]
    e = pd.read_csv(os.path.join(REG, "emit_comparacion_por_ventana.csv"))
    e = e[e["ventana"].isin(set(av["ventana"]))]
    nombres = {
        "prithvi": "Prithvi",
        "ae_emit": "Autoencoder EMIT",
        "azar": "Azar",
        "b11_b12": "Índice B11/B12",
        "logistica": "Logística S2",
        "xgboost": "XGBoost S2",
        "logistica_s2": "Logística S2",
        "xgboost_s2": "XGBoost S2",
        "logistica_s2+emit": "Logística S2+EMIT",
        "xgboost_s2+emit": "XGBoost S2+EMIT",
    }
    paneles = []
    for titulo, partes, nuevo in (
        ("Escalera Sentinel-2 (30 ventanas de grupo)", (pv, cv), "prithvi"),
        ("Mismas ventanas con EMIT (área con EMIT)", (av, e), "ae_emit"),
    ):
        r = ev.resumir(pd.concat(partes, ignore_index=True))
        r["etiqueta"] = r["modelo"].map(nombres)
        r["nuevo"] = r["modelo"] == nuevo
        paneles.append((titulo, r.sort_values("captura", kind="mergesort")))
    return paneles


def captura(archivo="captura_modelos_noche.png"):
    paneles = tabla_captura()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, (titulo, r) in zip(axs, paneles):
        y = np.arange(len(r))
        for yi, (_, f) in zip(y, r.iterrows()):
            lo, hi = wilson(f["n_capturados"], f["n_evaluados"])
            col = AZUL if f["nuevo"] else GRIS
            ax.barh(yi, f["captura"], height=0.6, color=col)
            ax.plot([lo, hi], [yi, yi], color=TEXTO2, lw=1)
            ax.text(
                hi + 0.01,
                yi,
                f"{int(f['n_capturados'])}/{int(f['n_evaluados'])}  "
                f"AUC {coma(f['auc_medio'])}",
                va="center",
                fontsize=8,
                color=TEXTO,
            )
        ax.axvline(AZAR, color=TEXTO2, lw=1, ls="--")
        ax.xaxis.set_major_formatter(lambda v, _: coma(v, 1))
        ax.set_yticks(y, r["etiqueta"], fontsize=8, color=TEXTO)
        ax.set_title(titulo, fontsize=9, color=TEXTO, loc="left")
        ax.set_xlim(0, 0.8)
        ax.set_xlabel(
            "Captura en el 10 % superior, con IC 95 % Wilson.\n"
            "Línea punteada: azar esperado 0,10",
            fontsize=8,
        )
        estilo(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    fig.suptitle(
        "Captura de sitios en validación cruzada por grupos (19 sitios evaluables)",
        fontsize=11,
        color=TEXTO,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(OUT, archivo), dpi=150)
    plt.close(fig)


def pareado(a, b):
    """Prueba del signo (capturas) y Wilcoxon (AUC) pareadas por ventana."""
    from scipy import stats

    m = a[["ventana", "n_capturados", "auc"]].merge(
        b[["ventana", "n_capturados", "auc"]], on="ventana", suffixes=("_a", "_b")
    )
    d = m["n_capturados_a"] - m["n_capturados_b"]
    na, nb = int((d > 0).sum()), int((d < 0).sum())
    p_signo = stats.binomtest(na, na + nb, 0.5).pvalue if na + nb else float("nan")
    ok = m["auc_a"].notna() & m["auc_b"].notna()
    p_w = stats.wilcoxon(m.loc[ok, "auc_a"], m.loc[ok, "auc_b"]).pvalue
    return na, nb, p_signo, int(ok.sum()), p_w


def pruebas():
    from scipy import stats

    p = pd.read_csv(os.path.join(REG, "folds_prithvi.csv"))
    a = pd.read_csv(os.path.join(REG, "folds_ae_emit.csv"))
    c = pd.read_csv(os.path.join(REG, "folds_clasicos.csv"))
    e = pd.read_csv(os.path.join(REG, "emit_comparacion_por_ventana.csv"))
    pv, av = p[p["parte"] == "validacion"], a[a["parte"] == "validacion"]
    cv = c[c["parte"] == "validacion"]
    print("Binomial P(X >= k | n = 19, p = 0,10) e IC 95 % de Wilson:")
    for k in (1, 2, 3, 4, 6):
        lo, hi = wilson(k, 19)
        print(
            f"  k={k}: p={stats.binom.sf(k - 1, 19, AZAR):.4f}  IC {lo:.3f} a {hi:.3f}"
        )
    print("Pareadas por ventana (signo en capturas, Wilcoxon en AUC):")
    pares = [
        ("prithvi", pv, "xgboost", cv[cv["modelo"] == "xgboost"]),
        ("prithvi", pv, "azar", cv[cv["modelo"] == "azar"]),
        ("ae_emit", av, "xgboost_s2", e[e["modelo"] == "xgboost_s2"]),
        ("ae_emit", av, "xgboost_s2+emit", e[e["modelo"] == "xgboost_s2+emit"]),
        ("ae_emit", av, "azar", e[e["modelo"] == "azar"]),
    ]
    for na_, a_, nb_, b_ in pares:
        na, nb, ps, n, pw = pareado(a_, b_)
        print(
            f"  {na_} vs {nb_}: {na_} captura mas en {na} ventanas, {nb_} en {nb} "
            f"(p signo {ps:.3f}); AUC en {n} ventanas, Wilcoxon p {pw:.3f}"
        )
    print("AUC por ventana contra 0,5 (Wilcoxon):")
    for nombre, d in (
        ("prithvi", pv),
        ("ae_emit", av),
        ("xgboost", cv[cv["modelo"] == "xgboost"]),
        ("xgboost_s2", e[e["modelo"] == "xgboost_s2"]),
    ):
        x = d["auc"].dropna()
        pw = stats.wilcoxon(x - 0.5).pvalue
        print(
            f"  {nombre}: n={len(x)} media {x.mean():.3f} mediana {x.median():.3f} "
            f"sobre 0,5 en {int((x > 0.5).sum())}; p {pw:.4f}"
        )


def main():
    os.makedirs(OUT, exist_ok=True)
    curvas(
        "curvas_prithvi.csv",
        "Prithvi-EO-2.0: pérdida BCE ponderada por época",
        "Pérdida BCE ponderada",
        "curva_entrenamiento_prithvi.png",
    )
    curvas(
        "curvas_ae_emit.csv",
        "Autoencoder EMIT: error de reconstrucción (MSE) por época",
        "MSE de reconstrucción",
        "curva_entrenamiento_ae_emit.png",
        log=True,
    )
    captura()
    print("figuras en", OUT)
    pruebas()


if __name__ == "__main__":
    main()
