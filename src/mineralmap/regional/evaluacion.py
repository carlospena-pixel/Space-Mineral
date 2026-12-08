"""Evaluacion regional: dejar un grupo fuera (leave-group-out) con captura.

Para cada grupo entrenable g:
1. Se entrena con las ventanas de los otros grupos entrenables y las de fondo,
   descartando los pixeles a menos de `radio_exclusion` m de cualquier sitio de
   g o de la prueba final (un grupo vecino puede compartir terreno).
2. Se submuestrean los ceros a `ratio` por cada uno.
3. Se puntua la ventana de g completa y se mide la captura de sus sitios en el
   10 % de mayor puntaje, con `validation.capture.capture_rate`.

Los pixeles invalidos (mina, nube, sin dato) no entran ni al entrenamiento ni
al area evaluada.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mineralmap.regional.grilla import Ventana
from mineralmap.validation.capture import capture_rate
from mineralmap.validation.metrics import roc_auc


@dataclass
class InfoVentana:
    id: str
    ruta: str
    grupo: int
    tipo: str
    prueba_final: bool
    x0: float
    y0: float

    @property
    def ventana(self) -> Ventana:
        return Ventana(self.x0, self.y0)


def listar_ventanas(dir_v: str = "data/regional/ventanas") -> list[InfoVentana]:
    """Ventanas con imagen (<id>.npz) y etiquetas (<id>_lab.npz) listas."""
    out = []
    for ruta in sorted(glob.glob(os.path.join(dir_v, "*.npz"))):
        if ruta.endswith("_lab.npz") or not os.path.exists(ruta[:-4] + "_lab.npz"):
            continue
        with np.load(ruta) as z:
            out.append(
                InfoVentana(
                    id=os.path.basename(ruta)[:-4],
                    ruta=ruta,
                    grupo=int(z["grupo"]),
                    tipo=str(z["tipo"]),
                    prueba_final=bool(z["prueba_final"]),
                    x0=float(z["x0"]),
                    y0=float(z["y0"]),
                )
            )
    return out


def sitios_propios(
    plan_csv: str = "data/regional/plan_ventanas.csv",
) -> dict[str, list[int]]:
    """Ventana -> sitio_id que se evaluan en ella. Cada sitio tiene una sola
    ventana propia, asi ningun sitio se cuenta dos veces."""
    plan = pd.read_csv(plan_csv, dtype={"sitios": str})
    out = {}
    for f in plan.itertuples():
        txt = f.sitios if isinstance(f.sitios, str) else ""
        out[f.id] = [int(x) for x in txt.split(";") if x != ""]
    return out


def cargar(ruta: str) -> dict:
    with np.load(ruta) as z:
        d = {k: z[k] for k in ("cubo", "nube", "sin_dato")}
    with np.load(ruta[:-4] + "_lab.npz") as z:
        d["etiqueta"] = z["etiqueta"]
        d["minero"] = z["minero"]
    return d


def valido_eval(d: dict) -> np.ndarray:
    """Pixeles evaluables: sin mina, sin nube y con todas las features."""
    return ~(d["minero"] | d["nube"] | d["sin_dato"])


def muestrear_ventana(
    info: InfoVentana,
    rng: np.random.Generator,
    max_pos: int = 3000,
    max_neg: int = 30000,
) -> pd.DataFrame | None:
    """Tabla de pixeles 0/1 de una ventana (nunca 255), con sus coordenadas."""
    d = cargar(info.ruta)
    lab = d["etiqueta"]
    v = info.ventana
    px, py = v.coords_pixeles()
    partes = []
    for clase, tope in ((1, max_pos), (0, max_neg)):
        idx = np.flatnonzero(lab.ravel() == clase)
        if len(idx) > tope:
            idx = rng.choice(idx, tope, replace=False)
        partes.append((idx, clase))
    idx = np.concatenate([p[0] for p in partes])
    if len(idx) == 0:
        return None
    y = np.concatenate([np.full(len(p[0]), p[1], np.int8) for p in partes])
    n = d["cubo"].shape[0]
    X = d["cubo"].reshape(n, -1)[:, idx].T
    ok = np.all(np.isfinite(X), axis=1)
    df = pd.DataFrame(X[ok], columns=[f"f{i}" for i in range(n)])
    df["y"] = y[ok]
    df["x"] = px.ravel()[idx][ok]
    df["yy"] = py.ravel()[idx][ok]
    df["ventana"] = info.id
    df["grupo"] = info.grupo
    return df


def lejos_de(x, y, sx, sy, radio: float) -> np.ndarray:
    """True donde el punto (x, y) esta a mas de `radio` de todos los (sx, sy)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.ones(len(x), bool)
    for a, b in zip(np.atleast_1d(sx), np.atleast_1d(sy)):
        ok &= np.hypot(x - a, y - b) > radio
    return ok


def submuestrear(
    df: pd.DataFrame, ratio: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Deja todos los unos y a lo sumo `ratio` ceros por uno."""
    pos = df[df["y"] == 1]
    neg = df[df["y"] == 0]
    n_neg = min(len(neg), ratio * len(pos))
    if n_neg < len(neg):
        neg = neg.iloc[rng.choice(len(neg), n_neg, replace=False)]
    return pd.concat([pos, neg])


def puntuar(
    modelo, cubo: np.ndarray, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Mapa de puntaje (alto, ancho). `modelo` es un SupervisedDetector entrenado,
    el texto 'azar' o un indice de feature (int, mayor es mejor)."""
    n, h, w = cubo.shape
    if isinstance(modelo, str) and modelo == "azar":
        s = (rng or np.random.default_rng(0)).random((h, w))
        s[~np.all(np.isfinite(cubo), axis=0)] = np.nan
        return s
    if isinstance(modelo, (int, np.integer)):
        return cubo[int(modelo)].astype(np.float64)
    return modelo.score_table(cubo.reshape(n, -1).T).reshape(h, w)


def evaluar_mapa(score: np.ndarray, d: dict, v: Ventana, sx, sy) -> dict:
    """Captura (top 10 %) de los sitios (sx, sy) y AUC de pixeles 0/1."""
    valido = valido_eval(d) & np.isfinite(score)
    r = capture_rate(
        score, v.a_pixel(sx, sy), 0.10, valid=valido, higher_is_better=True
    )
    lab = d["etiqueta"]
    try:
        auc = roc_auc(
            lab == 1, score, higher_is_better=True, valid=valido & np.isin(lab, (0, 1))
        )
    except Exception:  # noqa: BLE001
        auc = np.nan
    return dict(
        n_capturados=r.n_captured,
        n_evaluados=r.n_evaluated,
        n_invalidos=r.n_invalid,
        n_fuera=r.n_outside,
        azar=r.chance,
        captura=r.capture,
        auc=float(auc) if auc is not None else np.nan,
    )


def resumir(por_grupo: pd.DataFrame) -> pd.DataFrame:
    """Captura agregada por modelo: capturados / evaluados sobre todos los grupos."""
    g = por_grupo.groupby("modelo", sort=False)
    out = g.agg(
        n_grupos=("grupo", "nunique"),
        n_capturados=("n_capturados", "sum"),
        n_evaluados=("n_evaluados", "sum"),
        n_invalidos=("n_invalidos", "sum"),
        azar=("azar", "mean"),
        auc_medio=("auc", "mean"),
    ).reset_index()
    out["captura"] = out["n_capturados"] / out["n_evaluados"].replace(0, np.nan)
    out["lift"] = out["captura"] / out["azar"]
    return out


def elegir_mejor(escalera: pd.DataFrame) -> str:
    """Mejor modelo de la escalera de validacion: mayor captura y, si empatan,
    mayor AUC medio. El azar nunca se elige."""
    cand = escalera[escalera["modelo"] != "azar"]
    cand = cand.sort_values(["captura", "auc_medio"], ascending=False, kind="mergesort")
    return str(cand.iloc[0]["modelo"])
