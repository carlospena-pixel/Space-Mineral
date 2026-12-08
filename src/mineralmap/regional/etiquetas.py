"""Etiquetas por ventana: 1 en un anillo de 2 km alrededor de cada sitio, 255
en la zona gris de 2 a 4 km, 0 en el resto, y 255 donde hay mascara minera,
nube o dato faltante. 255 nunca se entrena ni se evalua."""

from __future__ import annotations

import numpy as np

from mineralmap.regional.grilla import Ventana

POS, NEG, IGN = 1, 0, 255


def distancia_minima(v: Ventana, xs, ys) -> np.ndarray:
    """Distancia (m) de cada pixel al sitio mas cercano; inf si no hay sitios."""
    px, py = v.coords_pixeles()
    d = np.full(px.shape, np.inf, dtype=np.float64)
    for x, y in zip(np.atleast_1d(xs), np.atleast_1d(ys)):
        np.minimum(d, np.hypot(px - x, py - y), out=d)
    return d


def etiquetar(
    v: Ventana,
    xs,
    ys,
    invalido: np.ndarray | None = None,
    r_pos: float = 2000.0,
    r_gris: float = 4000.0,
) -> np.ndarray:
    """Etiquetas uint8 (tam, tam) con los valores 1/0/255."""
    d = distancia_minima(v, xs, ys)
    lab = np.full(d.shape, NEG, dtype=np.uint8)
    lab[d <= r_gris] = IGN
    lab[d <= r_pos] = POS
    if invalido is not None:
        lab[np.asarray(invalido, bool)] = IGN
    return lab
