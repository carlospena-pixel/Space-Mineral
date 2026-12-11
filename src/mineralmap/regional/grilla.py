"""Grilla regional: 30 m en EPSG:32719 y ventanas de 672 x 672 px (20,16 km).

Los origenes de las ventanas se alinean a multiplos de 30 m, asi todas las
ventanas comparten una grilla comun y dos ventanas que se solapan tienen los
mismos pixeles.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rasterio.transform import Affine

CRS = "EPSG:32719"
RES = 30.0
TAM = 672  # px por lado -> 20,16 km


def lonlat_a_utm(lon, lat):
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    x, y = t.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def utm_a_lonlat(x, y):
    from pyproj import Transformer

    t = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    lon, lat = t.transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(lon), np.asarray(lat)


@dataclass(frozen=True)
class Ventana:
    """Ventana cuadrada; (x0, y0) es la esquina superior izquierda."""

    x0: float
    y0: float
    tam: int = TAM
    res: float = RES

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        lado = self.tam * self.res
        return (self.x0, self.y0 - lado, self.x0 + lado, self.y0)

    @property
    def centro(self) -> tuple[float, float]:
        lado = self.tam * self.res
        return (self.x0 + lado / 2, self.y0 - lado / 2)

    def a_pixel(self, x, y) -> np.ndarray:
        """(fila, columna) enteras con floor: el pixel que contiene al punto."""
        col = np.floor((np.asarray(x, float) - self.x0) / self.res).astype(np.int64)
        fila = np.floor((self.y0 - np.asarray(y, float)) / self.res).astype(np.int64)
        return np.stack([np.atleast_1d(fila), np.atleast_1d(col)], axis=1)

    def coords_pixeles(self) -> tuple[np.ndarray, np.ndarray]:
        """Coordenadas (x, y) del centro de cada pixel, forma (tam, tam)."""
        c = self.x0 + (np.arange(self.tam) + 0.5) * self.res
        f = self.y0 - (np.arange(self.tam) + 0.5) * self.res
        return np.meshgrid(c, f)


def ventana_centrada(cx: float, cy: float, tam: int = TAM, res: float = RES) -> Ventana:
    """Ventana con centro lo mas cerca posible de (cx, cy), alineada a la grilla."""
    lado = tam * res
    x0 = np.round((cx - lado / 2) / res) * res
    y0 = np.round((cy + lado / 2) / res) * res
    return Ventana(float(x0), float(y0), tam, res)


def margen_minimo(v: Ventana, x, y) -> float:
    """Distancia minima (m) de los puntos al borde de la ventana; negativa si
    alguno queda afuera."""
    xmin, ymin, xmax, ymax = v.bounds
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(np.min(np.minimum.reduce([x - xmin, xmax - x, y - ymin, ymax - y])))


def ventana_para_grupo(
    xs,
    ys,
    rng: np.random.Generator,
    max_desp: float = 5000.0,
    margen: float = 4000.0,
    intentos: int = 200,
) -> tuple[Ventana, bool]:
    """Ventana centrada en el centroide del grupo con desplazamiento aleatorio
    de hasta `max_desp` m (uniforme en el disco), exigiendo que todos los sitios
    del grupo queden al menos a `margen` m del borde.

    Devuelve (ventana, cumple_margen). Si ningun intento cumple (grupo muy
    extendido), devuelve la ventana sin desplazamiento y `False`.
    """
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    for _ in range(intentos):
        r = max_desp * np.sqrt(rng.uniform())
        a = rng.uniform(0, 2 * np.pi)
        v = ventana_centrada(cx + r * np.cos(a), cy + r * np.sin(a))
        if margen_minimo(v, xs, ys) >= margen:
            return v, True
    v = ventana_centrada(cx, cy)
    return v, margen_minimo(v, xs, ys) >= margen


def ventanas_fondo(
    n: int,
    sitios_x,
    sitios_y,
    rng: np.random.Generator,
    bounds_utm,
    dist_min: float = 30_000.0,
    dist_max: float = 80_000.0,
    sep_min: float = 20_160.0,
    intentos: int = 20_000,
) -> list[Ventana]:
    """`n` ventanas de fondo cuyo centro esta a mas de `dist_min` de todo sitio.

    `dist_max` mantiene el fondo dentro de la franja con porfidos (y fuera del
    mar); `sep_min` evita que dos ventanas de fondo se solapen.
    """
    sx = np.asarray(sitios_x, float)
    sy = np.asarray(sitios_y, float)
    xmin, ymin, xmax, ymax = bounds_utm
    out: list[Ventana] = []
    for _ in range(intentos):
        if len(out) >= n:
            break
        cx, cy = rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)
        d = np.hypot(sx - cx, sy - cy).min()
        if d <= dist_min or d > dist_max:
            continue
        if any(np.hypot(cx - v.centro[0], cy - v.centro[1]) < sep_min for v in out):
            continue
        out.append(ventana_centrada(cx, cy))
    return out
