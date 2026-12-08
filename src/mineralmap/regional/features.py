"""Features por pixel: bandas Sentinel-2, indices y derivados del DEM."""

from __future__ import annotations

import numpy as np

BANDAS_S2 = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
INDICES = ["B11_B12", "B04_B02", "B11_B8A"]
DEM_FEATS = ["elev", "pendiente", "curvatura", "rugosidad"]
NOMBRES = BANDAS_S2 + INDICES + DEM_FEATS


def cociente(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b con NaN donde b <= 0 o falta dato."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    out = np.full(a.shape, np.nan, np.float32)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    out[ok] = a[ok] / b[ok]
    return out


def derivados_dem(dem: np.ndarray, res: float = 30.0) -> dict[str, np.ndarray]:
    """Pendiente (grados), curvatura (laplaciano, 1/m) y rugosidad (TRI: media
    de |diferencia| con los 8 vecinos, m). NaN en bordes sin vecinos validos."""
    z = np.asarray(dem, np.float64)
    gy, gx = np.gradient(z, res)
    pendiente = np.degrees(np.arctan(np.hypot(gx, gy)))
    zp = np.pad(z, 1, mode="edge")
    lap = (zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:] - 4 * z) / res**2
    difs = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            vec = zp[1 + dy : 1 + dy + z.shape[0], 1 + dx : 1 + dx + z.shape[1]]
            difs.append(np.abs(vec - z))
    tri = np.mean(difs, axis=0)
    return {
        "pendiente": pendiente.astype(np.float32),
        "curvatura": lap.astype(np.float32),
        "rugosidad": tri.astype(np.float32),
    }


def apilar(bandas: dict[str, np.ndarray], dem: np.ndarray) -> np.ndarray:
    """Cubo float32 (n_features, alto, ancho) en el orden de `NOMBRES`."""
    capas = [np.asarray(bandas[b], np.float32) for b in BANDAS_S2]
    capas += [
        cociente(bandas["B11"], bandas["B12"]),
        cociente(bandas["B04"], bandas["B02"]),
        cociente(bandas["B11"], bandas["B8A"]),
    ]
    d = derivados_dem(dem)
    capas += [
        np.asarray(dem, np.float32),
        d["pendiente"],
        d["curvatura"],
        d["rugosidad"],
    ]
    return np.stack(capas).astype(np.float32)
