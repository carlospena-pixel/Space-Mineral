"""EMIT a escala regional: busqueda de granulos por ventana, descarga con
limite de velocidad, paso a la grilla de 30 m y features espectrales.

Reutiliza `mineralmap.io.emit` (lectura netCDF, GLT) y
`mineralmap.spectral.emit_scores` (puntaje por mineral de L2B).
"""

from __future__ import annotations

import os
import time

import numpy as np

# --------------------------------------------------------------- busqueda
COLECCION_RFL = "EMITL2ARFL"
COLECCION_MIN = "EMITL2BMIN"


def poligonos_granulo(g) -> list:
    """Poligonos shapely (lon/lat) de un granulo de earthaccess (UMM)."""
    from shapely.geometry import Polygon

    out = []
    geo = g["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    for p in geo.get("GPolygons", []):
        pts = [(q["Longitude"], q["Latitude"]) for q in p["Boundary"]["Points"]]
        out.append(Polygon(pts))
    return out


def nubes_granulo(g) -> float:
    for a in g["umm"].get("AdditionalAttributes", []):
        if a.get("Name", "").lower() in ("cloud_fraction", "cloudcover"):
            try:
                return float(a["Values"][0])
            except (KeyError, ValueError, IndexError):
                pass
    return float(g["umm"].get("CloudCover", np.nan))


def cobertura(poligonos, caja) -> float:
    """Fraccion de `caja` (shapely, lon/lat) cubierta por la union de poligonos."""
    from shapely.ops import unary_union

    if not poligonos:
        return 0.0
    return float(unary_union(poligonos).intersection(caja).area / caja.area)


def elegir_por_ventana(cands: list[dict], min_cob: float = 0.5) -> dict | None:
    """De los candidatos {'id', 'cob', 'nubes'} de una ventana, el de menos nubes
    entre los que cubren al menos `min_cob`; empate -> mayor cobertura."""
    ok = [c for c in cands if c["cob"] >= min_cob]
    if not ok:
        return None
    ok.sort(key=lambda c: (np.nan_to_num(c["nubes"], nan=100.0), -c["cob"]))
    return ok[0]


# --------------------------------------------------------------- descarga
def descargar_limitado(
    sesion, url: str, destino: str, max_mbps: float = 8.0, trozo: int = 1 << 20
) -> int:
    """Descarga `url` a `destino` sin pasar de `max_mbps` MB/s. Escribe a un
    .part y renombra al final, asi un corte no deja un archivo truncado con el
    nombre bueno. Devuelve los bytes escritos."""
    if os.path.exists(destino):
        return os.path.getsize(destino)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    tmp = destino + ".part"
    total = 0
    t0 = time.time()
    with sesion.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for bloque in r.iter_content(chunk_size=trozo):
                f.write(bloque)
                total += len(bloque)
                esperado = total / (max_mbps * 1e6)
                atraso = esperado - (time.time() - t0)
                if atraso > 0:
                    time.sleep(atraso)
    os.replace(tmp, destino)
    return total


# ------------------------------------------------------------- features
# (centro, hombro izquierdo, hombro derecho) en nm
RASGOS = {
    "alOH_2200": (2200.0, 2120.0, 2250.0),
    "caolinita_2165": (2165.0, 2120.0, 2250.0),
    "mgOH_2330": (2330.0, 2250.0, 2380.0),
    "fe3_900": (900.0, 760.0, 1050.0),
}
BANDAS_EMIT_FEATS = list(RASGOS)
MINERALES_L2B = [
    "caolinita",
    "montmorillonita",
    "sericita",
    "goethita",
    "hematita",
    "clorita",
    "calcita",
]
NOMBRES_EMIT = BANDAS_EMIT_FEATS + [f"l2b_{m}" for m in MINERALES_L2B]


def indice_banda(wl: np.ndarray, nm: float) -> int:
    return int(np.argmin(np.abs(np.asarray(wl) - nm)))


def profundidad_banda(r_c, r_i, r_d, wl_c, wl_i, wl_d):
    """1 - R(centro) / continuo lineal entre los hombros. Positivo = absorcion.
    NaN si falta dato o el continuo no es positivo."""
    r_c, r_i, r_d = (np.asarray(x, np.float64) for x in (r_c, r_i, r_d))
    peso = (wl_c - wl_i) / (wl_d - wl_i)
    cont = r_i + peso * (r_d - r_i)
    out = np.full(np.broadcast(r_c, cont).shape, np.nan)
    ok = np.isfinite(r_c) & np.isfinite(cont) & (cont > 0)
    out[ok] = 1.0 - r_c[ok] / cont[ok]
    return out.astype(np.float32)


def bandas_necesarias(wl: np.ndarray) -> dict[str, tuple[int, int, int]]:
    """Indices (centro, izquierdo, derecho) de cada rasgo en las bandas EMIT."""
    return {k: tuple(indice_banda(wl, x) for x in v) for k, v in RASGOS.items()}


# ------------------------------------------------------------ a la grilla
def a_ventana(array, src_transform, src_crs, v, bilineal: bool) -> np.ndarray:
    """Reproyecta un mapa (grilla de la GLT, WGS84) a la grilla de una ventana.

    Bilineal para profundidades de banda (continuas) y vecino mas cercano para
    los puntajes de L2B, que salen de una identificacion categorica."""
    from rasterio.warp import Resampling, reproject

    from mineralmap.regional.grilla import CRS

    dst = np.full((v.tam, v.tam), np.nan, np.float32)
    reproject(
        source=np.asarray(array, np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=v.transform,
        dst_crs=CRS,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear if bilineal else Resampling.nearest,
    )
    return dst


def features_rfl_sensor(path_rfl: str) -> tuple[dict[str, np.ndarray], object]:
    """Profundidades de banda de `RASGOS` en la geometria del sensor.

    Lee solo las bandas necesarias, por trozos de filas. Devuelve
    ({rasgo: (downtrack, crosstrack)}, meta)."""
    from mineralmap.io.emit import iter_reflectance, read_emit_l2a_meta

    meta = read_emit_l2a_meta(path_rfl)
    idx = bandas_necesarias(meta.wavelengths)
    usadas = sorted({i for t in idx.values() for i in t})
    mascara = np.zeros(meta.shape[2], bool)
    mascara[usadas] = True
    pos = {b: k for k, b in enumerate(usadas)}
    out = {k: np.full(meta.shape[:2], np.nan, np.float32) for k in RASGOS}
    for r0, r1, cubo in iter_reflectance(path_rfl, mascara):
        for k, (c, i, d) in idx.items():
            wl = meta.wavelengths
            out[k][r0:r1] = profundidad_banda(
                cubo[pos[c]], cubo[pos[i]], cubo[pos[d]], wl[c], wl[i], wl[d]
            )
    return out, meta
