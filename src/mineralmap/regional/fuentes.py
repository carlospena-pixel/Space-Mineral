"""Descarga de fuentes publicas sin cuenta: Sentinel-2 L2A (Earth Search STAC),
Copernicus DEM GLO-30 (bucket publico de AWS) y huella minera de OSM (Overpass).

Todo se lee directo a la grilla de la ventana (30 m, EPSG:32719) con un
WarpedVRT, asi solo se bajan los bloques COG que tocan el recorte.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from mineralmap.regional.grilla import CRS, Ventana, utm_a_lonlat

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLECCION = "sentinel-2-l2a"
# banda S2 -> asset de Earth Search
ASSETS = {
    "B02": "blue",
    "B03": "green",
    "B04": "red",
    "B05": "rededge1",
    "B06": "rededge2",
    "B07": "rededge3",
    "B08": "nir",
    "B8A": "nir08",
    "B11": "swir16",
    "B12": "swir22",
}
# SCL que se enmascaran: sin dato, saturado, sombra de nube, nube media/alta,
# cirro, nieve, agua.
SCL_INVALIDO = (0, 1, 3, 6, 8, 9, 10, 11)

GDAL_ENV = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
    GDAL_HTTP_MULTIRANGE="YES",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
    AWS_NO_SIGN_REQUEST="YES",
    GDAL_HTTP_MAX_RETRY="4",
    GDAL_HTTP_RETRY_DELAY="2",
    VSI_CACHE="TRUE",
)


def bbox_lonlat(v: Ventana) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = v.bounds
    xs = np.array([xmin, xmax, xmax, xmin])
    ys = np.array([ymin, ymin, ymax, ymax])
    lon, lat = utm_a_lonlat(xs, ys)
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


def leer_a_ventana(
    href: str,
    v: Ventana,
    resampling: Resampling,
    banda: int = 1,
    dtype="float32",
    nodata=None,
) -> np.ndarray:
    """Lee un raster remoto reproyectado a la grilla de la ventana."""
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(href) as src:
            nd = src.nodata if nodata is None else nodata
            with WarpedVRT(
                src,
                crs=CRS,
                transform=v.transform,
                width=v.tam,
                height=v.tam,
                resampling=resampling,
                src_nodata=nd,
                nodata=nd,
            ) as vrt:
                arr = vrt.read(banda).astype(dtype)
                if nd is not None and np.issubdtype(np.dtype(dtype), np.floating):
                    arr[arr == nd] = np.nan
                return arr


# ---------------------------------------------------------------- Sentinel-2
def buscar_escena(
    v: Ventana,
    fechas: str = "2024-01-01/2025-12-31",
    max_nubes: float = 20.0,
    limite: int = 50,
) -> dict | None:
    """Item STAC con menos nubes cuya huella cubre por completo la ventana.

    Si ninguno la cubre entera, devuelve el de menos nubes que la toca.
    """
    from pystac_client import Client
    from shapely.geometry import box, shape

    bb = bbox_lonlat(v)
    cli = Client.open(STAC_URL)
    busq = cli.search(
        collections=[COLECCION],
        bbox=bb,
        datetime=fechas,
        query={"eo:cloud_cover": {"lt": max_nubes}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        max_items=limite,
    )
    items = [it.to_dict() for it in busq.items()]
    if not items:
        return None
    caja = box(*bb)
    for it in items:
        if shape(it["geometry"]).contains(caja):
            return it
    return items[0]


def buscar_escenas(
    v: Ventana,
    fechas: str = "2024-01-01/2025-12-31",
    max_nubes: float = 20.0,
    limite: int = 50,
) -> list[dict]:
    """Items candidatos ordenados: primero los que cubren toda la ventana, luego
    el resto; dentro de cada grupo, de menos a mas nubes."""
    from pystac_client import Client
    from shapely.geometry import box, shape

    bb = bbox_lonlat(v)
    busq = Client.open(STAC_URL).search(
        collections=[COLECCION],
        bbox=bb,
        datetime=fechas,
        query={"eo:cloud_cover": {"lt": max_nubes}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        max_items=limite,
    )
    items = [it.to_dict() for it in busq.items()]
    caja = box(*bb)
    cubren = [it for it in items if shape(it["geometry"]).contains(caja)]
    resto = [it for it in items if not shape(it["geometry"]).contains(caja)]
    # las que no cubren: primero las que tapan mas fraccion de la ventana
    # (con 2 decimales, para que a igual cobertura mande la nubosidad)
    resto.sort(
        key=lambda it: -round(
            shape(it["geometry"]).intersection(caja).area / caja.area, 2
        )
    )
    return cubren + resto


def mosaico(capas: list[tuple[dict, np.ndarray]]) -> tuple[dict, np.ndarray, list[int]]:
    """Combina lecturas (bandas, invalido) en orden de preferencia: cada pixel
    toma la primera lectura donde es valido. Devuelve (bandas, invalido, usados)."""
    bandas0, inv0 = capas[0]
    bandas = {k: v.copy() for k, v in bandas0.items()}
    invalido = inv0.copy()
    usados = [0]
    for j, (b, inv) in enumerate(capas[1:], 1):
        llenar = invalido & ~inv
        if not llenar.any():
            continue
        for k in bandas:
            bandas[k][llenar] = b[k][llenar]
        invalido &= ~llenar
        usados.append(j)
    return bandas, invalido, usados


def leer_sentinel2_mosaico(
    items: list[dict], v: Ventana, max_items: int = 4, tolerancia: float = 0.01
):
    """Lee el primer item y rellena lo invalido con los siguientes (hasta
    `max_items`) mientras quede mas de `tolerancia` de la ventana sin dato."""
    capas, ids = [], []
    for it in items[:max_items]:
        capas.append(leer_sentinel2(it, v))
        ids.append(it["id"])
        b, inv, usados = mosaico(capas)
        if inv.mean() <= tolerancia:
            break
    return b, inv, [ids[u] for u in usados]


def _escala(item: dict, asset: str) -> tuple[float, float]:
    """(escala, offset) para pasar DN a reflectancia.

    Si Earth Search ya aplico el offset BOA (`earthsearch:boa_offset_applied`),
    no se vuelve a restar: hacerlo deja reflectancias negativas en el azul.
    """
    rb = item["assets"][asset].get("raster:bands") or [{}]
    escala = float(rb[0].get("scale", 1e-4))
    offset = float(rb[0].get("offset", 0.0))
    if item.get("properties", {}).get("earthsearch:boa_offset_applied", False):
        offset = 0.0
    return escala, offset


def leer_sentinel2(item: dict, v: Ventana) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Reflectancia (float32) de las 10 bandas en la ventana y mascara invalida.

    10 m -> 30 m con promedio; 20 m -> 30 m con bilineal; SCL con vecino mas
    cercano. Invalido = SCL en `SCL_INVALIDO`, sin dato, o reflectancia no
    finita.
    """

    def una(b):
        a = ASSETS[b]
        res = (
            Resampling.average
            if b in ("B02", "B03", "B04", "B08")
            else Resampling.bilinear
        )
        dn = leer_a_ventana(item["assets"][a]["href"], v, res, nodata=0)
        s, o = _escala(item, a)
        return b, dn * s + o

    with ThreadPoolExecutor(max_workers=6) as ex:
        bandas = dict(ex.map(una, ASSETS))
    scl = leer_a_ventana(
        item["assets"]["scl"]["href"], v, Resampling.nearest, dtype="uint8", nodata=0
    )
    invalido = np.isin(scl, SCL_INVALIDO)
    for arr in bandas.values():
        invalido |= ~np.isfinite(arr)
    return bandas, invalido


# ---------------------------------------------------------------------- DEM
def tiles_dem(lon_min, lat_min, lon_max, lat_max) -> list[str]:
    """Nombres de las tiles GLO-30 (1 x 1 grado) que tocan la caja."""
    nombres = []
    for la in range(math.floor(lat_min), math.floor(lat_max) + 1):
        for lo in range(math.floor(lon_min), math.floor(lon_max) + 1):
            ns = "N" if la >= 0 else "S"
            ew = "E" if lo >= 0 else "W"
            nombres.append(
                f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"
            )
    return nombres


def url_dem(nombre: str) -> str:
    return f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{nombre}/{nombre}.tif"


def leer_dem(v: Ventana) -> np.ndarray:
    """Elevacion (m) en la ventana, mosaico de las tiles que la tocan.

    Las tiles que no existen (mar) se saltan y quedan NaN.
    """
    out = np.full((v.tam, v.tam), np.nan, np.float32)
    for nombre in tiles_dem(*bbox_lonlat(v)):
        try:
            a = leer_a_ventana(url_dem(nombre), v, Resampling.bilinear, nodata=-32767.0)
        except rasterio.errors.RasterioIOError:
            continue
        m = np.isnan(out) & np.isfinite(a)
        out[m] = a[m]
    return out


# ---------------------------------------------------------------------- OSM
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
FILTROS_MINEROS = [
    '["landuse"="quarry"]',
    '["man_made"~"^(mineshaft|adit|spoil_heap|tailings_pond)$"]',
    '["industrial"="mine"]',
    '["water"="tailings"]',
]


def consulta_overpass(s: float, w: float, n: float, e: float) -> str:
    """Consulta compacta: `nwr` (nodos, vias y relaciones) por cada filtro."""
    partes = [f"nwr{f}({s},{w},{n},{e});" for f in FILTROS_MINEROS]
    return "[out:json][timeout:180];(" + "".join(partes) + ");out geom;"


def descargar_osm_ventana(
    ruta_cache: str, v: Ventana, margen_grados: float = 0.01
) -> dict:
    """Huella minera OSM de una ventana, con cache en disco."""
    if os.path.exists(ruta_cache):
        with open(ruta_cache, encoding="utf-8") as f:
            return json.load(f)
    lon0, lat0, lon1, lat1 = bbox_lonlat(v)
    m = margen_grados
    data = _pedir_overpass(consulta_overpass(lat0 - m, lon0 - m, lat1 + m, lon1 + m))
    os.makedirs(os.path.dirname(ruta_cache), exist_ok=True)
    with open(ruta_cache, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


OVERPASS_ESPEJOS = [
    OVERPASS_URL,
    "https://overpass.private.coffee/api/interpreter",
]


def celdas(bbox, paso: float = 2.0):
    """Parte (s, w, n, e) en celdas de `paso` grados."""
    s, w, n, e = bbox
    out = []
    la = s
    while la < n:
        lo = w
        while lo < e:
            out.append((la, lo, min(la + paso, n), min(lo + paso, e)))
            lo += paso
        la += paso
    return out


def _pedir_overpass(q: str) -> dict:
    import requests

    ultimo = ""
    for ronda in range(3):
        for url in OVERPASS_ESPEJOS:
            try:
                r = requests.post(
                    url,
                    data={"data": q},
                    timeout=200,
                    headers={"User-Agent": "mineralmap-research/0.1 (python-requests)"},
                )
                if r.status_code == 200:
                    return r.json()
                ultimo = f"{url} {r.status_code}"
            except Exception as e:  # noqa: BLE001
                ultimo = f"{url} {e}"
        time.sleep(20 * (ronda + 1))
    raise RuntimeError(f"Overpass fallo 3 rondas: {ultimo}")


def descargar_osm(ruta_cache: str, bbox: tuple[float, float, float, float]) -> dict:
    """Baja (una vez) la huella minera de OSM para la caja (s, w, n, e), en
    celdas de 2 grados y probando espejos. Se deduplica por (tipo, id)."""
    if os.path.exists(ruta_cache):
        with open(ruta_cache, encoding="utf-8") as f:
            return json.load(f)
    vistos, elementos = set(), []
    for c in celdas(bbox):
        data = _pedir_overpass(consulta_overpass(*c))
        for el in data.get("elements", []):
            k = (el["type"], el["id"])
            if k not in vistos:
                vistos.add(k)
                elementos.append(el)
    data = {"elements": elementos, "bbox": list(bbox)}
    os.makedirs(os.path.dirname(ruta_cache), exist_ok=True)
    with open(ruta_cache, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


WHERE_POLIGONOS = (
    "landuse = 'quarry' OR man_made IN ('spoil_heap', 'tailings_pond', 'mineshaft', 'adit') "
    'OR other_tags LIKE \'%"industrial"=>"mine"%\' '
    'OR other_tags LIKE \'%"water"=>"tailings"%\''
)
WHERE_PUNTOS = "man_made IN ('mineshaft', 'adit')"


def extraer_minero_pbf(rutas_pbf: list[str], bbox_lonlat_: tuple, salida: str):
    """Filtra la huella minera de extractos Geofabrik (.osm.pbf) con el driver
    OSM de GDAL y la guarda como GeoPackage (EPSG:4326). Mismos criterios que
    `FILTROS_MINEROS`."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    partes = []
    for ruta in rutas_pbf:
        for capa, where in (
            ("multipolygons", WHERE_POLIGONOS),
            ("points", WHERE_PUNTOS),
        ):
            df = pyogrio.read_dataframe(
                ruta, layer=capa, bbox=bbox_lonlat_, where=where
            )
            if len(df):
                df["fuente"] = os.path.basename(ruta)
                partes.append(
                    df[
                        [
                            "osm_id" if "osm_id" in df else "osm_way_id",
                            "fuente",
                            "geometry",
                        ]
                    ].rename(columns={"osm_way_id": "osm_id"})
                )
    g = gpd.GeoDataFrame(pd.concat(partes, ignore_index=True), crs=4326)
    g.to_file(salida, driver="GPKG")
    return g


def geometrias_osm(data: dict):
    """Lista de geometrias shapely (EPSG:4326) de los elementos de Overpass."""
    from shapely.geometry import LineString, Point, Polygon

    geoms = []
    for el in data.get("elements", []):
        if el["type"] == "node":
            geoms.append(Point(el["lon"], el["lat"]))
        elif el["type"] == "way" and "geometry" in el:
            pts = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(pts) >= 4 and pts[0] == pts[-1]:
                geoms.append(Polygon(pts))
            elif len(pts) >= 2:
                geoms.append(LineString(pts))
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if "geometry" in m and m.get("role", "outer") in ("outer", ""):
                    pts = [(p["lon"], p["lat"]) for p in m["geometry"]]
                    if len(pts) >= 4 and pts[0] == pts[-1]:
                        geoms.append(Polygon(pts))
                    elif len(pts) >= 2:
                        geoms.append(LineString(pts))
    return geoms


def proyectar_geometrias(geoms_4326):
    """Pasa geometrias de EPSG:4326 a la grilla UTM."""
    import geopandas as gpd

    if not geoms_4326:
        return []
    return list(gpd.GeoSeries(geoms_4326, crs=4326).to_crs(CRS))


def mascara_minera(v: Ventana, geoms_utm, buffer_m: float = 150.0) -> np.ndarray:
    """Rasteriza la huella minera con buffer: True = pixel minero."""
    from rasterio.features import rasterize
    from shapely.geometry import box

    caja = box(*v.bounds).buffer(buffer_m)
    sel = [g.buffer(buffer_m) for g in geoms_utm if g.intersects(caja)]
    if not sel:
        return np.zeros((v.tam, v.tam), bool)
    return rasterize(
        [(g, 1) for g in sel],
        out_shape=(v.tam, v.tam),
        transform=v.transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)
