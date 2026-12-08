"""Sitios de porfidos cupriferos: carga, filtro geografico y clasificacion.

Fuente usada: base espacial global USGS 2016 (Dicken y otros, SIR 2010-5090-Z),
capa `pCu_deps_pros`. La base de Hammarstrom 2022 (DOI 10.5066/P9AVKJVY) es su
actualizacion para los Andes, pero su repositorio (ScienceBase) bloquea a los
clientes automaticos; ver la bitacora.

Criterio yacimiento/prospecto (el mas conservador que permiten las columnas):
un sitio es **yacimiento** solo si `SiteStatus == "deposit"` **y** trae
tonelaje y ley de cobre validos (> 0, el USGS usa -9999 como vacio). Todo lo
demas es **prospecto**. Un sitio esta **explotado** si `Dev_Status` es
"Producer" o "Past Producer".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BBOX_NORTE_CHILE = {
    "lat_min": -28.0,
    "lat_max": -18.0,
    "lon_min": -71.5,
    "lon_max": -67.0,
}

_EXPLOTADO = {"producer", "past producer"}


def clasificar_sitios(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega `estado` ('yacimiento'/'prospecto') y `explotado` (bool).

    Espera las columnas USGS `SiteStatus`, `Tonnage_Mt`, `Cu_pct` y `Dev_Status`.
    """
    faltan = {"SiteStatus", "Tonnage_Mt", "Cu_pct", "Dev_Status"} - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas USGS: {sorted(faltan)}")
    out = df.copy()
    status = out["SiteStatus"].astype(str).str.strip().str.lower()
    ton = pd.to_numeric(out["Tonnage_Mt"], errors="coerce")
    cu = pd.to_numeric(out["Cu_pct"], errors="coerce")
    es_yac = (status == "deposit") & (ton > 0) & (cu > 0)
    out["estado"] = np.where(es_yac, "yacimiento", "prospecto")
    dev = out["Dev_Status"].astype(str).str.strip().str.lower()
    out["explotado"] = dev.isin(_EXPLOTADO)
    return out


def filtrar_bbox(df: pd.DataFrame, bbox: dict = BBOX_NORTE_CHILE) -> pd.DataFrame:
    """Deja los sitios con `lat`/`lon` dentro de la caja (bordes incluidos)."""
    m = (
        (df["lat"] >= bbox["lat_min"])
        & (df["lat"] <= bbox["lat_max"])
        & (df["lon"] >= bbox["lon_min"])
        & (df["lon"] <= bbox["lon_max"])
    )
    return df.loc[m].reset_index(drop=True)


def cargar_usgs(ruta_gdb: str, capa: str = "pCu_deps_pros") -> pd.DataFrame:
    """Lee la capa USGS y devuelve una tabla con `nombre`, `lat`, `lon` y las
    columnas originales, ya filtrada a la caja del norte de Chile y clasificada."""
    import geopandas as gpd

    g = gpd.read_file(ruta_gdb, layer=capa).to_crs(4326)
    df = pd.DataFrame(g.drop(columns="geometry"))
    df["lon"] = g.geometry.x.to_numpy()
    df["lat"] = g.geometry.y.to_numpy()
    df["nombre"] = df["Name"].astype(str).str.strip()
    df = filtrar_bbox(df)
    df = clasificar_sitios(df)
    df = df.sort_values(["lat", "lon"]).reset_index(drop=True)
    df.insert(0, "sitio_id", np.arange(len(df)))
    return df
