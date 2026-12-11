"""Tests de la base regional: yacimientos, grupos, grilla, etiquetas y features."""

import numpy as np
import pandas as pd
import pytest
import yaml

from mineralmap.regional import etiquetas, features, grilla, grupos, yacimientos
from mineralmap.regional.fuentes import (
    SCL_INVALIDO,
    consulta_overpass,
    geometrias_osm,
    mascara_minera,
    tiles_dem,
)


# ------------------------------------------------------------- yacimientos
def _tabla():
    return pd.DataFrame(
        {
            "SiteStatus": ["deposit", "deposit", "prospect", "deposit"],
            "Tonnage_Mt": [100.0, -9999.0, -9999.0, 50.0],
            "Cu_pct": [0.5, 0.4, -9999.0, -9999.0],
            "Dev_Status": ["Producer", "Prospect", "Occurrence", "Past Producer"],
            "lat": [-20.0, -27.9, -17.0, -22.0],
            "lon": [-69.0, -70.0, -69.0, -71.6],
        }
    )


def test_yacimiento_exige_deposit_tonelaje_y_ley():
    out = yacimientos.clasificar_sitios(_tabla())
    assert out["estado"].tolist() == [
        "yacimiento",
        "prospecto",
        "prospecto",
        "prospecto",
    ]


def test_explotado_segun_dev_status():
    out = yacimientos.clasificar_sitios(_tabla())
    assert out["explotado"].tolist() == [True, False, False, True]


def test_clasificar_falla_sin_columnas():
    with pytest.raises(ValueError):
        yacimientos.clasificar_sitios(pd.DataFrame({"SiteStatus": ["deposit"]}))


def test_filtrar_bbox_incluye_bordes_y_saca_lo_de_afuera():
    out = yacimientos.filtrar_bbox(_tabla())
    assert len(out) == 2  # -17 queda al norte; -71.6 queda al oeste
    borde = pd.DataFrame({"lat": [-28.0, -18.0], "lon": [-71.5, -67.0]})
    assert len(yacimientos.filtrar_bbox(borde)) == 2


# ----------------------------------------------------------------- grupos
def test_agrupar_es_transitivo():
    # A-B a 10 km, B-C a 10 km, A-C a 20 km: los tres juntos. D lejos.
    x = np.array([0, 10_000, 20_000, 100_000])
    y = np.zeros(4)
    assert grupos.agrupar(x, y, 15_000).tolist() == [0, 0, 0, 1]


def test_agrupar_no_une_a_15_km_justos():
    assert grupos.agrupar([0, 15_000], [0, 0], 15_000).tolist() == [0, 1]


def _sitios_grupos():
    return pd.DataFrame(
        {
            "grupo": [0, 0, 1, 2, 3, 4, 5, 6],
            "explotado": [True, False, False, False, True, False, False, False],
            "estado": [
                "yacimiento",
                "prospecto",
                "prospecto",
                "prospecto",
                "prospecto",
                "yacimiento",
                "prospecto",
                "prospecto",
            ],
            "nombre": list("ABCDEFGH"),
        }
    )


def test_prueba_final_prefiere_prospectos_sin_explotar_y_es_reproducible():
    s = _sitios_grupos()
    a = grupos.elegir_prueba_final(s, 4, seed=42)
    b = grupos.elegir_prueba_final(s, 4, seed=42)
    assert a == b
    # grupos preferidos: 1, 2, 5, 6 (sin explotar y con prospecto)
    assert set(a) == {1, 2, 5, 6}


def test_prueba_final_completa_con_el_resto_si_faltan_preferidos():
    s = _sitios_grupos()
    a = grupos.elegir_prueba_final(s, 6, seed=42)
    assert {1, 2, 5, 6} <= set(a) and len(a) == 6


def test_grupos_de_prueba_final_quedan_bloqueados(tmp_path):
    s = _sitios_grupos()
    pf = grupos.elegir_prueba_final(s, 5, seed=42)
    ruta = tmp_path / "split.yaml"
    grupos.guardar_split(str(ruta), pf, s)
    assert grupos.cargar_prueba_final(str(ruta)) == pf
    entren = grupos.grupos_entrenables(s["grupo"].to_numpy(), pf)
    assert not set(entren) & set(pf)
    assert set(entren) | set(pf) == set(s["grupo"])


def test_split_del_repo_bloquea_al_menos_5_grupos():
    """El split real versionado: >= 5 grupos y ninguno entrenable."""
    import os

    ruta = "configs/regional_split.yaml"
    if not os.path.exists(ruta):
        pytest.skip("todavia no se genera configs/regional_split.yaml")
    with open(ruta, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    pf = doc["prueba_final"]
    assert len(pf) >= 5
    todos = np.array(doc["todos_los_grupos"])
    assert not set(grupos.grupos_entrenables(todos, pf)) & set(pf)


# ----------------------------------------------------------------- grilla
def test_ventana_tiene_20_16_km_y_alinea_a_30_m():
    v = grilla.ventana_centrada(400_017.0, 7_700_011.0)
    xmin, ymin, xmax, ymax = v.bounds
    assert xmax - xmin == pytest.approx(20_160.0)
    assert ymax - ymin == pytest.approx(20_160.0)
    assert v.x0 % 30 == 0 and v.y0 % 30 == 0


def test_a_pixel_usa_floor():
    v = grilla.Ventana(0.0, 900.0, tam=30)
    rc = v.a_pixel([29.9, 30.0, -0.1], [900.0, 870.1, 899.0])
    assert rc.tolist() == [[0, 0], [0, 1], [0, -1]]


def test_ventana_para_grupo_respeta_margen_y_desplazamiento():
    rng = np.random.default_rng(0)
    xs, ys = np.array([500_000.0, 503_000.0]), np.array([7_600_000.0, 7_601_000.0])
    for _ in range(20):
        v, ok = grilla.ventana_para_grupo(xs, ys, rng)
        assert ok
        assert grilla.margen_minimo(v, xs, ys) >= 4000
        cx, cy = v.centro
        assert np.hypot(cx - xs.mean(), cy - ys.mean()) <= 5000 + 30


def test_ventanas_fondo_lejos_de_sitios():
    rng = np.random.default_rng(1)
    sx, sy = np.array([500_000.0]), np.array([7_600_000.0])
    vs = grilla.ventanas_fondo(5, sx, sy, rng, (400_000, 7_500_000, 600_000, 7_700_000))
    assert len(vs) == 5
    for v in vs:
        assert np.hypot(v.centro[0] - sx[0], v.centro[1] - sy[0]) > 30_000 - 30


def test_lonlat_utm_ida_y_vuelta():
    x, y = grilla.lonlat_a_utm([-69.3], [-21.0])
    lon, lat = grilla.utm_a_lonlat(x, y)
    assert lon[0] == pytest.approx(-69.3) and lat[0] == pytest.approx(-21.0)


# -------------------------------------------------------------- etiquetas
def test_etiquetas_anillo_zona_gris_y_fondo():
    v = grilla.Ventana(0.0, 30_000.0, tam=1000)
    sx, sy = [15_000.0], [15_000.0]
    lab = etiquetas.etiquetar(v, sx, sy)
    d = etiquetas.distancia_minima(v, sx, sy)
    assert (lab[d <= 2000] == 1).all()
    assert (lab[(d > 2000) & (d <= 4000)] == 255).all()
    assert (lab[d > 4000] == 0).all()


def test_etiquetas_invalido_gana_sobre_positivo():
    v = grilla.Ventana(0.0, 3000.0, tam=100)
    inv = np.zeros((100, 100), bool)
    inv[50, 50] = True
    lab = etiquetas.etiquetar(v, [1500.0], [1500.0], invalido=inv)
    assert lab[50, 50] == 255 and lab[49, 49] == 1


def test_etiquetas_sin_sitios_es_todo_cero():
    v = grilla.Ventana(0.0, 300.0, tam=10)
    assert (etiquetas.etiquetar(v, [], []) == 0).all()


# --------------------------------------------------------------- features
def test_cociente_nan_si_denominador_no_positivo():
    out = features.cociente(np.array([1.0, 1.0, np.nan]), np.array([2.0, 0.0, 1.0]))
    assert out[0] == pytest.approx(0.5) and np.isnan(out[1]) and np.isnan(out[2])


def test_derivados_dem_plano_inclinado():
    z = np.tile(np.arange(10) * 30.0, (10, 1))  # sube 30 m por pixel de 30 m
    d = features.derivados_dem(z)
    assert d["pendiente"][5, 5] == pytest.approx(45.0)
    assert d["curvatura"][5, 5] == pytest.approx(0.0)
    assert d["rugosidad"][5, 5] == pytest.approx(30.0 * 6 / 8)


def test_apilar_orden_y_forma():
    b = {k: np.full((4, 4), i + 1.0) for i, k in enumerate(features.BANDAS_S2)}
    cubo = features.apilar(b, np.zeros((4, 4)))
    assert cubo.shape == (len(features.NOMBRES), 4, 4)
    i = features.NOMBRES.index("B11_B12")
    assert cubo[i, 0, 0] == pytest.approx(9.0 / 10.0)


# ---------------------------------------------------------------- fuentes
def test_tiles_dem_nombres():
    t = tiles_dem(-69.5, -21.2, -69.1, -20.9)
    assert "Copernicus_DSM_COG_10_S22_00_W070_00_DEM" in t
    assert "Copernicus_DSM_COG_10_S21_00_W070_00_DEM" in t
    assert len(t) == 2


def test_scl_enmascara_nubes_y_sombras():
    for c in (3, 8, 9, 10):
        assert c in SCL_INVALIDO
    assert 5 not in SCL_INVALIDO  # suelo desnudo es valido


def test_consulta_overpass_incluye_rajos():
    q = consulta_overpass(-28, -71.5, -18, -67)
    assert '"landuse"="quarry"' in q and "mineshaft" in q and "spoil_heap" in q


def test_mascara_minera_con_buffer():
    from shapely.geometry import Point

    v = grilla.Ventana(0.0, 3000.0, tam=100)
    m = mascara_minera(v, [Point(1500.0, 1500.0)], buffer_m=150)
    assert m[50, 50] and not m[0, 0]
    assert 60 < m.sum() < 120  # circulo de 150 m ~ 79 px de 30 m


def test_geometrias_osm_poligono_y_nodo():
    data = {
        "elements": [
            {"type": "node", "lon": -69.0, "lat": -21.0},
            {
                "type": "way",
                "geometry": [
                    {"lon": 0, "lat": 0},
                    {"lon": 1, "lat": 0},
                    {"lon": 1, "lat": 1},
                    {"lon": 0, "lat": 0},
                ],
            },
        ]
    }
    g = geometrias_osm(data)
    assert g[0].geom_type == "Point" and g[1].geom_type == "Polygon"


def test_escala_no_resta_offset_si_ya_esta_aplicado():
    from mineralmap.regional.fuentes import _escala

    asset = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    con = {
        "assets": {"blue": asset},
        "properties": {"earthsearch:boa_offset_applied": True},
    }
    sin = {"assets": {"blue": asset}, "properties": {}}
    assert _escala(con, "blue") == (0.0001, 0.0)
    assert _escala(sin, "blue") == (0.0001, -0.1)


def test_mosaico_rellena_solo_lo_invalido_en_orden():
    from mineralmap.regional.fuentes import mosaico

    b1 = {"B02": np.array([1.0, np.nan, np.nan])}
    b2 = {"B02": np.array([9.0, 2.0, np.nan])}
    b3 = {"B02": np.array([9.0, 9.0, 3.0])}
    inv1 = np.array([False, True, True])
    inv2 = np.array([False, False, True])
    inv3 = np.array([False, False, False])
    b, inv, usados = mosaico([(b1, inv1), (b2, inv2), (b3, inv3)])
    assert (
        b["B02"].tolist() == [1.0, 2.0, 3.0] and not inv.any() and usados == [0, 1, 2]
    )
