"""Tests de la fase EMIT regional (sin red)."""

import numpy as np
import pytest
from shapely.geometry import box

from mineralmap.regional import emit as E


def test_profundidad_de_banda_absorcion_y_plano():
    # continuo 0,5 en los dos hombros; centro 0,4 -> 1 - 0,4/0,5 = 0,2
    assert E.profundidad_banda(0.4, 0.5, 0.5, 2200, 2120, 2250) == pytest.approx(0.2)
    # espectro plano: sin absorcion
    assert E.profundidad_banda(0.5, 0.5, 0.5, 2200, 2120, 2250) == pytest.approx(0.0)


def test_profundidad_continuo_inclinado():
    # hombros 0,4 (2120) y 0,6 (2250); continuo en 2200 = 0,4 + 80/130*0,2
    cont = 0.4 + (80 / 130) * 0.2
    out = E.profundidad_banda(0.5, 0.4, 0.6, 2200, 2120, 2250)
    assert out == pytest.approx(1 - 0.5 / cont, rel=1e-5)


def test_profundidad_nan_sin_dato_o_continuo_no_positivo():
    out = E.profundidad_banda(
        np.array([np.nan, 0.1]),
        np.array([0.5, 0.0]),
        np.array([0.5, 0.0]),
        2200,
        2120,
        2250,
    )
    assert np.isnan(out).all()


def test_bandas_necesarias_elige_la_mas_cercana():
    wl = np.arange(380, 2500, 7.4)
    idx = E.bandas_necesarias(wl)
    c, i, d = idx["alOH_2200"]
    assert abs(wl[c] - 2200) < 4 and abs(wl[i] - 2120) < 4 and abs(wl[d] - 2250) < 4


def test_cobertura_y_eleccion_menos_nubes():
    caja = box(0, 0, 1, 1)
    assert E.cobertura([box(0, 0, 0.5, 1)], caja) == pytest.approx(0.5)
    cands = [
        dict(id="a", cob=1.0, nubes=20.0),
        dict(id="b", cob=0.6, nubes=2.0),
        dict(id="c", cob=0.3, nubes=0.0),
    ]
    assert E.elegir_por_ventana(cands)["id"] == "b"  # c no cubre lo minimo
    assert E.elegir_por_ventana([dict(id="c", cob=0.3, nubes=0.0)]) is None


class _Resp:
    def __init__(self, datos):
        self.datos = datos

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for k in range(0, len(self.datos), chunk_size):
            yield self.datos[k : k + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Sesion:
    def get(self, url, stream, timeout):
        return _Resp(b"x" * 3_000_000)


def test_descarga_limitada_respeta_velocidad_y_no_deja_part(tmp_path):
    import time

    destino = tmp_path / "a.nc"
    t = time.time()
    n = E.descargar_limitado(_Sesion(), "u", str(destino), max_mbps=10.0, trozo=500_000)
    assert n == 3_000_000 and destino.exists() and not (tmp_path / "a.nc.part").exists()
    assert time.time() - t >= 0.25  # 3 MB a 10 MB/s = 0,3 s


def test_a_ventana_reproyecta_a_672():
    from affine import Affine
    from rasterio.crs import CRS

    from mineralmap.regional.grilla import lonlat_a_utm, ventana_centrada

    x, y = lonlat_a_utm([-69.0], [-21.0])
    v = ventana_centrada(float(x[0]), float(y[0]))
    arr = np.ones((400, 400), np.float32)
    tr = Affine(0.0006, 0, -69.12, 0, -0.0006, -20.88)
    out = E.a_ventana(arr, tr, CRS.from_epsg(4326), v, True)
    assert out.shape == (672, 672) and np.nanmax(out) == pytest.approx(1.0)
