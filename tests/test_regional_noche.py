"""Tests de las piezas de los modelos de la noche (Prithvi y autoencoder)."""

import json

import numpy as np
import pytest
from rasterio.transform import Affine

from mineralmap.regional import noche
from mineralmap.regional.evaluacion import InfoVentana
from mineralmap.regional.features import NOMBRES


def test_bandas_hls_son_las_seis_equivalentes():
    idx = noche.indices_hls(NOMBRES)
    assert [NOMBRES[i] for i in idx] == ["B02", "B03", "B04", "B8A", "B11", "B12"]
    media, desv = noche.normalizacion_prithvi()
    assert media.shape == desv.shape == (6,)
    assert media[0] == pytest.approx(0.1087)  # 1087 / 10000


def test_bandas_sin_agua_quitan_absorciones_y_borde():
    wl = np.array([500.0, 1380.0, 1600.0, 1850.0, 2200.0, 2480.0, np.nan])
    assert noche.bandas_sin_agua(wl).tolist() == [
        True,
        False,
        True,
        False,
        True,
        False,
        False,
    ]


def test_error_a_puntaje_creciente_y_entre_0_y_1():
    e = np.array([0.0, 0.5, 1.0, 10.0, np.nan])
    s = noche.error_a_puntaje(e, 1.0)
    assert s[0] == 0 and s[2] == pytest.approx(0.5) and np.isnan(s[4])
    assert np.all(np.diff(s[:4]) > 0) and np.all(s[:4] < 1)


def test_folds_json_y_claves_faltantes(tmp_path):
    ruta = tmp_path / "folds.json"
    ruta.write_text(json.dumps({"0": 1, "10003": 4}))
    f = noche.cargar_folds(str(ruta))
    assert f == {0: 1, 10003: 4}
    assert noche.verificar_folds(f, [0, 10003, 7]) == [7]


def _info(id_, grupo, tipo):
    return InfoVentana(id_, "", grupo, tipo, False, 0.0, 0.0)


def test_muestra_tiene_validacion_y_entrenamiento():
    infos = [_info("g0", 0, "grupo"), _info("g1", 1, "grupo"), _info("f0", -1, "fondo")]
    clave = {"g0": 0, "g1": 1, "f0": 10_002}
    folds = {0: 0, 1: 2, 10_002: 3}
    m = noche.elegir_muestra(infos, clave, folds, 3, fold=0)
    assert [i.id for i in m] == ["g0", "g1", "f0"]
    assert folds[clave[m[0].id]] == 0 and all(folds[clave[i.id]] != 0 for i in m[1:])


def test_recorte_glt_y_orto():
    t = Affine(1.0, 0, 0, 0, -1.0, 10.0)  # pixel 1x1, origen (0, 10)
    f0, f1, c0, c1 = noche.recorte_glt(t, (10, 10), (2, 5, 4, 8), margen=0)
    assert (f0, f1, c0, c1) == (2, 5, 2, 4)
    assert noche.recorte_glt(t, (10, 10), (50, 50, 60, 60), margen=0)[1] == 0
    sensor = np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3)
    glt = np.array([[[1, 1], [3, 2]], [[0, 0], [2, 1]]])  # (col, fila) 1-based
    o = noche.orto_recorte(sensor, glt)
    assert o[:, 0, 0].tolist() == sensor[:, 0, 0].tolist()
    assert o[:, 0, 1].tolist() == sensor[:, 1, 2].tolist()
    assert np.all(np.isnan(o[:, 1, 0]))


def test_autoencoder_reconstruye_la_forma():
    torch = pytest.importorskip("torch")
    m = noche.construir_autoencoder(17, 4)
    x = torch.randn(5, 17)
    assert m(x).shape == (5, 17)
    assert noche.capas_autoencoder(244, 12) == [244, 256, 64, 12]
    e = noche.errores_reconstruccion(m, x.numpy(), "cpu", lote=2)
    assert e.shape == (5,) and np.all(e >= 0)
