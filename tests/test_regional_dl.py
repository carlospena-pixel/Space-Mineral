"""Tests de la preparacion de deep learning regional."""

import numpy as np
import pytest

from mineralmap.regional import dl

torch = pytest.importorskip("torch")


def test_folds_no_parten_grupos_y_usan_los_5():
    f = dl.folds_por_grupo(list(range(23)), k=5, seed=42)
    assert set(f.values()) == {0, 1, 2, 3, 4}
    for k in range(5):
        tr, va = dl.separar(list(f), f, k)
        assert not set(tr) & set(va) and set(tr) | set(va) == set(f)


def test_folds_reproducibles():
    assert dl.folds_por_grupo(range(10), 5, 42) == dl.folds_por_grupo(range(10), 5, 42)


def test_estadisticas_solo_con_las_ventanas_dadas_e_ignoran_255():
    a = np.ones((2, 8, 8), np.float16)
    b = np.full((2, 8, 8), 100, np.float16)
    la = np.zeros((8, 8), np.uint8)
    lb = np.zeros((8, 8), np.uint8)
    m, s = dl.estadisticas([a], [la])
    assert m == pytest.approx([1, 1]) and s == pytest.approx([1, 1])  # std 0 -> 1
    lb[:] = 255
    m2, _ = dl.estadisticas([a, b], [la, lb])
    assert m2 == pytest.approx([1, 1])  # b no aporta: todo 255


def test_normalizar_y_nan_a_cero():
    x = np.array([[[2.0, np.nan]]], np.float32)
    out = dl.normalizar(x, np.array([1.0], np.float32), np.array([2.0], np.float32))
    assert out[0, 0, 0] == pytest.approx(0.5) and out[0, 0, 1] == 0.0


def test_pesos_clase_inversos():
    l = np.array([[0, 0, 0, 1, 255]], np.uint8)
    pn, pp = dl.pesos_clase([l])
    assert pp / pn == pytest.approx(3.0)


def test_muestrear_parches_dentro_de_la_ventana():
    rng = np.random.default_rng(0)
    lab = np.zeros((64, 64), np.uint8)
    lab[30, 30] = 1
    coords = dl.muestrear_parches([np.zeros((1, 64, 64))], [lab], 50, 16, rng)
    for i, f0, c0 in coords:
        assert 0 <= f0 <= 48 and 0 <= c0 <= 48


def test_perdida_ignora_255():
    logits = torch.tensor([[10.0, -10.0, 123.0]])
    y = torch.tensor([[1, 0, 255]])
    l = dl.perdida_enmascarada(logits, y, 1.0, 1.0)
    assert float(l) < 1e-3  # el 123 con etiqueta 255 no cuenta
    assert float(dl.perdida_enmascarada(logits, torch.full_like(y, 255), 1, 1)) == 0.0


def test_unet_forma_de_salida():
    m = dl.construir_unet(17, base=8, niveles=3)
    out = m(torch.zeros(2, 17, 64, 64))
    assert out.shape == (2, 64, 64)


def test_cnn1d_forma_de_salida():
    m = dl.construir_cnn1d(10, 7)
    assert m(torch.zeros(5, 17)).shape == (5,)


def test_parada_temprana():
    p = dl.ParadaTemprana(paciencia=2)
    assert p.paso(1.0, 0) == (True, False)
    assert p.paso(1.1, 1) == (False, False)
    assert p.paso(1.2, 2) == (False, True)
    assert p.epoca_mejor == 0


def test_predecir_ventana_cubre_todo():
    m = dl.construir_unet(2, base=4, niveles=2)
    cubo = np.zeros((2, 100, 100), np.float16)
    p = dl.predecir_ventana_unet(
        m, cubo, np.zeros(2, np.float32), np.ones(2, np.float32), 32, "cpu", solape=8
    )
    assert p.shape == (100, 100) and np.isfinite(p).all()


def test_pesos_parches_usan_la_distribucion_muestreada():
    lab = np.zeros((10, 10), np.uint8)
    lab[:5, :5] = 1  # 25 % positivos en la ventana
    # un parche que cae entero sobre positivos y otro entero sobre negativos
    coords = [(0, 0, 0), (0, 5, 5)]
    pn, pp = dl.pesos_clase_parches([lab], coords, 5)
    assert pn == pytest.approx(pp)  # 50/50 en los parches: sin recompensar
