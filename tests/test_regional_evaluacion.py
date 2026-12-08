"""Tests de la evaluacion regional (sin red, con ventanas sinteticas)."""

import numpy as np
import pandas as pd
import pytest

from mineralmap.regional import evaluacion as ev
from mineralmap.regional.grilla import Ventana


def _guardar(tmp_path, id_, grupo, tipo="grupo", pf=False, tam=672):
    rng = np.random.default_rng(0)
    cubo = rng.random((3, tam, tam)).astype(np.float32)
    lab = np.zeros((tam, tam), np.uint8)
    lab[300:372, 300:372] = 1
    lab[0:10, :] = 255
    ruta = tmp_path / f"{id_}.npz"
    np.savez(
        ruta,
        cubo=cubo,
        nube=np.zeros((tam, tam), bool),
        sin_dato=np.zeros((tam, tam), bool),
        x0=0.0,
        y0=20160.0,
        grupo=grupo,
        prueba_final=pf,
        tipo=tipo,
    )
    np.savez(
        tmp_path / f"{id_}_lab.npz", minero=np.zeros((tam, tam), bool), etiqueta=lab
    )
    return ruta


def test_listar_ignora_archivos_de_etiquetas_y_ventanas_sin_etiqueta(tmp_path):
    _guardar(tmp_path, "g001_0", 1)
    _guardar(tmp_path, "f000", -1, "fondo")
    (tmp_path / "f000_lab.npz").unlink()
    infos = ev.listar_ventanas(str(tmp_path))
    assert [i.id for i in infos] == ["g001_0"]


def test_muestrear_nunca_toma_255_y_respeta_topes(tmp_path):
    _guardar(tmp_path, "g001_0", 1)
    info = ev.listar_ventanas(str(tmp_path))[0]
    df = ev.muestrear_ventana(info, np.random.default_rng(0), max_pos=100, max_neg=500)
    assert set(df["y"].unique()) <= {0, 1}
    assert (df["y"] == 1).sum() == 100 and (df["y"] == 0).sum() == 500


def test_submuestreo_10_a_1():
    df = pd.DataFrame({"y": [1] * 5 + [0] * 200})
    out = ev.submuestrear(df, 10, np.random.default_rng(0))
    assert (out["y"] == 1).sum() == 5 and (out["y"] == 0).sum() == 50


def test_lejos_de():
    ok = ev.lejos_de([0, 5000, 20000], [0, 0, 0], [0], [0], 10_000)
    assert ok.tolist() == [False, False, True]


def test_azar_captura_cerca_del_10_por_ciento():
    v = Ventana(0.0, 20160.0)
    d = {
        "minero": np.zeros((672, 672), bool),
        "nube": np.zeros((672, 672), bool),
        "sin_dato": np.zeros((672, 672), bool),
        "etiqueta": np.zeros((672, 672), np.uint8),
    }
    rng = np.random.default_rng(0)
    sx = rng.uniform(0, 20160, 500)
    sy = rng.uniform(0, 20160, 500)
    score = ev.puntuar("azar", np.zeros((1, 672, 672), np.float32), rng)
    r = ev.evaluar_mapa(score, d, v, sx, sy)
    assert r["azar"] == pytest.approx(0.10, abs=1e-3)
    assert 0.06 < r["captura"] < 0.14


def test_mapa_perfecto_captura_todo_y_mina_no_cuenta():
    v = Ventana(0.0, 20160.0)
    score = np.zeros((672, 672))
    score[330:340, 330:340] = 1.0
    minero = np.zeros((672, 672), bool)
    minero[100, 100] = True
    d = {
        "minero": minero,
        "nube": np.zeros_like(minero),
        "sin_dato": np.zeros_like(minero),
        "etiqueta": np.zeros((672, 672), np.uint8),
    }
    x = [335 * 30 + 15, 100 * 30 + 15]
    y = [20160 - (335 * 30 + 15), 20160 - (100 * 30 + 15)]
    r = ev.evaluar_mapa(score, d, v, x, y)
    assert r["n_capturados"] == 1 and r["n_evaluados"] == 1 and r["n_invalidos"] == 1


def test_resumir_agrega_capturados_sobre_evaluados():
    df = pd.DataFrame(
        {
            "modelo": ["a", "a"],
            "grupo": [1, 2],
            "n_capturados": [1, 0],
            "n_evaluados": [2, 2],
            "n_invalidos": [0, 0],
            "azar": [0.1, 0.1],
            "auc": [0.6, 0.4],
        }
    )
    r = ev.resumir(df).iloc[0]
    assert r["captura"] == pytest.approx(0.25) and r["lift"] == pytest.approx(2.5)


def test_sitios_propios_lee_el_plan(tmp_path):
    ruta = tmp_path / "plan.csv"
    pd.DataFrame(
        {"id": ["g001_0", "g001_1", "f000"], "sitios": ["1;2", "3", ""]}
    ).to_csv(ruta, index=False)
    p = ev.sitios_propios(str(ruta))
    assert p == {"g001_0": [1, 2], "g001_1": [3], "f000": []}


def test_elegir_mejor_ignora_azar_y_desempata_por_auc():
    esc = pd.DataFrame(
        {
            "modelo": ["azar", "a", "b", "c"],
            "captura": [0.9, 0.3, 0.3, 0.1],
            "auc_medio": [0.5, 0.6, 0.7, 0.9],
        }
    )
    assert ev.elegir_mejor(esc) == "b"
