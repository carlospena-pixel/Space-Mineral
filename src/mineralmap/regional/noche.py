"""Piezas comunes de los modelos de la noche: Prithvi-EO-2.0 y el autoencoder
por pixel (scripts/regional_prithvi.py y scripts/regional_autoencoder.py).

Todo lo que se puede probar sin datos ni GPU vive aqui: pliegues desde
`outputs/regional/folds.json`, seleccion de la muestra de prueba, bandas
equivalentes a HLS, bandas EMIT sin absorcion de agua, recorte de la GLT y el
paso del error de reconstruccion a un puntaje 0 a 1.
"""

from __future__ import annotations

import json

import numpy as np

# ------------------------------------------------------------------ pliegues
FONDO = 10_000  # las claves >= FONDO son ventanas de fondo (ver regional_dl)


def cargar_folds(ruta: str = "outputs/regional/folds.json") -> dict[int, int]:
    """Clave (grupo o 10000 + j de fondo) -> pliegue 0..4."""
    with open(ruta, encoding="utf-8") as f:
        return {int(c): int(k) for c, k in json.load(f).items()}


def verificar_folds(folds: dict[int, int], claves) -> list[int]:
    """Claves que no tienen pliegue en `folds` (debe quedar vacio)."""
    return sorted(int(c) for c in set(claves) if int(c) not in folds)


def elegir_muestra(infos, clave: dict, folds: dict, n: int = 3, fold: int = 0):
    """`n` ventanas para una prueba rapida del pliegue `fold`: una ventana de
    grupo de validacion, una de grupo de entrenamiento y el resto de fondo de
    entrenamiento. Asi el pliegue tiene con que entrenar y que evaluar."""
    va = [i for i in infos if folds[clave[i.id]] == fold and i.tipo == "grupo"]
    tr_g = [i for i in infos if folds[clave[i.id]] != fold and i.tipo == "grupo"]
    tr_f = [i for i in infos if folds[clave[i.id]] != fold and i.tipo != "grupo"]
    if not va or not tr_g:
        raise ValueError(f"el pliegue {fold} no tiene ventanas de grupo suficientes")
    out = [va[0], tr_g[0]] + tr_f[: max(0, n - 2)]
    return out[:n]


# ---------------------------------------------------------------- Prithvi
# Bandas HLS que usa Prithvi-EO-2.0 y su equivalente Sentinel-2:
# azul B02, verde B03, rojo B04, NIR angosto B8A, SWIR 1 B11, SWIR 2 B12.
HLS_S2 = ["B02", "B03", "B04", "B8A", "B11", "B12"]
HLS_NOMBRES = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
# Media y desviacion del pre-entrenamiento de Prithvi-EO-2.0 (reflectancia x 10000).
PRITHVI_MEDIA = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
PRITHVI_DESV = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]


def indices_hls(nombres) -> list[int]:
    """Posicion de las bandas HLS_S2 dentro de `nombres` (las 17 capas)."""
    nombres = [str(n) for n in nombres]
    return [nombres.index(b) for b in HLS_S2]


def normalizacion_prithvi(escala: float = 1e4):
    """(media, desv) para cubos en reflectancia 0 a 1: se divide la estadistica
    de Prithvi por `escala` en vez de multiplicar el cubo."""
    return (
        np.asarray(PRITHVI_MEDIA, np.float32) / escala,
        np.asarray(PRITHVI_DESV, np.float32) / escala,
    )


# -------------------------------------------------------------------- EMIT
# Absorciones de agua atmosferica (nm) y borde ruidoso del SWIR.
AGUA_NM = ((1320.0, 1450.0), (1770.0, 1970.0))
MAX_NM = 2450.0


def bandas_sin_agua(wl) -> np.ndarray:
    """Mascara booleana: True en las bandas que se usan (fuera del agua y del
    borde > 2450 nm). Depende solo de la longitud de onda, asi todos los
    granulos quedan con las mismas bandas."""
    wl = np.asarray(wl, float)
    ok = np.isfinite(wl) & (wl <= MAX_NM)
    for a, b in AGUA_NM:
        ok &= ~((wl >= a) & (wl <= b))
    return ok


def recorte_glt(transform, forma, bounds, margen: int = 3):
    """(fila0, fila1, col0, col1) de la grilla de la GLT que cubre `bounds`
    (xmin, ymin, xmax, ymax en el CRS de la GLT), con `margen` pixeles extra y
    recortado al tamano `forma` (alto, ancho). Vacio si no se tocan."""
    inv = ~transform
    xs = [bounds[0], bounds[2], bounds[0], bounds[2]]
    ys = [bounds[1], bounds[1], bounds[3], bounds[3]]
    cs = [inv.a * x + inv.b * y + inv.c for x, y in zip(xs, ys)]
    fs = [inv.d * x + inv.e * y + inv.f for x, y in zip(xs, ys)]
    f0 = int(np.floor(min(fs))) - margen
    f1 = int(np.ceil(max(fs))) + margen
    c0 = int(np.floor(min(cs))) - margen
    c1 = int(np.ceil(max(cs))) + margen
    f0, c0 = max(f0, 0), max(c0, 0)
    f1, c1 = min(f1, forma[0]), min(c1, forma[1])
    return f0, max(f0, f1), c0, max(c0, c1)


def orto_recorte(cubo_sensor: np.ndarray, glt: np.ndarray, nodata: int = 0):
    """Lleva un cubo (bandas, downtrack, crosstrack) a la grilla de un recorte
    de la GLT (alto, ancho, 2; indices 1-based, `nodata` = sin dato).
    Devuelve (bandas, alto, ancho) float32 con NaN sin dato."""
    n = cubo_sensor.shape[0]
    out = np.full((n,) + glt.shape[:2], np.nan, np.float32)
    ok = np.all(glt != nodata, axis=-1)
    if ok.any():
        cols = glt[..., 0][ok].astype(np.int64) - 1
        filas = glt[..., 1][ok].astype(np.int64) - 1
        out[:, ok] = cubo_sensor[:, filas, cols]
    return out


# ------------------------------------------------------------- autoencoder
def error_a_puntaje(err, ref: float) -> np.ndarray:
    """Error de reconstruccion -> puntaje 0 a 1 con e / (e + ref).

    `ref` es la mediana del error en los pixeles de entrenamiento: un pixel
    tipico queda en 0,5 y uno muy anomalo se acerca a 1. Es estrictamente
    creciente, asi no crea empates que muevan el 10 % superior."""
    e = np.asarray(err, np.float64)
    ref = float(ref) if ref and np.isfinite(ref) and ref > 0 else 1.0
    out = np.full(e.shape, np.nan)
    ok = np.isfinite(e)
    out[ok] = np.maximum(e[ok], 0) / (np.maximum(e[ok], 0) + ref)
    return out


def capas_autoencoder(n_in: int, latente: int) -> list[int]:
    """Anchos del codificador: n_in -> ocultas -> latente."""
    h1 = int(min(256, max(2 * n_in, 16)))
    h2 = int(min(64, max(n_in, 8)))
    return [n_in, h1, h2, latente]


def construir_autoencoder(n_in: int, latente: int):
    """MLP simetrico por pixel: codificador y decodificador con GELU."""
    import torch.nn as nn

    anchos = capas_autoencoder(n_in, latente)

    def pila(a):
        capas = []
        for i in range(len(a) - 1):
            capas.append(nn.Linear(a[i], a[i + 1]))
            if i < len(a) - 2:
                capas.append(nn.GELU())
        return nn.Sequential(*capas)

    class AutoencoderPixel(nn.Module):
        def __init__(self):
            super().__init__()
            self.codificador = pila(anchos)
            self.decodificador = pila(anchos[::-1])

        def forward(self, x):
            return self.decodificador(self.codificador(x))

    return AutoencoderPixel()


def errores_reconstruccion(modelo, X: np.ndarray, device, lote: int = 65536):
    """Error cuadratico medio por fila de X (ya normalizado)."""
    import torch

    out = np.empty(len(X), np.float64)
    modelo.eval()
    with torch.no_grad():
        for b in range(0, len(X), lote):
            xb = torch.from_numpy(np.ascontiguousarray(X[b : b + lote])).to(device)
            out[b : b + lote] = ((modelo(xb) - xb) ** 2).mean(1).double().cpu().numpy()
    return out
