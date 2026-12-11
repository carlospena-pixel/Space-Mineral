"""Deep learning regional: folds por grupo, normalizacion, parches y redes.

Reglas que este modulo hace cumplir:
- Ningun grupo queda partido entre entrenamiento y validacion (`folds_por_grupo`).
- Las estadisticas de normalizacion salen SOLO de las ventanas de entrenamiento
  del fold (`estadisticas`).
- La perdida ignora los 255 (`perdida_enmascarada`).

Las ventanas se leen con memmap desde una copia float16 (`cache_float16`), asi
la RAM no limita cuantas ventanas entran.
"""

from __future__ import annotations

import os

import numpy as np

IGN = 255


# ------------------------------------------------------------------ folds
def folds_por_grupo(grupos, k: int = 5, seed: int = 42) -> dict[int, int]:
    """Asigna cada grupo a un fold 0..k-1 (barajado con semilla y en ronda)."""
    g = np.unique(np.asarray(grupos))
    g = np.random.default_rng(seed).permutation(g)
    return {int(x): i % k for i, x in enumerate(g)}


def separar(claves, folds: dict[int, int], fold: int):
    """(entrenamiento, validacion) segun el fold de cada clave."""
    tr = [c for c in claves if folds[c] != fold]
    va = [c for c in claves if folds[c] == fold]
    return tr, va


# ------------------------------------------------------------------ cache
def cache_float16(ruta_npz: str, dir_cache: str) -> tuple[str, str]:
    """Escribe (una vez) cubo float16 y etiqueta uint8 como .npy para memmap."""
    os.makedirs(dir_cache, exist_ok=True)
    base = os.path.join(dir_cache, os.path.basename(ruta_npz)[:-4])
    rc, rl = base + "_cubo.npy", base + "_lab.npy"
    if not (os.path.exists(rc) and os.path.exists(rl)):
        with np.load(ruta_npz) as z:
            np.save(rc, z["cubo"].astype(np.float16))
        with np.load(ruta_npz[:-4] + "_lab.npz") as z:
            np.save(rl, z["etiqueta"].astype(np.uint8))
    return rc, rl


def abrir(rc: str, rl: str):
    return np.load(rc, mmap_mode="r"), np.load(rl, mmap_mode="r")


# ------------------------------------------------------------ normalizacion
def estadisticas(cubos, etiquetas, n_por_ventana: int = 20000, seed: int = 0):
    """Media y desviacion por canal con pixeles validos (etiqueta != 255) de las
    ventanas dadas. Se llama solo con las ventanas de entrenamiento."""
    rng = np.random.default_rng(seed)
    muestras = []
    for c, l in zip(cubos, etiquetas):
        idx = np.flatnonzero(np.asarray(l).ravel() != IGN)
        if len(idx) == 0:
            continue
        idx = np.sort(rng.choice(idx, min(n_por_ventana, len(idx)), replace=False))
        n = c.shape[0]
        muestras.append(np.asarray(c).reshape(n, -1)[:, idx].astype(np.float64).T)
    X = np.concatenate(muestras)
    X = X[np.all(np.isfinite(X), axis=1)]
    media = X.mean(0)
    desv = X.std(0)
    desv[desv < 1e-6] = 1.0
    return media.astype(np.float32), desv.astype(np.float32)


def normalizar(x: np.ndarray, media, desv) -> np.ndarray:
    """(x - media) / desv por canal (eje 0), NaN -> 0."""
    x = (np.asarray(x, np.float32) - media[:, None, None]) / desv[:, None, None]
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def pesos_clase(etiquetas) -> tuple[float, float]:
    """(peso_neg, peso_pos) inversos a la frecuencia, ignorando 255."""
    n_pos = sum(int((np.asarray(l) == 1).sum()) for l in etiquetas)
    n_neg = sum(int((np.asarray(l) == 0).sum()) for l in etiquetas)
    tot = n_pos + n_neg
    if n_pos == 0 or n_neg == 0:
        return 1.0, 1.0
    return tot / (2 * n_neg), tot / (2 * n_pos)


def pesos_clase_parches(etiquetas, coords, tam: int) -> tuple[float, float]:
    """Como `pesos_clase`, pero con la distribucion de los parches que de verdad
    se muestrean. Si los parches ya sobrerrepresentan positivos (muestreo
    centrado en positivos), los pesos no deben volver a compensarlo."""
    trozos = [
        np.asarray(etiquetas[i][f0 : f0 + tam, c0 : c0 + tam]) for i, f0, c0 in coords
    ]
    return pesos_clase(trozos)


# ----------------------------------------------------------------- parches
def muestrear_parches(cubos, etiquetas, n: int, tam: int, rng, frac_pos: float = 0.5):
    """Lista de (i_ventana, fila0, col0). Una fraccion `frac_pos` de los parches
    se centra en un pixel positivo (si la ventana tiene) para que la red los vea."""
    out = []
    H = etiquetas[0].shape[0]
    con_pos = [i for i, l in enumerate(etiquetas) if (np.asarray(l) == 1).any()]
    pos_idx = {i: np.argwhere(np.asarray(etiquetas[i]) == 1) for i in con_pos}
    for _ in range(n):
        if con_pos and rng.random() < frac_pos:
            i = int(rng.choice(con_pos))
            f, c = pos_idx[i][rng.integers(len(pos_idx[i]))]
            f0 = int(
                np.clip(
                    f - tam // 2 + rng.integers(-tam // 4, tam // 4 + 1), 0, H - tam
                )
            )
            c0 = int(
                np.clip(
                    c - tam // 2 + rng.integers(-tam // 4, tam // 4 + 1), 0, H - tam
                )
            )
        else:
            i = int(rng.integers(len(cubos)))
            f0, c0 = int(rng.integers(0, H - tam + 1)), int(
                rng.integers(0, H - tam + 1)
            )
        out.append((i, f0, c0))
    return out


def armar_lote(cubos, etiquetas, coords, tam, media, desv, aumentar: bool, rng):
    xs, ys = [], []
    for i, f0, c0 in coords:
        x = normalizar(cubos[i][:, f0 : f0 + tam, c0 : c0 + tam], media, desv)
        y = np.asarray(etiquetas[i][f0 : f0 + tam, c0 : c0 + tam]).astype(np.int64)
        if aumentar:
            k = int(rng.integers(4))
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
            if rng.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        xs.append(np.ascontiguousarray(x))
        ys.append(np.ascontiguousarray(y))
    return np.stack(xs), np.stack(ys)


# ------------------------------------------------------------------- redes
def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def construir_unet(in_ch: int, base: int = 16, niveles: int = 4):
    """U-Net pequena: `niveles` bloques de bajada (conv-BN-ReLU x2 + maxpool) y
    sus subidas con conexiones de salto. Salida: 1 logit por pixel."""
    torch, nn, F = _torch()

    def bloque(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )

    class SmallUNet(nn.Module):
        def __init__(self):
            super().__init__()
            chs = [base * 2**i for i in range(niveles + 1)]
            self.bajadas = nn.ModuleList()
            prev = in_ch
            for c in chs[:-1]:
                self.bajadas.append(bloque(prev, c))
                prev = c
            self.fondo = bloque(chs[-2], chs[-1])
            self.ups = nn.ModuleList()
            self.subidas = nn.ModuleList()
            for c in reversed(chs[:-1]):
                self.ups.append(nn.ConvTranspose2d(c * 2, c, 2, stride=2))
                self.subidas.append(bloque(c * 2, c))
            self.salida = nn.Conv2d(chs[0], 1, 1)
            self.drop = nn.Dropout2d(0.2)

        def forward(self, x):
            saltos = []
            for b in self.bajadas:
                x = b(x)
                saltos.append(x)
                x = F.max_pool2d(x, 2)
            x = self.drop(self.fondo(x))
            for up, b, s in zip(self.ups, self.subidas, reversed(saltos)):
                x = b(torch.cat([up(x), s], 1))
            return self.salida(x)[:, 0]

    return SmallUNet()


def construir_cnn1d(n_bandas: int = 10, n_extra: int = 7):
    """CNN 1D espectral: convoluciones sobre el espectro de las `n_bandas`
    (ordenadas por longitud de onda) y una capa densa que suma `n_extra`
    features del pixel (indices y DEM). Salida: 1 logit por pixel."""
    torch, nn, F = _torch()

    class CNN1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.Conv1d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 32, 3, padding=1),
                nn.ReLU(),
            )
            self.denso = nn.Sequential(
                nn.Linear(32 * n_bandas + n_extra, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 1),
            )

        def forward(self, x):  # x: (N, n_bandas + n_extra)
            esp = self.conv(x[:, None, :n_bandas]).flatten(1)
            return self.denso(torch.cat([esp, x[:, n_bandas:]], 1))[:, 0]

    return CNN1D()


def perdida_enmascarada(logits, y, peso_neg: float, peso_pos: float):
    """BCE con pesos por clase que ignora los pixeles 255. Devuelve 0 si no hay
    pixeles validos en el lote."""
    torch, nn, F = _torch()
    valido = y != IGN
    if not valido.any():
        return logits.sum() * 0.0
    yv = y[valido].float()
    w = torch.where(
        yv > 0.5,
        torch.as_tensor(peso_pos, device=yv.device),
        torch.as_tensor(peso_neg, device=yv.device),
    )
    return F.binary_cross_entropy_with_logits(logits[valido], yv, weight=w)


class ParadaTemprana:
    """Para cuando la perdida de validacion no mejora en `paciencia` epocas."""

    def __init__(self, paciencia: int = 6):
        self.paciencia = paciencia
        self.mejor = float("inf")
        self.epoca_mejor = -1
        self.sin_mejora = 0

    def paso(self, valor: float, epoca: int) -> tuple[bool, bool]:
        """(mejoro, parar)."""
        if valor < self.mejor - 1e-5:
            self.mejor, self.epoca_mejor, self.sin_mejora = valor, epoca, 0
            return True, False
        self.sin_mejora += 1
        return False, self.sin_mejora >= self.paciencia


def predecir_ventana_unet(
    modelo, cubo, media, desv, tam: int, device, solape: int = 32
):
    """Puntaje (sigmoide) de una ventana completa con parches solapados."""
    torch, nn, F = _torch()
    n, H, W = cubo.shape
    suma = np.zeros((H, W), np.float32)
    cuenta = np.zeros((H, W), np.float32)
    paso = tam - solape
    inicios = list(range(0, H - tam + 1, paso))
    if inicios[-1] != H - tam:
        inicios.append(H - tam)
    modelo.eval()
    with torch.no_grad():
        for f0 in inicios:
            for c0 in inicios:
                x = normalizar(cubo[:, f0 : f0 + tam, c0 : c0 + tam], media, desv)
                t = torch.from_numpy(x[None]).to(device)
                p = torch.sigmoid(modelo(t))[0].float().cpu().numpy()
                suma[f0 : f0 + tam, c0 : c0 + tam] += p
                cuenta[f0 : f0 + tam, c0 : c0 + tam] += 1
    return suma / np.maximum(cuenta, 1)
