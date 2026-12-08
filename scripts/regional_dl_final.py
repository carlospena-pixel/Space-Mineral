"""Reentrena una red (cnn1d o unet) con TODAS las ventanas entrenables para la
prueba final. Reutiliza el codigo de los folds de `regional_dl.py` con un
reparto donde ninguna ventana entrenable queda en validacion (fold 0 vacio).
La parada temprana sigue usando ~15 % de los grupos de entrenamiento.
"""

from __future__ import annotations

import regional_dl as R
import yaml


def entrenar_y_puntuador(nombre, entren, sitios, sp):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clave = {
        i.id: (i.grupo if i.tipo == "grupo" else 10_000 + j)
        for j, i in enumerate(entren)
    }
    folds = {c: 1 + (n % 4) for n, c in enumerate(sorted(set(clave.values())))}
    R.FOLDS = [0]
    R.DIR_MOD = R.os.path.join(R.OUT, "modelos_final")
    R.os.makedirs(R.DIR_MOD, exist_ok=True)
    if nombre == "cnn1d":
        R.correr_cnn1d(sitios, sp, entren, clave, folds, device)
    else:
        with open("configs/dl_unet.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)["gpu" if device == "cuda" else "cpu"]
        R.correr_unet(sitios, sp, entren, clave, folds, device, cfg)
    punt = R.ULTIMO
    return (lambda c: punt(c, None)), -1
