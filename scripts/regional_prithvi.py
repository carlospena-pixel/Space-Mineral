"""Prithvi-EO-2.0 (NASA e IBM) ajustado por pliegue sobre las ventanas Sentinel-2.

Backbone pre-entrenado con HLS (terratorch, pesos de Hugging Face) y un
decodificador liviano que sube de 1/16 a la resolucion del parche y da 1 logit
por pixel. Entra con las 6 bandas Sentinel-2 equivalentes a HLS: B02, B03, B04,
B8A, B11 y B12, normalizadas con la media y desviacion del pre-entrenamiento.

Mismo examen que la escalera (`regional_dl.py`):
- los 5 pliegues de outputs/regional/folds.json;
- ~15 % de las claves de entrenamiento para la parada temprana;
- 255 a menos de 10 km de los sitios de validacion y de prueba final;
- parches muestreados como la U-Net, perdida BCE enmascarada con pesos;
- captura en el 10 % superior con `evaluar_ventanas`.

Uso:
    python scripts/regional_prithvi.py --device cuda
    python scripts/regional_prithvi.py --muestra 3 --device cpu

Salidas (con --muestra van a outputs/regional/muestra/):
    outputs/regional/folds_prithvi.csv     una fila por ventana y pliegue
    outputs/regional/curvas_prithvi.csv    perdida por epoca
    outputs/regional/prithvi_resumen.csv   captura junto a la escalera clasica
    outputs/regional/modelos/prithvi_foldK.pt

La prueba final no se carga.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

import mineralmap.regional.evaluacion as ev
from mineralmap.regional import dl, noche
from mineralmap.regional.features import NOMBRES

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regional_dl as R  # noqa: E402

OUT = "outputs/regional"
DIR_MOD = os.path.join(OUT, "modelos")
CFG = dict(
    modelo="prithvi_eo_v2_300_tl",
    parche=224,  # tamano de entrada del pre-entrenamiento (parches de 16 px)
    lote=8,
    epocas=30,
    paciencia=5,
    parches_por_epoca=1024,
    parches_fijos=128,
    lr_backbone=1e-5,
    lr_decoder=1e-4,
    congelar=12,  # bloques iniciales del ViT que no se ajustan
    minutos_por_fold=75,
)
MUESTRA = dict(epocas=1, parches_por_epoca=8, parches_fijos=4, lote=2)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------ modelo
def construir_modelo(nombre: str, pretrained: bool = True, congelar: int = 0):
    import torch
    import torch.nn as nn
    from terratorch.registry import BACKBONE_REGISTRY

    backbone = BACKBONE_REGISTRY.build(
        nombre, pretrained=pretrained, bands=noche.HLS_NOMBRES
    )
    prof = len(backbone.blocks)
    indices = [prof // 4 - 1, prof // 2 - 1, 3 * prof // 4 - 1, prof - 1]
    dim = backbone.embed_dim
    for p in backbone.patch_embed.parameters():
        p.requires_grad = congelar <= 0
    for b in backbone.blocks[: max(0, congelar)]:
        for p in b.parameters():
            p.requires_grad = False

    class PrithviSeg(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.proy = nn.Sequential(
                nn.Conv2d(dim * len(indices), 256, 1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )
            capas, ch = [], 256
            for c in (128, 64, 32, 16):  # 1/16 -> 1/1
                capas += [
                    nn.ConvTranspose2d(ch, c, 2, stride=2),
                    nn.Conv2d(c, c, 3, padding=1),
                    nn.BatchNorm2d(c),
                    nn.ReLU(inplace=True),
                ]
                ch = c
            self.subida = nn.Sequential(*capas)
            self.salida = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            B, _, H, W = x.shape
            h, w = H // 16, W // 16
            feats = self.backbone.forward_features(x)
            mapas = [
                feats[i][:, -h * w :, :].transpose(1, 2).reshape(B, -1, h, w)
                for i in indices
            ]
            y = self.subida(self.proy(torch.cat(mapas, 1)))
            return self.salida(y)[:, 0]

    return PrithviSeg()


def optimizador(m):
    import torch

    bb = [p for p in m.backbone.parameters() if p.requires_grad]
    resto = [p for n, p in m.named_parameters() if not n.startswith("backbone.")]
    return torch.optim.AdamW(
        [
            dict(params=bb, lr=CFG["lr_backbone"]),
            dict(params=resto, lr=CFG["lr_decoder"]),
        ],
        weight_decay=0.05,
    )


# ------------------------------------------------------------------ pliegue
def correr_fold(k, infos, clave, folds, sitios, sp, cubos, labs_base, device, a):
    import torch

    t0 = time.time()
    tam, lote = CFG["parche"], CFG["lote"]
    claves_tr = sorted({clave[i.id] for i in infos if folds[clave[i.id]] != k})
    parada = set() if a.muestra else R.claves_parada(claves_tr, 100 + k)
    tr = [i for i in infos if folds[clave[i.id]] != k and clave[i.id] not in parada]
    es = [i for i in infos if clave[i.id] in parada] or tr
    va = [i for i in infos if folds[clave[i.id]] == k]
    s_va = sitios[sitios["grupo"].isin({i.grupo for i in va if i.tipo == "grupo"})]
    cub_tr = [cubos[i.id] for i in tr]
    lab_tr = [R.etiqueta_fold(i, labs_base[i.id], s_va) for i in tr]
    cub_es = [cubos[i.id] for i in es]
    lab_es = [R.etiqueta_fold(i, labs_base[i.id], s_va) for i in es]
    media, desv = noche.normalizacion_prithvi()
    rng = np.random.default_rng(42 + k)
    nf = CFG["parches_fijos"]
    fijos_es = dl.muestrear_parches(cub_es, lab_es, nf, tam, np.random.default_rng(7))
    fijos_tr = dl.muestrear_parches(cub_tr, lab_tr, nf, tam, np.random.default_rng(8))
    muestra_pesos = dl.muestrear_parches(
        cub_tr, lab_tr, 2048, tam, np.random.default_rng(9)
    )
    pn, pp = dl.pesos_clase_parches(lab_tr, muestra_pesos, tam)
    log(
        f"fold {k}: {len(tr)} entrenamiento, {len(es)} parada, {len(va)} validacion; "
        f"pesos neg {pn:.3f} pos {pp:.3f}"
    )
    torch.manual_seed(42 + k)
    m = construir_modelo(CFG["modelo"], not a.sin_pesos, CFG["congelar"]).to(device)
    opt = optimizador(m)
    cuda = device.startswith("cuda")
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=cuda)
    stop = dl.ParadaTemprana(CFG["paciencia"])
    mejor = None
    curvas = []

    def perdida_fija(cubs, labs, coords):
        m.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in range(0, len(coords), lote):
                x, y = dl.armar_lote(
                    cubs, labs, coords[b : b + lote], tam, media, desv, False, rng
                )
                with torch.autocast(**amp):
                    lo = m(torch.from_numpy(x).to(device))
                yt = torch.from_numpy(y).to(device)
                tot += float(dl.perdida_enmascarada(lo.float(), yt, pn, pp)) * len(x)
                n += len(x)
        return tot / max(n, 1)

    for ep in range(CFG["epocas"]):
        m.train()
        coords = dl.muestrear_parches(
            cub_tr, lab_tr, CFG["parches_por_epoca"], tam, rng
        )
        for b in range(0, len(coords), lote):
            x, y = dl.armar_lote(
                cub_tr, lab_tr, coords[b : b + lote], tam, media, desv, True, rng
            )
            if len(x) < 2:  # BatchNorm necesita al menos 2
                continue
            xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            with torch.autocast(**amp):
                lo = m(xt)
            loss = dl.perdida_enmascarada(lo.float(), yt, pn, pp)
            opt.zero_grad()
            loss.backward()
            opt.step()
        l_tr = perdida_fija(cub_tr, lab_tr, fijos_tr)
        l_es = perdida_fija(cub_es, lab_es, fijos_es)
        curvas.append(
            dict(
                modelo="prithvi",
                fold=k,
                epoca=ep,
                perdida_entrenamiento=l_tr,
                perdida_validacion=l_es,
            )
        )
        mejoro, parar = stop.paso(l_es, ep)
        if mejoro:
            mejor = {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}
        log(
            f"fold {k} ep {ep}: tr {l_tr:.4f} es {l_es:.4f}{' *' if mejoro else ''} "
            f"({(time.time() - t0) / 60:.0f} min)"
        )
        if parar or (time.time() - t0) / 60 > CFG["minutos_por_fold"]:
            break
    if mejor is not None:
        m.load_state_dict(mejor)
    m.eval()
    if not a.muestra:
        torch.save(mejor, os.path.join(DIR_MOD, f"prithvi_fold{k}.pt"))
    idx = noche.indices_hls(NOMBRES)

    def punt(c, info):
        return dl.predecir_ventana_unet(m, c[idx], media, desv, tam, device)

    filas = R.evaluar_ventanas("prithvi", k, punt, va, sitios, "validacion")
    tr_g = [i for i in tr if i.tipo == "grupo"][:6]
    filas += R.evaluar_ventanas("prithvi", k, punt, tr_g, sitios, "entrenamiento")
    log(f"fold {k}: mejor epoca {stop.epoca_mejor}, {time.time() - t0:.0f}s")
    return filas, curvas


# ----------------------------------------------------------------- resumen
def resumir(ruta_filas, dir_out):
    df = pd.read_csv(ruta_filas)
    val = df[df["parte"] == "validacion"]
    partes = [ev.resumir(val).assign(fuente_cifras=os.path.basename(ruta_filas))]
    ref = os.path.join(OUT, "folds_clasicos.csv")
    if os.path.exists(ref):
        c = pd.read_csv(ref)
        c = c[(c["parte"] == "validacion") & c["ventana"].isin(set(val["ventana"]))]
        if len(c):
            partes.append(ev.resumir(c).assign(fuente_cifras="folds_clasicos.csv"))
    res = pd.concat(partes, ignore_index=True)[
        [
            "modelo",
            "n_capturados",
            "n_evaluados",
            "captura",
            "lift",
            "auc_medio",
            "n_grupos",
            "fuente_cifras",
        ]
    ]
    res.to_csv(os.path.join(dir_out, "prithvi_resumen.csv"), index=False)
    print(res.to_string(index=False))


# -------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--device", default=None, help="cuda, cuda:0 o cpu")
    ap.add_argument(
        "--muestra", type=int, default=0, help="N ventanas, 1 pliegue y 1 epoca"
    )
    ap.add_argument("--modelo", default=CFG["modelo"], help="backbone de terratorch")
    ap.add_argument("--lote", type=int, default=None)
    ap.add_argument("--congelar", type=int, default=None)
    ap.add_argument(
        "--sin-pesos", action="store_true", help="sin pesos pre-entrenados (pruebas)"
    )
    a = ap.parse_args(argv)

    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    CFG["modelo"] = a.modelo
    if a.muestra:
        CFG.update(MUESTRA)
    if a.lote:
        CFG["lote"] = a.lote
    if a.congelar is not None:
        CFG["congelar"] = a.congelar
    dir_out = os.path.join(OUT, "muestra") if a.muestra else OUT
    os.makedirs(dir_out, exist_ok=True)
    os.makedirs(DIR_MOD, exist_ok=True)
    ruta_filas = os.path.join(dir_out, "folds_prithvi.csv")
    ruta_curvas = os.path.join(dir_out, "curvas_prithvi.csv")

    sitios, sp, infos, clave, folds_calc = R.preparar()
    assert not any(i.prueba_final for i in infos)
    folds = noche.cargar_folds(os.path.join(OUT, "folds.json"))
    falta = noche.verificar_folds(folds, clave.values())
    if falta:
        raise SystemExit(f"claves sin pliegue en folds.json: {falta[:10]}")
    distintos = sum(folds[c] != folds_calc[c] for c in folds_calc)
    log(f"folds.json: {len(folds)} claves; {distintos} distintas a las recalculadas")
    folds_a_correr = list(range(5))
    if a.muestra:
        infos = noche.elegir_muestra(infos, clave, folds, a.muestra, fold=0)
        folds_a_correr = [0]
        log(f"muestra: {[i.id for i in infos]}")
    log(f"{len(infos)} ventanas, device {device}, config {CFG}")

    # 6 bandas HLS en RAM (~5 MB por ventana) y etiquetas sin la prueba final
    idx = noche.indices_hls(NOMBRES)
    cubos, labs_base = {}, {}
    for i in infos:
        d = ev.cargar(i.ruta)
        cubos[i.id] = np.ascontiguousarray(d["cubo"][idx], np.float32)
        labs_base[i.id] = R.etiqueta_fold(i, d["etiqueta"], sp)

    filas, curvas = [], []
    for k in folds_a_correr:
        for intento in range(2):
            sin_memoria = False
            try:
                f, c = correr_fold(
                    k, infos, clave, folds, sitios, sp, cubos, labs_base, device, a
                )
                filas += f
                curvas += c
                break
            except torch.cuda.OutOfMemoryError:
                sin_memoria = True
            except Exception:  # noqa: BLE001
                log(f"fold {k} FALLO\n{traceback.format_exc()}")
                break
            if sin_memoria:  # fuera del except: asi se libera la memoria del pliegue
                gc.collect()
                torch.cuda.empty_cache()
                if intento == 1:
                    log(f"fold {k}: sin memoria otra vez, se salta")
                    break
                CFG["lote"] = max(2, CFG["lote"] // 2)
                log(
                    f"fold {k}: sin memoria en la GPU, reintento con lote {CFG['lote']}"
                )
                break
        # se escribe despues de cada pliegue: un corte no borra lo hecho
        if filas:
            pd.DataFrame(filas).to_csv(ruta_filas, index=False)
        if curvas:
            pd.DataFrame(curvas).to_csv(ruta_curvas, index=False)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if not filas:
        raise SystemExit("ningun pliegue termino")
    resumir(ruta_filas, dir_out)
    log(f"listo: {ruta_filas}")


if __name__ == "__main__":
    main()
