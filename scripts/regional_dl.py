"""Escalera completa con 5 folds por grupo: azar, b11_b12, logistica, XGBoost,
CNN 1D espectral y SmallUNet.

Uso:
    python scripts/regional_dl.py --modelos clasicos
    python scripts/regional_dl.py --modelos cnn1d
    python scripts/regional_dl.py --modelos unet
    python scripts/regional_dl.py --resumir

Reglas:
- 5 folds por grupo (las ventanas de fondo tambien se reparten en los folds).
- Dentro del entrenamiento de cada fold se separa ~15 % de las claves para la
  parada temprana: la validacion del fold no elige la epoca.
- Normalizacion con estadisticas de las ventanas de entrenamiento del fold.
- Los pixeles a menos de 10 km de sitios de validacion o de prueba final pasan
  a 255 en las ventanas de entrenamiento.
- La prueba final no se carga.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import yaml

from mineralmap.algorithms.supervised import LogisticDetector, XGBoostDetector
from mineralmap.regional import dl
from mineralmap.regional import evaluacion as ev
from mineralmap.regional.etiquetas import distancia_minima
from mineralmap.regional.features import NOMBRES
from mineralmap.regional.grupos import cargar_prueba_final

OUT = "outputs/regional"
DIR_MOD = os.path.join(OUT, "modelos")
CACHE = "data/regional/cache_dl"
RADIO = 10_000.0
K = 5
FOLDS = list(range(5))  # --rapido lo reduce a [0]
EPOCAS_MAX = None  # --rapido lo fija en 2
LIMITE_MIN = 90.0  # corte duro por entrenamiento


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------- preparacion
def preparar():
    sitios = pd.read_csv(os.path.join(OUT, "sitios.csv"))
    pf = cargar_prueba_final()
    infos = [
        i for i in ev.listar_ventanas() if not i.prueba_final and i.grupo not in pf
    ]
    # clave de fold: el grupo; cada ventana de fondo es su propia clave
    clave = {}
    for j, i in enumerate(infos):
        clave[i.id] = i.grupo if i.tipo == "grupo" else 10_000 + j
    folds = dl.folds_por_grupo(sorted(set(clave.values())), K, 42)
    sp = sitios[sitios["prueba_final"]]
    return sitios, sp, infos, clave, folds


def claves_parada(claves_tr, seed):
    """~15 % de las claves de entrenamiento (al menos 2 grupos) para parar."""
    rng = np.random.default_rng(seed)
    grupos = [c for c in claves_tr if c < 10_000]
    fondos = [c for c in claves_tr if c >= 10_000]
    ng = max(2, round(0.15 * len(grupos)))
    nf = max(1, round(0.15 * len(fondos)))
    return set(
        rng.choice(grupos, ng, replace=False).tolist()
        + rng.choice(fondos, nf, replace=False).tolist()
    )


def etiqueta_fold(info, lab, sitios_ocultos):
    """Copia de la etiqueta con 255 a menos de RADIO de los sitios ocultos."""
    if len(sitios_ocultos) == 0:
        return lab
    d = distancia_minima(info.ventana, sitios_ocultos["x"], sitios_ocultos["y"])
    out = np.array(lab, copy=True)
    out[d <= RADIO] = 255
    return out


PROPIOS = None
ULTIMO = None  # ultimo puntuador entrenado (lo usa la prueba final)


def evaluar_ventanas(nombre, fold, puntuador, infos_eval, sitios, parte):
    """Captura de los sitios propios de cada ventana de grupo."""
    global PROPIOS
    if PROPIOS is None:
        PROPIOS = ev.sitios_propios()
    filas = []
    for info in infos_eval:
        if info.tipo != "grupo":
            continue
        d = ev.cargar(info.ruta)
        sg = sitios[sitios["sitio_id"].isin(PROPIOS[info.id])]
        score = puntuador(d["cubo"], info)
        r = ev.evaluar_mapa(score, d, info.ventana, sg["x"], sg["y"])
        r.update(
            modelo=nombre, fold=fold, grupo=info.grupo, ventana=info.id, parte=parte
        )
        filas.append(r)
    return filas


# ----------------------------------------------------------- tablas pixel
def tabla_global(infos, sp):
    rng = np.random.default_rng(42)
    t = pd.concat(
        [x for x in (ev.muestrear_ventana(i, rng) for i in infos) if x is not None],
        ignore_index=True,
    )
    return t[ev.lejos_de(t["x"], t["yy"], sp["x"], sp["y"], RADIO)]


def tabla_fold(t, infos_tr, sitios_va):
    ids = {i.id for i in infos_tr}
    t = t[t["ventana"].isin(ids)]
    return t[ev.lejos_de(t["x"], t["yy"], sitios_va["x"], sitios_va["y"], RADIO)]


# --------------------------------------------------------------- clasicos
def correr_clasicos(sitios, sp, infos, clave, folds):
    t = tabla_global(infos, sp)
    cols = [c for c in t.columns if c.startswith("f")]
    i_b = NOMBRES.index("B11_B12")
    filas = []
    for k in FOLDS:
        tr = [i for i in infos if folds[clave[i.id]] != k]
        va = [i for i in infos if folds[clave[i.id]] == k]
        s_va = sitios[sitios["grupo"].isin({i.grupo for i in va if i.tipo == "grupo"})]
        tt = ev.submuestrear(tabla_fold(t, tr, s_va), 10, np.random.default_rng(k))
        X, y = tt[cols].to_numpy(np.float64), tt["y"].to_numpy(int)
        mods = {
            "logistica": LogisticDetector().fit_table(X, y),
            "xgboost": XGBoostDetector(max_depth=4).fit_table(X, y),
        }
        punt = {
            "azar": lambda c, info: ev.puntuar(
                "azar", c, np.random.default_rng(hash(info.id) % 2**32)
            ),
            "b11_b12": lambda c, info: ev.puntuar(i_b, c),
            "logistica": lambda c, info: ev.puntuar(mods["logistica"], c),
            "xgboost": lambda c, info: ev.puntuar(mods["xgboost"], c),
        }
        tr_g = [i for i in tr if i.tipo == "grupo"][:6]  # muestra en-muestra
        for nombre, p in punt.items():
            filas += evaluar_ventanas(nombre, k, p, va, sitios, "validacion")
            if nombre in ("logistica", "xgboost"):
                filas += evaluar_ventanas(nombre, k, p, tr_g, sitios, "entrenamiento")
        log(f"clasicos fold {k}: {len(y)} pixeles de entrenamiento")
    return filas


# ------------------------------------------------------------------ CNN 1D
def correr_cnn1d(sitios, sp, infos, clave, folds, device):
    import torch

    t = tabla_global(infos, sp)
    cols = [c for c in t.columns if c.startswith("f")]
    filas, curvas = [], []
    for k in FOLDS:
        t0 = time.time()
        claves_tr = sorted({clave[i.id] for i in infos if folds[clave[i.id]] != k})
        parada = claves_parada(claves_tr, 100 + k)
        tr = [i for i in infos if folds[clave[i.id]] != k and clave[i.id] not in parada]
        es = [i for i in infos if clave[i.id] in parada]
        va = [i for i in infos if folds[clave[i.id]] == k]
        s_va = sitios[sitios["grupo"].isin({i.grupo for i in va if i.tipo == "grupo"})]
        tt = ev.submuestrear(tabla_fold(t, tr, s_va), 10, np.random.default_rng(k))
        te = ev.submuestrear(tabla_fold(t, es, s_va), 10, np.random.default_rng(50 + k))
        Xtr = tt[cols].to_numpy(np.float32)
        media, desv = Xtr.mean(0), Xtr.std(0)
        desv[desv < 1e-6] = 1
        norm = lambda X: np.nan_to_num((X - media) / desv).astype(
            np.float32
        )  # noqa: E731
        Xtr, ytr = torch.from_numpy(norm(Xtr)), torch.from_numpy(
            tt["y"].to_numpy(np.int64)
        )
        Xes = torch.from_numpy(norm(te[cols].to_numpy(np.float32))).to(device)
        yes = torch.from_numpy(te["y"].to_numpy(np.int64)).to(device)
        pn, pp = dl.pesos_clase([tt["y"].to_numpy()])
        torch.manual_seed(42 + k)
        m = dl.construir_cnn1d(10, len(cols) - 10).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        stop = dl.ParadaTemprana(6)
        ruta = os.path.join(DIR_MOD, f"cnn1d_fold{k}.pt")
        for ep in range(EPOCAS_MAX or 40):
            m.train()
            perm = torch.randperm(len(ytr))
            tot = 0.0
            for b in range(0, len(perm), 4096):
                idx = perm[b : b + 4096]
                xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
                loss = dl.perdida_enmascarada(m(xb), yb, pn, pp)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(idx)
            m.eval()
            with torch.no_grad():
                l_es = float(dl.perdida_enmascarada(m(Xes), yes, pn, pp))
            curvas.append(
                dict(
                    modelo="cnn1d",
                    fold=k,
                    epoca=ep,
                    perdida_entrenamiento=tot / len(ytr),
                    perdida_validacion=l_es,
                )
            )
            mejoro, parar = stop.paso(l_es, ep)
            if mejoro:
                torch.save(m.state_dict(), ruta)
            if parar or (time.time() - t0) / 60 > LIMITE_MIN:
                break
        m.load_state_dict(torch.load(ruta))
        m.eval()

        def punt(c, info, m=m):
            n, h, w = c.shape
            X = norm(c.reshape(n, -1).T.astype(np.float32))
            ok = np.all(np.isfinite(c.reshape(n, -1).T), axis=1)
            out = np.full(h * w, np.nan)
            with torch.no_grad():
                for b in range(0, len(X), 65536):
                    out[b : b + 65536] = (
                        torch.sigmoid(m(torch.from_numpy(X[b : b + 65536]).to(device)))
                        .cpu()
                        .numpy()
                    )
            out[~ok] = np.nan
            return out.reshape(h, w)

        global ULTIMO
        ULTIMO = punt
        filas += evaluar_ventanas("cnn1d", k, punt, va, sitios, "validacion")
        filas += evaluar_ventanas(
            "cnn1d",
            k,
            punt,
            [i for i in tr if i.tipo == "grupo"][:6],
            sitios,
            "entrenamiento",
        )
        log(f"cnn1d fold {k}: mejor epoca {stop.epoca_mejor}, {time.time() - t0:.0f}s")
    return filas, curvas


# -------------------------------------------------------------------- UNet
def correr_unet(sitios, sp, infos, clave, folds, device, cfg):
    import torch

    rutas = {i.id: dl.cache_float16(i.ruta, CACHE) for i in infos}
    tam, lote, niveles, base = cfg["parche"], cfg["lote"], cfg["niveles"], cfg["base"]
    filas, curvas = [], []
    # etiqueta con prueba final oculta (se aplica a todas las ventanas)
    lab_base = {}
    for i in infos:
        _, l = dl.abrir(*rutas[i.id])
        lab_base[i.id] = etiqueta_fold(i, l, sp)
    for k in FOLDS:
        t0 = time.time()
        claves_tr = sorted({clave[i.id] for i in infos if folds[clave[i.id]] != k})
        parada = claves_parada(claves_tr, 100 + k)
        tr = [i for i in infos if folds[clave[i.id]] != k and clave[i.id] not in parada]
        es = [i for i in infos if clave[i.id] in parada]
        va = [i for i in infos if folds[clave[i.id]] == k]
        s_va = sitios[sitios["grupo"].isin({i.grupo for i in va if i.tipo == "grupo"})]
        cub_tr = [dl.abrir(*rutas[i.id])[0] for i in tr]
        lab_tr = [etiqueta_fold(i, lab_base[i.id], s_va) for i in tr]
        cub_es = [dl.abrir(*rutas[i.id])[0] for i in es]
        lab_es = [etiqueta_fold(i, lab_base[i.id], s_va) for i in es]
        media, desv = dl.estadisticas(cub_tr, lab_tr)
        rng = np.random.default_rng(42 + k)
        fijos_es = dl.muestrear_parches(
            cub_es, lab_es, 256, tam, np.random.default_rng(7)
        )
        fijos_tr = dl.muestrear_parches(
            cub_tr, lab_tr, 256, tam, np.random.default_rng(8)
        )
        # pesos con la distribucion de los parches muestreados (v2): con la de las
        # ventanas completas (v1) los positivos quedaban compensados dos veces
        muestra_pesos = dl.muestrear_parches(
            cub_tr, lab_tr, 2048, tam, np.random.default_rng(9)
        )
        pn, pp = dl.pesos_clase_parches(lab_tr, muestra_pesos, tam)
        log(f"unet fold {k}: pesos neg {pn:.3f} pos {pp:.3f}")
        torch.manual_seed(42 + k)
        m = dl.construir_unet(len(NOMBRES), base, niveles).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        stop = dl.ParadaTemprana(cfg["paciencia"])
        ruta = os.path.join(DIR_MOD, f"unet_fold{k}.pt")

        def perdida_fija(cubs, labs, coords):
            m.eval()
            tot, n = 0.0, 0
            with torch.no_grad():
                for b in range(0, len(coords), lote):
                    x, y = dl.armar_lote(
                        cubs, labs, coords[b : b + lote], tam, media, desv, False, rng
                    )
                    with torch.autocast(device, enabled=device == "cuda"):
                        lo = m(torch.from_numpy(x).to(device))
                    tot += float(
                        dl.perdida_enmascarada(
                            lo.float(), torch.from_numpy(y).to(device), pn, pp
                        )
                    ) * len(x)
                    n += len(x)
            return tot / max(n, 1)

        for ep in range(EPOCAS_MAX or cfg["epocas"]):
            m.train()
            coords = dl.muestrear_parches(
                cub_tr, lab_tr, cfg["parches_por_epoca"], tam, rng
            )
            for b in range(0, len(coords), lote):
                x, y = dl.armar_lote(
                    cub_tr, lab_tr, coords[b : b + lote], tam, media, desv, True, rng
                )
                xt, yt = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
                with torch.autocast(device, enabled=device == "cuda"):
                    lo = m(xt)
                loss = dl.perdida_enmascarada(lo.float(), yt, pn, pp)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            l_tr = perdida_fija(cub_tr, lab_tr, fijos_tr)
            l_es = perdida_fija(cub_es, lab_es, fijos_es)
            curvas.append(
                dict(
                    modelo="unet",
                    fold=k,
                    epoca=ep,
                    perdida_entrenamiento=l_tr,
                    perdida_validacion=l_es,
                )
            )
            mejoro, parar = stop.paso(l_es, ep)
            if mejoro:
                torch.save(m.state_dict(), ruta)
            log(
                f"unet fold {k} ep {ep}: tr {l_tr:.4f} es {l_es:.4f} {'*' if mejoro else ''}"
            )
            if parar or (time.time() - t0) / 60 > min(
                LIMITE_MIN, cfg["minutos_por_fold"]
            ):
                break
        m.load_state_dict(torch.load(ruta))
        punt = lambda c, info: dl.predecir_ventana_unet(
            m, c, media, desv, tam, device
        )  # noqa: E731
        global ULTIMO
        ULTIMO = punt
        filas += evaluar_ventanas("unet", k, punt, va, sitios, "validacion")
        filas += evaluar_ventanas(
            "unet",
            k,
            punt,
            [i for i in tr if i.tipo == "grupo"][:6],
            sitios,
            "entrenamiento",
        )
        np.savez(
            os.path.join(DIR_MOD, f"unet_fold{k}_norm.npz"), media=media, desv=desv
        )
        log(f"unet fold {k}: mejor epoca {stop.epoca_mejor}, {time.time() - t0:.0f}s")
        if device == "cuda":
            torch.cuda.empty_cache()
    return filas, curvas


# ---------------------------------------------------------------- resumen
def resumir():
    archivos = [
        f
        for f in ("folds_clasicos.csv", "folds_cnn1d.csv", "folds_unet.csv")
        if os.path.exists(os.path.join(OUT, f))
    ]
    df = pd.concat([pd.read_csv(os.path.join(OUT, f)) for f in archivos])
    val = df[df["parte"] == "validacion"]
    res = ev.resumir(val.assign(grupo=val["grupo"]))
    ent = ev.resumir(df[df["parte"] == "entrenamiento"])[
        ["modelo", "n_capturados", "n_evaluados", "captura"]
    ]
    ent = ent.rename(
        columns={
            "n_capturados": "cap_entren",
            "n_evaluados": "eval_entren",
            "captura": "captura_entrenamiento",
        }
    )
    res = res.merge(ent, on="modelo", how="left")
    res["brecha"] = res["captura_entrenamiento"] - res["captura"]
    res["sobreajuste"] = res["brecha"] > 0.30
    # captura por fold (media y rango)
    pf = val.groupby(["modelo", "fold"]).agg(
        c=("n_capturados", "sum"), e=("n_evaluados", "sum")
    )
    pf["cap"] = pf["c"] / pf["e"].replace(0, np.nan)
    rango = pf.groupby("modelo")["cap"].agg(
        captura_fold_min="min", captura_fold_max="max"
    )
    res = res.merge(rango.reset_index(), on="modelo", how="left")
    # sobreajuste por curvas (solo redes): en cuantos folds la perdida de parada
    # temprana termina 30 % o mas sobre su minimo mientras la de entrenamiento baja
    filas_c = []
    for f in ("curvas_cnn1d.csv", "curvas_unet.csv"):
        ruta = os.path.join(OUT, f)
        if not os.path.exists(ruta):
            continue
        c = pd.read_csv(ruta)
        for (m, k), sub in c.groupby(["modelo", "fold"]):
            sub = sub.sort_values("epoca")
            alza = sub["perdida_validacion"].iloc[-1] / sub["perdida_validacion"].min()
            baja = sub["perdida_entrenamiento"].iloc[-1] < sub["perdida_entrenamiento"].iloc[0]
            filas_c.append(dict(modelo=m, fold=k, alza=alza, sobre=bool(alza >= 1.3 and baja)))
    if filas_c:
        fc = pd.DataFrame(filas_c).groupby("modelo").agg(
            folds_sobreajuste_curvas=("sobre", "sum"), alza_media_perdida=("alza", "mean")
        )
        res = res.merge(fc.reset_index(), on="modelo", how="left")
        res["sobreajuste"] = res["sobreajuste"] | (res["folds_sobreajuste_curvas"] >= 3)
    orden = ["azar", "b11_b12", "logistica", "xgboost", "cnn1d", "unet"]
    res["o"] = res["modelo"].map({m: i for i, m in enumerate(orden)})
    res = res.sort_values("o").drop(columns="o")
    res.to_csv(os.path.join(OUT, "escalera_completa.csv"), index=False)
    print(res.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", choices=["clasicos", "cnn1d", "unet"])
    ap.add_argument("--resumir", action="store_true")
    ap.add_argument("--config", default="configs/dl_unet.yaml")
    ap.add_argument(
        "--rapido", action="store_true", help="1 fold, 2 epocas, sin guardar CSV"
    )
    a = ap.parse_args()
    global FOLDS, EPOCAS_MAX, OUT
    if a.rapido:
        FOLDS, EPOCAS_MAX = [0], 2
    if a.resumir:
        resumir()
        return
    os.makedirs(DIR_MOD, exist_ok=True)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sitios, sp, infos, clave, folds = preparar()
    log(f"{len(infos)} ventanas, {len(set(clave.values()))} claves, device {device}")
    with open(os.path.join(OUT, "folds.json"), "w") as f:
        json.dump({str(c): k for c, k in folds.items()}, f)
    if a.rapido:
        OUT_CSV = os.path.join(CACHE, "rapido")
        os.makedirs(OUT_CSV, exist_ok=True)
    else:
        OUT_CSV = OUT
    if a.modelos == "clasicos":
        filas = correr_clasicos(sitios, sp, infos, clave, folds)
        pd.DataFrame(filas).to_csv(
            os.path.join(OUT_CSV, "folds_clasicos.csv"), index=False
        )
    elif a.modelos == "cnn1d":
        filas, curvas = correr_cnn1d(sitios, sp, infos, clave, folds, device)
        pd.DataFrame(filas).to_csv(
            os.path.join(OUT_CSV, "folds_cnn1d.csv"), index=False
        )
        pd.DataFrame(curvas).to_csv(
            os.path.join(OUT_CSV, "curvas_cnn1d.csv"), index=False
        )
    else:
        with open(a.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg = cfg["gpu"] if device == "cuda" else cfg["cpu"]
        log(f"config unet: {cfg}")
        filas, curvas = correr_unet(sitios, sp, infos, clave, folds, device, cfg)
        pd.DataFrame(filas).to_csv(os.path.join(OUT_CSV, "folds_unet.csv"), index=False)
        pd.DataFrame(curvas).to_csv(
            os.path.join(OUT_CSV, "curvas_unet.csv"), index=False
        )


if __name__ == "__main__":
    main()
