"""Autoencoder por pixel: el error de reconstruccion como mapa de anomalia 0 a 1.

Aprende el pixel "normal" sin usar las etiquetas como objetivo y puntua cada
pixel por cuanto le cuesta reconstruirlo. Mismo examen que la escalera: los 5
pliegues de outputs/regional/folds.json, captura en el 10 % superior con
`evaluar_mapa`, parada temprana con ~15 % de las claves de entrenamiento.

Fuentes:
- emit (por defecto): espectro completo EMIT L2A RFL (sin absorciones de agua),
  llevado a la grilla de cada ventana con la GLT y reproyeccion bilineal, como
  `regional_emit.py grilla`. Solo las ventanas con EMIT (<id>_emit.npz), y se
  evalua en la misma area que `regional_emit_comparar.py` (pixeles con las 17
  capas y las 11 de EMIT), para comparar con XGBoost en esas mismas ventanas.
- s2 (respaldo): las 17 capas Sentinel-2 + DEM de todas las ventanas.

Pixeles de entrenamiento: los de etiqueta 0 de las ventanas de entrenamiento
(lejos de todo sitio conocido), sin mina, nube ni dato faltante, y a mas de
10 km de los sitios de validacion y de prueba final. `--pixeles todos` suma los
de etiqueta 1. La etiqueta nunca es el objetivo del modelo.

Uso:
    python scripts/regional_autoencoder.py --fuente emit --device cuda
    python scripts/regional_autoencoder.py --fuente s2 --device cuda
    python scripts/regional_autoencoder.py --fuente s2 --muestra 3 --device cpu

Salidas (F = emit o s2; con --muestra van a outputs/regional/muestra/):
    outputs/regional/folds_ae_F.csv    una fila por ventana y pliegue
    outputs/regional/curvas_ae_F.csv   perdida por epoca
    outputs/regional/ae_F_resumen.csv  captura junto a XGBoost en las mismas ventanas

La prueba final no se carga.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regional_dl as R  # noqa: E402

from mineralmap.regional import evaluacion as ev  # noqa: E402
from mineralmap.regional import noche  # noqa: E402

OUT = "outputs/regional"
CACHE = "data/regional/cache_ae"
RADIO = R.RADIO
CFG = dict(
    pix_por_ventana=20_000,
    epocas=60,
    paciencia=6,
    lote=4096,
    lr=1e-3,
    minutos_por_fold=60,
    latente={"emit": 12, "s2": 4},
)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------- EMIT
def ruta_emit_npz(info) -> str:
    return info.ruta[:-4] + "_emit.npz"


def ruta_cache(info) -> str:
    return os.path.join(CACHE, f"{info.id}_rfl.npy")


def granulo_de(info) -> str:
    with np.load(ruta_emit_npz(info)) as z:
        return str(z["granulo"])


def descargar_faltantes(granulos):
    """Baja los RFL que pide <id>_emit.npz y no estan en disco (por si
    `regional_emit.py buscar` eligio otros granulos). Cuenta en ~/.netrc."""
    import regional_emit as RE

    from mineralmap.regional import emit as E

    falta = [g for g in sorted(set(granulos)) if RE.ruta_archivo(g, "RFL") is None]
    if not falta:
        return
    log(f"faltan {len(falta)} granulos RFL; se intentan bajar")
    try:
        import earthaccess

        earthaccess.login(strategy="netrc")
        sesion = earthaccess.get_requests_https_session()
    except Exception as e:  # noqa: BLE001
        log(f"sin acceso a Earthdata ({e}); se sigue con lo que hay")
        return
    for g in falta:
        try:
            res = earthaccess.search_data(
                short_name=E.COLECCION_RFL, granule_name=g + "*"
            )
            links = [
                u
                for r in res
                for u in r.data_links()
                if os.path.basename(u).startswith(g) and u.endswith(".nc")
            ]
            if not links:
                log(f"{g}: no aparece en Earthdata")
                continue
            destino = os.path.join(RE.DIR, "granulos", os.path.basename(links[0]))
            n = E.descargar_limitado(sesion, links[0], destino, max_mbps=6.0)
            log(f"{g}: {n / 1e6:.0f} MB")
        except Exception as e:  # noqa: BLE001
            log(f"{g}: fallo la descarga ({e})")


def reproyectar_cubo(arr, src_transform, src_crs, v) -> np.ndarray:
    """(bandas, h, w) en la grilla de la GLT -> (bandas, 672, 672) bilineal."""
    from rasterio.warp import Resampling, reproject

    from mineralmap.regional.grilla import CRS

    dst = np.full((arr.shape[0], v.tam, v.tam), np.nan, np.float32)
    reproject(
        source=np.ascontiguousarray(arr, np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        src_nodata=np.nan,
        dst_transform=v.transform,
        dst_crs=CRS,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
        num_threads=4,
    )
    return dst


def construir_cache_emit(infos) -> list:
    """Escribe <id>_rfl.npy (float16, bandas x 672 x 672) para cada ventana.
    Devuelve las ventanas que quedaron con cache."""
    import regional_emit as RE
    from rasterio.transform import Affine
    from rasterio.warp import transform_bounds

    from mineralmap.io.emit import GLT_NODATA, iter_reflectance, read_emit_l2a_meta
    from mineralmap.regional.grilla import CRS

    os.makedirs(CACHE, exist_ok=True)
    ruta_wl = os.path.join(CACHE, "emit_bandas.json")
    wl_ref = None
    if os.path.exists(ruta_wl):
        with open(ruta_wl, encoding="utf-8") as f:
            wl_ref = np.asarray(json.load(f)["nm"])
    pend = [i for i in infos if not os.path.exists(ruta_cache(i))]
    por_gr = {}
    for i in pend:
        por_gr.setdefault(granulo_de(i), []).append(i)
    if por_gr:
        descargar_faltantes(list(por_gr))
    for gr, lst in por_gr.items():
        p = RE.ruta_archivo(gr, "RFL")
        if p is None:
            log(f"{gr}: sin archivo RFL, se saltan {len(lst)} ventanas")
            continue
        t = time.time()
        try:
            meta = read_emit_l2a_meta(p)
            m = noche.bandas_sin_agua(meta.wavelengths)
            wl = meta.wavelengths[m]
            if wl_ref is None:
                wl_ref = wl
                with open(ruta_wl, "w", encoding="utf-8") as f:
                    json.dump({"nm": [float(x) for x in wl]}, f)
            if len(wl) != len(wl_ref) or np.max(np.abs(wl - wl_ref)) > 5:
                log(f"{gr}: bandas distintas al resto, se salta")
                continue
            sensor = np.empty((int(m.sum()),) + meta.shape[:2], np.float32)
            for r0, r1, c in iter_reflectance(p, m):
                sensor[:, r0:r1] = c
            for info in lst:
                v = info.ventana
                b = transform_bounds(CRS, meta.crs, *v.bounds, densify_pts=21)
                f0, f1, c0, c1 = noche.recorte_glt(meta.transform, meta.glt.shape, b)
                if f1 <= f0 or c1 <= c0:
                    log(f"{info.id}: el granulo no la cubre")
                    continue
                arr = noche.orto_recorte(
                    sensor, meta.glt[f0:f1, c0:c1], nodata=GLT_NODATA
                )
                tr = meta.transform * Affine.translation(c0, f0)
                cubo = reproyectar_cubo(arr, tr, meta.crs, v)
                tmp = ruta_cache(info)[:-4] + "_tmp.npy"
                np.save(tmp, cubo.astype(np.float16))
                os.replace(tmp, ruta_cache(info))
                log(
                    f"{info.id}: {cubo.shape[0]} bandas, "
                    f"{100 * np.isfinite(cubo[0]).mean():.0f} % con dato"
                )
            del sensor
        except Exception:  # noqa: BLE001
            log(f"{gr}: fallo al llevar a la grilla\n{traceback.format_exc()}")
        log(f"granulo {gr}: {time.time() - t:.0f}s")
    return [i for i in infos if os.path.exists(ruta_cache(i))]


# ---------------------------------------------------------------- fuentes
class Fuente:
    """Cubo de entrada del autoencoder y area de evaluacion por ventana."""

    def __init__(self, nombre: str):
        self.nombre = nombre

    def cubo(self, info) -> np.ndarray:
        if self.nombre == "s2":
            with np.load(info.ruta) as z:
                return z["cubo"]
        return np.load(ruta_cache(info), mmap_mode="r")

    @staticmethod
    def area_emit(info, d) -> np.ndarray:
        """Misma area que regional_emit_comparar: 17 capas y 11 EMIT finitas."""
        with np.load(ruta_emit_npz(info)) as z:
            con = np.all(np.isfinite(z["emit"]), axis=0)
        return con & np.all(np.isfinite(d["cubo"]), axis=0)


def tabla_pixeles(infos, fuente, sp, pixeles, n_max, rng):
    """Espectros de muestra por ventana (nunca 255) con sus coordenadas."""
    Xs, meta = [], []
    for info in infos:
        d = ev.cargar(info.ruta)
        lab = R.etiqueta_fold(info, d["etiqueta"], sp)  # oculta la prueba final
        ok = ev.valido_eval(d) & (lab == 0 if pixeles == "negativos" else lab != 255)
        if fuente.nombre == "emit":
            ok &= Fuente.area_emit(info, d)
        c = fuente.cubo(info)
        n = c.shape[0]
        idx = np.flatnonzero(ok.ravel())
        if len(idx) > n_max:
            idx = np.sort(rng.choice(idx, n_max, replace=False))
        X = np.asarray(c.reshape(n, -1)[:, idx], np.float32).T
        fin = np.all(np.isfinite(X), axis=1)
        idx, X = idx[fin], X[fin]
        px, py = info.ventana.coords_pixeles()
        Xs.append(X)
        meta.append(
            pd.DataFrame(dict(x=px.ravel()[idx], yy=py.ravel()[idx], ventana=info.id))
        )
    return np.concatenate(Xs), pd.concat(meta, ignore_index=True)


# ---------------------------------------------------------------- examen
def evaluar(nombre, k, puntuador, infos_eval, sitios, parte, area=None):
    """Como R.evaluar_ventanas, con `area` opcional que recorta lo evaluado."""
    if area is None:
        return R.evaluar_ventanas(nombre, k, puntuador, infos_eval, sitios, parte)
    propios = ev.sitios_propios()
    filas = []
    for info in infos_eval:
        if info.tipo != "grupo":
            continue
        d = ev.cargar(info.ruta)
        a = area(info, d)
        d_eval = dict(d)
        d_eval["sin_dato"] = d["sin_dato"] | ~a
        sg = sitios[sitios["sitio_id"].isin(propios[info.id])]
        r = ev.evaluar_mapa(
            puntuador(d["cubo"], info), d_eval, info.ventana, sg["x"], sg["y"]
        )
        r.update(
            modelo=nombre,
            fold=k,
            grupo=info.grupo,
            ventana=info.id,
            parte=parte,
            frac_area=float(a.mean()),
        )
        filas.append(r)
    return filas


def entrenar_fold(Xtr, Xes, n_in, latente, device, k, curvas, epocas):
    import torch

    media, desv = Xtr.mean(0), Xtr.std(0)
    desv[desv < 1e-6] = 1.0
    norm = lambda X: np.nan_to_num((X - media) / desv).astype(np.float32)  # noqa: E731
    Xt = torch.from_numpy(norm(Xtr))
    Xe = torch.from_numpy(norm(Xes)).to(device)
    torch.manual_seed(42 + k)
    m = noche.construir_autoencoder(n_in, latente).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=CFG["lr"])
    stop = R.dl.ParadaTemprana(CFG["paciencia"])
    mejor = copy.deepcopy(m.state_dict())
    t0 = time.time()
    for ep in range(epocas):
        m.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for b in range(0, len(perm), CFG["lote"]):
            xb = Xt[perm[b : b + CFG["lote"]]].to(device)
            loss = ((m(xb) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        m.eval()
        with torch.no_grad():
            l_es = float(
                np.mean(noche.errores_reconstruccion(m, Xe.cpu().numpy(), device))
            )
        curvas.append(
            dict(
                modelo="ae",
                fold=k,
                epoca=ep,
                perdida_entrenamiento=tot / len(Xt),
                perdida_validacion=l_es,
            )
        )
        mejoro, parar = stop.paso(l_es, ep)
        if mejoro:
            mejor = copy.deepcopy(m.state_dict())
        log(
            f"fold {k} ep {ep}: tr {tot / len(Xt):.4f} es {l_es:.4f}"
            f"{' *' if mejoro else ''}"
        )
        if parar or (time.time() - t0) / 60 > CFG["minutos_por_fold"]:
            break
    m.load_state_dict(mejor)
    m.eval()
    sub = norm(Xtr[:: max(1, len(Xtr) // 200_000)])
    ref = float(np.median(noche.errores_reconstruccion(m, sub, device)))
    return m, norm, ref, stop.epoca_mejor


def puntuador_ae(m, norm, ref, fuente, device):
    def punt(_cubo_s2, info):
        c = fuente.cubo(info)
        n, h, w = c.shape
        X = np.asarray(c.reshape(n, -1), np.float32).T
        ok = np.all(np.isfinite(X), axis=1)
        err = np.full(h * w, np.nan)
        err[ok] = noche.errores_reconstruccion(m, norm(X[ok]), device)
        return noche.error_a_puntaje(err, ref).reshape(h, w)

    return punt


# --------------------------------------------------------------- resumen
def resumir(filas_csv, fuente, dir_out):
    df = pd.read_csv(filas_csv)
    val = df[df["parte"].str.startswith("validacion")]
    partes = []
    for parte, sub in val.groupby("parte"):
        r = ev.resumir(sub)
        r["parte"] = parte
        r["fuente_cifras"] = os.path.basename(filas_csv)
        partes.append(r)
        ventanas = set(sub["ventana"])
        if parte == "validacion_area_emit" or fuente == "emit":
            ref = os.path.join(OUT, "emit_comparacion_por_ventana.csv")
            if os.path.exists(ref):
                c = pd.read_csv(ref)
                c = c[c["ventana"].isin(ventanas)]
                if len(c):
                    r2 = ev.resumir(c)
                    r2["parte"] = parte
                    r2["fuente_cifras"] = "emit_comparacion_por_ventana.csv"
                    partes.append(r2)
        else:
            ref = os.path.join(OUT, "folds_clasicos.csv")
            if os.path.exists(ref):
                c = pd.read_csv(ref)
                c = c[(c["parte"] == "validacion") & c["ventana"].isin(ventanas)]
                if len(c):
                    r2 = ev.resumir(c)
                    r2["parte"] = parte
                    r2["fuente_cifras"] = "folds_clasicos.csv"
                    partes.append(r2)
    res = pd.concat(partes, ignore_index=True)
    cols = [
        "parte",
        "modelo",
        "n_capturados",
        "n_evaluados",
        "captura",
        "lift",
        "auc_medio",
        "n_grupos",
        "fuente_cifras",
    ]
    res = res[cols]
    ruta = os.path.join(dir_out, f"ae_{fuente}_resumen.csv")
    res.to_csv(ruta, index=False)
    print(res.to_string(index=False))
    return res


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fuente", choices=["emit", "s2"], default="emit")
    ap.add_argument("--device", default=None, help="cuda, cuda:0 o cpu")
    ap.add_argument(
        "--muestra",
        type=int,
        default=0,
        help="N ventanas, 1 pliegue y 1 epoca (prueba rapida)",
    )
    ap.add_argument("--pixeles", choices=["negativos", "todos"], default="negativos")
    a = ap.parse_args(argv)

    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dir_out = os.path.join(OUT, "muestra") if a.muestra else OUT
    os.makedirs(dir_out, exist_ok=True)
    nombre = f"ae_{a.fuente}"
    ruta_filas = os.path.join(dir_out, f"folds_{nombre}.csv")
    ruta_curvas = os.path.join(dir_out, f"curvas_{nombre}.csv")

    sitios, sp, infos, clave, folds_calc = R.preparar()
    assert not any(i.prueba_final for i in infos)
    folds = noche.cargar_folds(os.path.join(OUT, "folds.json"))
    falta = noche.verificar_folds(folds, clave.values())
    if falta:
        raise SystemExit(f"claves sin pliegue en folds.json: {falta[:10]}")
    distintos = sum(folds[c] != folds_calc[c] for c in folds_calc)
    log(f"folds.json: {len(folds)} claves; {distintos} distintas a las recalculadas")

    fuente = Fuente(a.fuente)
    if a.fuente == "emit":
        infos = [i for i in infos if os.path.exists(ruta_emit_npz(i))]
        log(f"ventanas con EMIT: {len(infos)}")
    folds_a_correr = list(range(5))
    epocas, n_pix = CFG["epocas"], CFG["pix_por_ventana"]
    if a.muestra:
        infos = noche.elegir_muestra(infos, clave, folds, a.muestra, fold=0)
        folds_a_correr, epocas, n_pix = [0], 1, 3000
        log(f"muestra: {[i.id for i in infos]}")
    if a.fuente == "emit":
        infos = construir_cache_emit(infos)
        if not any(i.tipo == "grupo" for i in infos):
            raise SystemExit("ninguna ventana de grupo con EMIT RFL en la grilla")
    log(f"{len(infos)} ventanas, device {device}, fuente {a.fuente}")

    rng = np.random.default_rng(42)
    X, M = tabla_pixeles(infos, fuente, sp, a.pixeles, n_pix, rng)
    n_in = X.shape[1]
    log(f"tabla: {len(X)} pixeles x {n_in} bandas")
    area_emit = Fuente.area_emit
    con_emit = {i.id for i in infos if os.path.exists(ruta_emit_npz(i))}

    filas, curvas = [], []
    for k in folds_a_correr:
        t0 = time.time()
        try:
            claves_tr = sorted({clave[i.id] for i in infos if folds[clave[i.id]] != k})
            if a.muestra:
                parada = set()
            else:
                parada = R.claves_parada(claves_tr, 100 + k)
            tr = [
                i
                for i in infos
                if folds[clave[i.id]] != k and clave[i.id] not in parada
            ]
            es = [i for i in infos if clave[i.id] in parada] or tr
            va = [i for i in infos if folds[clave[i.id]] == k]
            s_va = sitios[
                sitios["grupo"].isin({i.grupo for i in va if i.tipo == "grupo"})
            ]
            lejos = ev.lejos_de(M["x"], M["yy"], s_va["x"], s_va["y"], RADIO)
            sel_tr = M["ventana"].isin({i.id for i in tr}).to_numpy() & lejos
            sel_es = M["ventana"].isin({i.id for i in es}).to_numpy() & lejos
            m, norm, ref, ep_mejor = entrenar_fold(
                X[sel_tr],
                X[sel_es],
                n_in,
                CFG["latente"][a.fuente],
                device,
                k,
                curvas,
                epocas,
            )
            punt = puntuador_ae(m, norm, ref, fuente, device)
            if a.fuente == "emit":
                filas += evaluar(nombre, k, punt, va, sitios, "validacion", area_emit)
            else:
                filas += evaluar(nombre, k, punt, va, sitios, "validacion")
                va_e = [i for i in va if i.id in con_emit]
                filas += evaluar(
                    nombre, k, punt, va_e, sitios, "validacion_area_emit", area_emit
                )
            tr_g = [i for i in tr if i.tipo == "grupo"][:6]
            filas += evaluar(
                nombre,
                k,
                punt,
                tr_g,
                sitios,
                "entrenamiento",
                area_emit if a.fuente == "emit" else None,
            )
            log(
                f"fold {k}: {int(sel_tr.sum())} pixeles, mejor epoca {ep_mejor}, "
                f"ref {ref:.4f}, {time.time() - t0:.0f}s"
            )
        except Exception:  # noqa: BLE001
            log(f"fold {k} FALLO\n{traceback.format_exc()}")
        # se escribe despues de cada pliegue: un corte no borra lo hecho
        if filas:
            pd.DataFrame(filas).to_csv(ruta_filas, index=False)
        if curvas:
            pd.DataFrame(curvas).to_csv(ruta_curvas, index=False)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if not filas:
        raise SystemExit("ningun pliegue termino")
    resumir(ruta_filas, a.fuente, dir_out)
    log(f"listo: {ruta_filas}")


if __name__ == "__main__":
    main()
