"""Fase EMIT: busqueda, descarga, grilla y features para las ventanas regionales.

Uso:
    python scripts/regional_emit.py buscar      # elige granulos -> data/regional/emit/plan_emit.csv
    python scripts/regional_emit.py descargar   # RFL + MASK + L2B MIN, max 30 GB, limite de velocidad
    python scripts/regional_emit.py grilla      # features EMIT por ventana -> <id>_emit.npz

Las ventanas de prueba final NO se procesan (la prueba final ya se uso).
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

from mineralmap.regional import emit as E
from mineralmap.regional.fuentes import bbox_lonlat
from mineralmap.regional.grilla import Ventana

DIR = "data/regional/emit"
PLAN = os.path.join(DIR, "plan_emit.csv")
TOPE_GB = 30.0
LOCAL = {  # granulo ya descargado para Cerro Colorado (reutilizado)
    "EMIT_L2A_RFL_002_20240716T190259": "data/raw/emit/EMIT_L2A_RFL_002_20240716T190259.nc",
    "EMIT_L2B_MIN_002_20240716T190259": "data/raw/emit/EMIT_L2B_MIN_002_20240716T190259.nc",
}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def marca(ur: str) -> str:
    """'EMIT_L2A_RFL_002_20240716T190259_2419813_009' -> '20240716T190259'."""
    return ur.split("_")[4]


def buscar():
    import earthaccess
    from shapely.geometry import box

    earthaccess.login(strategy="netrc")
    plan = pd.read_csv("data/regional/plan_ventanas.csv")
    plan = plan[~plan["prueba_final"]]
    bb = (-71.8, -28.4, -66.6, -17.6)
    rfl = [
        g
        for g in earthaccess.search_data(
            short_name=E.COLECCION_RFL, bounding_box=bb, count=-1
        )
        if "_002_" in g["umm"]["GranuleUR"]
    ]
    mins = [
        g
        for g in earthaccess.search_data(
            short_name=E.COLECCION_MIN, bounding_box=bb, count=-1
        )
        if "_002_" in g["umm"]["GranuleUR"]
    ]
    min_por_marca = {marca(g["umm"]["GranuleUR"]): g for g in mins}
    log(f"v002: {len(rfl)} RFL, {len(mins)} MIN")
    gran = {}
    for g in rfl:
        ur = g["umm"]["GranuleUR"]
        gran[ur] = dict(
            ur=ur,
            polis=E.poligonos_granulo(g),
            nubes=E.nubes_granulo(g),
            links=g.data_links(),
            tiene_min=marca(ur) in min_por_marca,
            min_links=(
                min_por_marca[marca(ur)].data_links()
                if marca(ur) in min_por_marca
                else []
            ),
        )
    # candidatos por ventana
    cand = {}
    for f in plan.itertuples():
        caja = box(*bbox_lonlat(Ventana(f.x0, f.y0)))
        cs = []
        for ur, d in gran.items():
            if not d["tiene_min"] or not any(p.intersects(caja) for p in d["polis"]):
                continue
            cob = E.cobertura(d["polis"], caja)
            if cob >= 0.5 and (np.isnan(d["nubes"]) or d["nubes"] <= 30):
                cs.append(dict(id=ur, cob=cob, nubes=d["nubes"]))
        cand[f.id] = cs
    log(
        f"ventanas con algun candidato: {sum(1 for v in cand.values() if v)} de {len(plan)}"
    )
    # voraz: el granulo con mas ventanas nuevas (grupo vale 3, fondo 1)
    peso = {f.id: (3 if f.tipo == "grupo" else 1) for f in plan.itertuples()}
    cubiertas, elegidos = {}, []
    local_ur = [u for u in gran if marca(u) == "20240716T190259"]
    presupuesto = TOPE_GB - 0.0
    gb_por = 1.95  # RFL ~1,85 GB + MASK + MIN (estimado, se mide al bajar)
    while True:
        mejor, ganancia = None, 0
        for ur in gran:
            if ur in elegidos:
                continue
            g_ = sum(
                peso[v]
                for v, cs in cand.items()
                if v not in cubiertas and any(c["id"] == ur for c in cs)
            )
            if ur in local_ur:
                g_ *= 1000  # gratis: ya esta en disco
            if g_ > ganancia:
                mejor, ganancia = ur, g_
        if mejor is None:
            break
        costo = 0 if mejor in local_ur else gb_por
        if costo > presupuesto:
            break
        presupuesto -= costo
        elegidos.append(mejor)
        for v, cs in cand.items():
            if v not in cubiertas:
                c = [c for c in cs if c["id"] == mejor]
                if c:
                    cubiertas[v] = dict(
                        granulo=mejor, cob=c[0]["cob"], nubes=c[0]["nubes"]
                    )
    filas = []
    for f in plan.itertuples():
        if f.id in cubiertas:
            d = cubiertas[f.id]
            filas.append(dict(id=f.id, tipo=f.tipo, grupo=f.grupo, **d))
    out = pd.DataFrame(filas)
    os.makedirs(DIR, exist_ok=True)
    out.to_csv(PLAN, index=False)
    links = []
    for ur in elegidos:
        d = gran[ur]
        for u in d["links"] + d["min_links"]:
            base = os.path.basename(u)
            if "RFLUNCERT" in base or "MINUNCERT" in base:
                continue
            links.append(dict(granulo=ur, url=u, archivo=base))
    pd.DataFrame(links).to_csv(os.path.join(DIR, "links_emit.csv"), index=False)
    log(
        f"elegidos {len(elegidos)} granulos; ventanas con EMIT: {len(out)} "
        f"({(out.tipo == 'grupo').sum()} de grupo, {(out.tipo == 'fondo').sum()} de fondo)"
    )
    print(out.to_string(index=False))


def descargar():
    """Baja RFL y L2B MIN en el orden del plan (los granulos que cubren mas
    ventanas primero), con 2 hilos de 6 MB/s y tope total de 30 GB."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import earthaccess

    earthaccess.login(strategy="netrc")
    links = pd.read_csv(os.path.join(DIR, "links_emit.csv"))
    # primero los MIN (livianos), despues los RFL
    links["orden"] = links["archivo"].str.contains("L2B_MIN").map({True: 0, False: 1})
    links = links.sort_values("orden", kind="mergesort")
    candado = threading.Lock()
    estado = {"usado": 0.0}

    def una(r):
        local = LOCAL.get("_".join(r.archivo.replace(".nc", "").split("_")[:5]))
        if local and os.path.exists(local):
            log(f"{r.archivo}: reutilizo {local}")
            return
        destino = os.path.join(DIR, "granulos", r.archivo)
        if os.path.exists(destino):
            with candado:
                estado["usado"] += os.path.getsize(destino) / 1e9
            return
        with candado:
            if estado["usado"] + 1.9 > TOPE_GB:
                log(f"tope de {TOPE_GB} GB: se salta {r.archivo}")
                return
            estado["usado"] += 1.9 if "RFL" in r.archivo else 0.06  # reserva
        sesion = earthaccess.get_requests_https_session()
        for intento in range(3):
            try:
                t = time.time()
                n = E.descargar_limitado(sesion, r.url, destino, max_mbps=6.0)
                log(f"{r.archivo}: {n / 1e6:.0f} MB en {time.time() - t:.0f}s")
                return
            except Exception as e:  # noqa: BLE001
                log(f"{r.archivo} intento {intento + 1} fallo: {e}")
                time.sleep(10)
        log(f"{r.archivo} SALTADO tras 3 fallos")

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(una, links.itertuples()))
    total = sum(
        os.path.getsize(os.path.join(DIR, "granulos", f))
        for f in os.listdir(os.path.join(DIR, "granulos"))
        if f.endswith(".nc")
    )
    log(f"descarga terminada: {total / 1e9:.1f} GB en disco")


def ruta_archivo(granulo_rfl: str, tipo: str) -> str | None:
    """Archivo local del granulo: tipo 'RFL' o 'MIN'."""
    m = marca(granulo_rfl)
    clave = f"EMIT_L2A_RFL_002_{m}" if tipo == "RFL" else f"EMIT_L2B_MIN_002_{m}"
    if clave in LOCAL and os.path.exists(LOCAL[clave]):
        return LOCAL[clave]
    d = os.path.join(DIR, "granulos")
    if not os.path.isdir(d):
        return None
    for f in os.listdir(d):
        if f.startswith(clave) and f.endswith(".nc"):
            return os.path.join(d, f)
    return None


def grilla():
    """Features EMIT por ventana -> data/regional/ventanas/<id>_emit.npz.
    Procesa solo los granulos ya descargados; se puede correr varias veces."""
    import yaml

    from mineralmap.io.emit import apply_glt, read_emit_l2b_min
    from mineralmap.spectral.emit_scores import band_depth_score, resolve_library_ids

    with open("configs/pistas_cerro_colorado.yaml", encoding="utf-8") as f:
        mins_cfg = yaml.safe_load(f)["emit_l2b"]["minerales"]
    plan = pd.read_csv(PLAN)
    hechos = 0
    for gr, sub in plan.groupby("granulo"):
        pend = [
            r
            for r in sub.itertuples()
            if not os.path.exists(f"data/regional/ventanas/{r.id}_emit.npz")
        ]
        if not pend:
            continue
        p_rfl, p_min = ruta_archivo(gr, "RFL"), ruta_archivo(gr, "MIN")
        if p_rfl is None or p_min is None:
            continue
        t = time.time()
        feats, meta = E.features_rfl_sensor(p_rfl)
        orto = {k: apply_glt(a, meta.glt) for k, a in feats.items()}
        l2b = read_emit_l2b_min(p_min)
        for m in E.MINERALES_L2B:
            c = mins_cfg[m]
            ids = resolve_library_ids(l2b.library, c["entradas"], c["grupo"])
            sc = band_depth_score(
                l2b.mineral_id[c["grupo"]], l2b.band_depth[c["grupo"]], ids
            )
            orto[f"l2b_{m}"] = apply_glt(sc, l2b.glt)
        for r in pend:
            v = Ventana(
                *pd.read_csv("data/regional/plan_ventanas.csv")
                .set_index("id")
                .loc[r.id, ["x0", "y0"]]
                .astype(float)
            )
            capas = [
                E.a_ventana(orto[k], meta.transform, meta.crs, v, True)
                for k in E.BANDAS_EMIT_FEATS
            ]
            capas += [
                E.a_ventana(orto[f"l2b_{m}"], l2b.transform, l2b.crs, v, False)
                for m in E.MINERALES_L2B
            ]
            cubo = np.stack(capas).astype(np.float32)
            np.savez(
                f"data/regional/ventanas/{r.id}_emit.npz",
                emit=cubo,
                nombres=np.array(E.NOMBRES_EMIT),
                granulo=gr,
            )
            hechos += 1
            log(
                f"{r.id}: EMIT listo, {100 * np.isfinite(cubo[0]).mean():.0f} % con dato"
            )
        log(f"granulo {gr}: {time.time() - t:.0f}s")
        del feats, orto, l2b
    log(f"grilla: {hechos} ventanas nuevas")


if __name__ == "__main__":
    {"buscar": buscar, "descargar": descargar, "grilla": grilla}[sys.argv[1]]()
