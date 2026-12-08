"""Construye la base regional: sitios, grupos, split, ventanas y .npz.

Uso (desde la raiz, con el entorno activado):
    python scripts/regional_construir.py --fondo 40
    python scripts/regional_construir.py --fondo 80 --extra-por-grupo 1   # ampliar

Cada ventana se guarda en data/regional/ventanas/<id>.npz y se salta si ya
existe, asi el script se puede cortar y retomar.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from mineralmap.regional import (
    etiquetas,
    features,
    fuentes,
    grilla,
    grupos,
    yacimientos,
)

GDB = (
    "data/regional/fuentes/usgs_sir2010_5090z/extraido/sir20105090z_gis.zip/"
    "USGS_global_copper.gdb"
)
DIR = "data/regional"
DIR_V = os.path.join(DIR, "ventanas")
SPLIT = "configs/regional_split.yaml"
OSM_GPKG = os.path.join(DIR, "fuentes", "osm_minero.gpkg")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def preparar_sitios() -> pd.DataFrame:
    s = yacimientos.cargar_usgs(GDB)
    s = grupos.agregar_grupos(s, 15.0)
    if os.path.exists(SPLIT):
        pf = grupos.cargar_prueba_final(SPLIT)
        log(f"split existente, prueba final = {pf}")
    else:
        pf = grupos.elegir_prueba_final(s, 5, seed=42)
        grupos.guardar_split(
            SPLIT,
            pf,
            s,
            todos_los_grupos=sorted(int(g) for g in s["grupo"].unique()),
            fuente="USGS SIR 2010-5090-Z, capa pCu_deps_pros (respaldo de Hammarstrom 2022)",
        )
        log(f"split nuevo, prueba final = {pf}")
    s["prueba_final"] = s["grupo"].isin(pf)
    os.makedirs("outputs/regional", exist_ok=True)
    s[
        [
            "sitio_id",
            "nombre",
            "lat",
            "lon",
            "x",
            "y",
            "grupo",
            "estado",
            "explotado",
            "prueba_final",
            "SiteStatus",
            "Dev_Status",
            "Tonnage_Mt",
            "Cu_pct",
        ]
    ].to_csv("outputs/regional/sitios.csv", index=False)
    return s


def planificar_ventanas(s: pd.DataFrame, n_fondo: int, extra: int) -> pd.DataFrame:
    """Una ventana por grupo; si el grupo no cabe con margen, ventanas extra
    centradas en los sitios que quedaron fuera. Cada sitio queda asignado a una
    sola ventana "propia" (columna `sitios`), que es donde se evalua.

    Las ventanas extra usan otro generador para no mover las ya construidas.
    """
    rng = np.random.default_rng(42)
    rng_extra = np.random.default_rng(4343)
    filas = []
    for g, sub in s.groupby("grupo"):
        xs, ys = sub["x"].to_numpy(), sub["y"].to_numpy()
        ids = sub["sitio_id"].to_numpy()
        pf = bool(sub["prueba_final"].iloc[0])
        v, ok = grilla.ventana_para_grupo(xs, ys, rng)
        dentro = np.array(
            [grilla.margen_minimo(v, [x], [y]) >= 4000 for x, y in zip(xs, ys)]
        )
        filas.append(
            dict(
                id=f"g{g:03d}_0",
                tipo="grupo",
                grupo=int(g),
                x0=v.x0,
                y0=v.y0,
                cumple_margen=ok,
                prueba_final=pf,
                sitios=";".join(str(i) for i in ids[dentro]),
            )
        )
        k = 1
        while (~dentro).any():
            j = int(np.flatnonzero(~dentro)[0])
            v, ok = grilla.ventana_para_grupo(xs[[j]], ys[[j]], rng_extra)
            nuevos = (~dentro) & np.array(
                [grilla.margen_minimo(v, [x], [y]) >= 4000 for x, y in zip(xs, ys)]
            )
            nuevos[j] = True
            dentro |= nuevos
            filas.append(
                dict(
                    id=f"g{g:03d}_{k}",
                    tipo="grupo",
                    grupo=int(g),
                    x0=v.x0,
                    y0=v.y0,
                    cumple_margen=ok,
                    prueba_final=pf,
                    sitios=";".join(str(i) for i in ids[nuevos]),
                )
            )
            k += 1
    xmin, ymin = s["x"].min() - 60_000, s["y"].min() - 60_000
    xmax, ymax = s["x"].max() + 60_000, s["y"].max() + 60_000
    rng_f = np.random.default_rng(4242)
    fondo = grilla.ventanas_fondo(
        n_fondo, s["x"], s["y"], rng_f, (xmin, ymin, xmax, ymax)
    )
    for i, v in enumerate(fondo):
        filas.append(
            dict(
                id=f"f{i:03d}",
                tipo="fondo",
                grupo=-1,
                x0=v.x0,
                y0=v.y0,
                cumple_margen=True,
                prueba_final=False,
                sitios="",
            )
        )
    return pd.DataFrame(filas)


def construir_ventana(fila) -> dict:
    """Paso 1: Sentinel-2 + DEM -> <id>.npz (sin mascara minera ni etiquetas)."""
    v = grilla.Ventana(fila.x0, fila.y0)
    items = fuentes.buscar_escenas(v)
    if not items:
        raise RuntimeError("sin escena Sentinel-2")
    bandas, nube, usados = fuentes.leer_sentinel2_mosaico(items, v)
    item = next(it for it in items if it["id"] == usados[0])
    dem = fuentes.leer_dem(v)
    cubo = features.apilar(bandas, dem)
    sin_dato = ~np.all(np.isfinite(cubo), axis=0)
    np.savez(
        os.path.join(DIR_V, f"{fila.id}.npz"),
        cubo=cubo.astype(np.float32),
        nube=nube,
        sin_dato=sin_dato,
        x0=v.x0,
        y0=v.y0,
        grupo=fila.grupo,
        prueba_final=fila.prueba_final,
        tipo=fila.tipo,
        item=item["id"],
        items=np.array(usados),
        fecha=item["properties"]["datetime"],
        nubes=item["properties"].get("eo:cloud_cover", np.nan),
        nombres=np.array(features.NOMBRES),
    )
    return dict(
        id=fila.id,
        item=item["id"],
        n_escenas=len(usados),
        fecha=item["properties"]["datetime"],
        frac_nube=float(nube.mean()),
        frac_sin_dato=float(sin_dato.mean()),
        frac_dem_nan=float(np.isnan(dem).mean()),
    )


def etiquetar_ventana(ruta, s, geoms_utm) -> dict:
    """Paso 2: mascara minera OSM + etiquetas -> <id>_lab.npz."""
    with np.load(ruta) as z:
        v = grilla.Ventana(float(z["x0"]), float(z["y0"]))
        nube, sin_dato = z["nube"], z["sin_dato"]
    minero = fuentes.mascara_minera(v, geoms_utm, 150.0)
    invalido = nube | minero | sin_dato
    lab = etiquetas.etiquetar(
        v, s["x"].to_numpy(), s["y"].to_numpy(), invalido=invalido
    )
    np.savez(ruta[:-4] + "_lab.npz", minero=minero, etiqueta=lab)
    return dict(
        frac_minero=float(minero.mean()),
        frac_invalido=float(invalido.mean()),
        n_pos=int((lab == 1).sum()),
        n_neg=int((lab == 0).sum()),
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fondo", type=int, default=40)
    ap.add_argument("--extra-por-grupo", type=int, default=0)
    ap.add_argument("--max", type=int, default=0, help="limite de ventanas (prueba)")
    ap.add_argument(
        "--paso", choices=["todo", "imagenes", "pbf", "osm"], default="todo"
    )
    a = ap.parse_args(argv)

    os.makedirs(DIR_V, exist_ok=True)
    s = preparar_sitios()
    log(
        f"{len(s)} sitios, {s['grupo'].nunique()} grupos, "
        f"{(s['estado'] == 'yacimiento').sum()} yacimientos"
    )

    plan = planificar_ventanas(s, a.fondo, a.extra_por_grupo)
    plan.to_csv(os.path.join(DIR, "plan_ventanas.csv"), index=False)
    if a.max:
        plan = plan.head(a.max)
    log(f"plan: {len(plan)} ventanas ({(plan.tipo == 'grupo').sum()} de grupo)")

    if a.paso in ("todo", "imagenes"):
        ruta_res = os.path.join(DIR, "resumen_ventanas.csv")
        filas = (
            pd.read_csv(ruta_res).to_dict("records") if os.path.exists(ruta_res) else []
        )
        for fila in plan.itertuples():
            if os.path.exists(os.path.join(DIR_V, f"{fila.id}.npz")):
                continue
            for intento in range(3):
                try:
                    t = time.time()
                    r = construir_ventana(fila)
                    r.update(
                        tipo=fila.tipo, grupo=fila.grupo, prueba_final=fila.prueba_final
                    )
                    filas.append(r)
                    pd.DataFrame(filas).to_csv(ruta_res, index=False)
                    log(f"{fila.id} ok en {time.time() - t:.0f}s {json.dumps(r)[:150]}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"{fila.id} intento {intento + 1} fallo: {e}")
                    traceback.print_exc(limit=2, file=sys.stdout)
                    time.sleep(5)
            else:
                log(f"{fila.id} SALTADA tras 3 fallos")

    if a.paso == "pbf":
        rutas = [
            os.path.join(DIR, "fuentes", "geofabrik", f"{p}-latest.osm.pbf")
            for p in ("chile", "argentina", "bolivia")
        ]
        lon, lat = s["lon"], s["lat"]
        bb = (
            float(lon.min()) - 1,
            float(lat.min()) - 1,
            float(lon.max()) + 1,
            float(lat.max()) + 1,
        )
        g = fuentes.extraer_minero_pbf(
            [r for r in rutas if os.path.exists(r)], bb, OSM_GPKG
        )
        log(f"pbf: {len(g)} geometrias mineras -> {OSM_GPKG}")

    if a.paso in ("todo", "osm"):
        import geopandas as gpd

        if not os.path.exists(OSM_GPKG):
            raise SystemExit("falta el GeoPackage minero: corre --paso pbf")
        g = gpd.read_file(OSM_GPKG).to_crs(grilla.CRS)
        geoms_todas = list(g.geometry)
        filas = []
        for fila in plan.itertuples():
            ruta = os.path.join(DIR_V, f"{fila.id}.npz")
            if not os.path.exists(ruta):
                continue
            r = etiquetar_ventana(ruta, s, geoms_todas)
            r.update(
                id=fila.id,
                tipo=fila.tipo,
                grupo=fila.grupo,
                prueba_final=fila.prueba_final,
            )
            filas.append(r)
            log(f"{fila.id} etiquetada: {json.dumps(r)[:140]}")
        pd.DataFrame(filas).to_csv(
            os.path.join(DIR, "resumen_etiquetas.csv"), index=False
        )
        log(f"etiquetadas {len(filas)} ventanas")
    log("listo")


if __name__ == "__main__":
    main()
