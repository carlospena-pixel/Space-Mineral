"""Agrupa sitios cercanos y elige los grupos de prueba final.

Dos sitios a menos de `dist_km` quedan en el mismo grupo, y la relacion es
transitiva (componentes conexas): si A esta cerca de B y B de C, A, B y C van
juntos aunque A y C esten lejos. Asi ningun yacimiento escondido tiene un
vecino cercano en entrenamiento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from mineralmap.regional.grilla import lonlat_a_utm


def agrupar(x: np.ndarray, y: np.ndarray, dist_m: float = 15_000.0) -> np.ndarray:
    """Etiqueta de grupo (0..k-1) por componentes conexas a menos de `dist_m`.

    Los grupos se numeran por orden de aparicion del primer sitio.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    padre = np.arange(n)

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for i in range(n):
        d = np.hypot(x[i + 1 :] - x[i], y[i + 1 :] - y[i])
        for j in np.nonzero(d < dist_m)[0] + i + 1:
            ri, rj = raiz(i), raiz(j)
            if ri != rj:
                padre[max(ri, rj)] = min(ri, rj)
    raices = np.array([raiz(i) for i in range(n)])
    _, etiquetas = np.unique(raices, return_inverse=True)
    # renumerar por orden de aparicion
    orden = {}
    out = np.empty(n, dtype=int)
    for i, e in enumerate(etiquetas):
        out[i] = orden.setdefault(e, len(orden))
    return out


def agregar_grupos(sitios: pd.DataFrame, dist_km: float = 15.0) -> pd.DataFrame:
    """Agrega `x`, `y` (EPSG:32719) y `grupo` a la tabla de sitios."""
    out = sitios.copy()
    x, y = lonlat_a_utm(out["lon"].to_numpy(), out["lat"].to_numpy())
    out["x"], out["y"] = x, y
    out["grupo"] = agrupar(x, y, dist_km * 1000.0)
    return out


def elegir_prueba_final(
    sitios: pd.DataFrame, n_grupos: int = 5, seed: int = 42
) -> list[int]:
    """Elige `n_grupos` grupos para la prueba final, con semilla fija.

    Preferencia: primero los grupos sin ningun sitio explotado que tengan al
    menos un prospecto; si no alcanzan, se completa con el resto. Dentro de cada
    nivel el orden es aleatorio con `seed`.
    """
    rng = np.random.default_rng(seed)
    resumen = sitios.groupby("grupo").agg(
        explotado=("explotado", "any"),
        prospectos=("estado", lambda s: int((s == "prospecto").sum())),
    )
    preferidos = resumen.index[(~resumen["explotado"]) & (resumen["prospectos"] > 0)]
    resto = resumen.index.difference(preferidos)
    a = list(rng.permutation(np.asarray(preferidos)))
    b = list(rng.permutation(np.asarray(resto)))
    elegidos = (a + b)[:n_grupos]
    if len(elegidos) < n_grupos:
        raise ValueError(f"Solo hay {len(elegidos)} grupos; se pidieron {n_grupos}.")
    return sorted(int(g) for g in elegidos)


def guardar_split(
    ruta: str, prueba_final: list[int], sitios: pd.DataFrame, **extra
) -> None:
    """Escribe configs/regional_split.yaml con los grupos bloqueados."""
    detalle = {
        int(g): sorted(sitios.loc[sitios["grupo"] == g, "nombre"].tolist())
        for g in prueba_final
    }
    doc = {
        "descripcion": (
            "Grupos de PRUEBA FINAL. No se usan para entrenar ni para elegir "
            "modelos. Se evaluan una sola vez al final (Fase 5)."
        ),
        "semilla": 42,
        "dist_agrupacion_km": 15.0,
        "prueba_final": [int(g) for g in prueba_final],
        "sitios_prueba_final": detalle,
        **extra,
    }
    with open(ruta, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, allow_unicode=True, sort_keys=False)


def cargar_prueba_final(ruta: str = "configs/regional_split.yaml") -> list[int]:
    with open(ruta, encoding="utf-8") as f:
        return [int(g) for g in yaml.safe_load(f)["prueba_final"]]


def grupos_entrenables(grupos: np.ndarray, prueba_final: list[int]) -> np.ndarray:
    """Grupos permitidos para entrenar y elegir modelos (excluye la prueba final)."""
    g = np.unique(np.asarray(grupos))
    return g[~np.isin(g, prueba_final)]
