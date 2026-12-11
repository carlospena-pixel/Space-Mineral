"""Escala regional: yacimientos reales del norte de Chile, ventanas y evaluacion
que esconde grupos completos de yacimientos.

Modulos:
- `yacimientos`: carga, filtro y clasificacion yacimiento/prospecto.
- `grupos`: agrupa sitios cercanos y fija la prueba final.
- `grilla`: ventanas de 672 x 672 px a 30 m en EPSG:32719.
- `etiquetas`: anillo de 2 km, zona gris y mascaras.
- `features`: indices y derivados del DEM.
- `s2`, `dem`, `osm`: descarga de cada fuente.
- `evaluacion`: dejar un grupo fuera, submuestreo y captura.
"""
