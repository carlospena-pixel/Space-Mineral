# Resultados regionales con Sentinel-2 y DEM

Noche del 26 al 27 de noviembre de 2026. Rama `feat/multimineral`.

## Pregunta y respuesta corta

La pregunta guía del proyecto es si se puede detectar dónde hay yacimientos de cobre en el norte de Chile con imágenes satelitales e IA. La versión anterior aprendía litología y no alteración: obtuvo 0,92 en validación cruzada y 0,39 en la prueba final. Esta vez se trabajó a escala regional, con pórfidos reales del USGS y una evaluación que esconde grupos completos de yacimientos.

**El mejor modelo encontró 1 de 5 yacimientos escondidos dentro del 10 % del área, contra 1 de 10 del azar.** El modelo es XGBoost y el yacimiento encontrado es el prospecto Maní. Las redes neuronales no le ganaron a XGBoost.

Con 5 sitios en la prueba final y 19 en la validación cruzada, todavía no se puede afirmar que el modelo detecte pórfidos. Un sitio más o menos cambia la captura en 0,20 en la prueba final y en 0,05 en la validación.

## Datos

Los sitios vienen de la base espacial global de cobre del USGS (Dicken y otros, 2016, SIR 2010-5090-Z), capa `pCu_deps_pros`. La base que pedía el plan, Hammarstrom 2022 (DOI 10.5066/P9AVKJVY), es su actualización para los Andes, pero ScienceBase bloquea las descargas automáticas con Cloudflare. En la caja de latitud -28 a -18 y longitud -71,5 a -67 hay 40 sitios: 25 con estado "deposit" y 15 "prospect". Se consideró yacimiento solo al sitio con estado "deposit" y además tonelaje y ley de cobre informados.

Los sitios a menos de 15 km se unieron en un mismo grupo, lo que dejó 28 grupos. Con semilla 42 se reservaron 5 grupos como prueba final, todos prospectos sin explotar: Betito, Polo Sur, Maní, Puntillas-Galenosa y La Planada (`configs/regional_split.yaml`).

Cada ventana mide 672 × 672 píxeles de 30 m (20,16 km) en EPSG:32719. Se armaron 35 ventanas de grupo y 80 de fondo, a más de 30 km de cualquier sitio. Las imágenes son Sentinel-2 L2A del STAC público de Earth Search (2024 y 2025, la escena con menos nubes, con mosaico en los bordes de tile) y el relieve viene del Copernicus DEM GLO-30. Las 17 variables por píxel son las 10 bandas, los cocientes B11/B12, B4/B2 y B11/B8A, la elevación, la pendiente, la curvatura y la rugosidad.

Los rajos, botaderos y relaves de OpenStreetMap, con 150 m de margen, se excluyeron como zona ignorada para que el modelo no aprenda a reconocer la mina. La etiqueta es 1 en un radio de 2 km alrededor de cada sitio, ignorada entre 2 y 4 km y 0 en el resto. Nubes, sombras, agua, nieve y datos faltantes también quedan ignorados.

## Cómo se evaluó

La métrica es la captura: de los yacimientos escondidos, qué fracción cae dentro del 10 % de la ventana con puntaje más alto. Al azar se espera 0,10. Un sitio que cae sobre la máscara minera o una nube no entra al denominador, porque ahí el mapa no tiene nada que decir. Por eso de los 35 sitios entrenables solo 19 son evaluables: 16 quedan sobre rajos (Escondida, Collahuasi y El Abra, entre otros) o bajo nubes.

Hubo dos validaciones. En la Fase 1 se dejó fuera un grupo a la vez (23 rondas) con submuestreo de 10 ceros por cada uno. Para comparar con las redes se repitió todo con 5 folds por grupo, donde ningún grupo queda partido entre entrenamiento y validación. En ambas, los píxeles a menos de 10 km de un sitio escondido se sacaron del entrenamiento. Las redes usaron un 15 % de los grupos de entrenamiento para decidir cuándo parar, sin mirar el fold de validación.

Escalera completa con 5 folds por grupo:

Fuente: `outputs/regional/escalera_completa.csv`.

| Modelo | Capturados / evaluados | Captura | Lift | Rango entre folds | AUC píxeles | Captura en entrenamiento | Sobreajuste |
|---|---|---|---|---|---|---|---|
| Azar | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,50 | n/a | n/a |
| Índice B11/B12 | 3/19 | 0,16 | 1,58 | 0,00 a 0,25 | 0,53 | n/a | n/a |
| Logística | 2/19 | 0,11 | 1,05 | 0,00 a 0,50 | 0,52 | 4/20 (0,20) | no |
| XGBoost | 4/19 | 0,21 | 2,11 | 0,00 a 0,33 | 0,63 | 18/20 (0,90) | sí |
| CNN 1D espectral | 1/19 | 0,05 | 0,53 | 0,00 a 0,25 | 0,50 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |
| SmallUNet | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,53 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |

La columna de sobreajuste compara la captura en ventanas de entrenamiento con la de validación (brecha mayor a 0,30). En las redes se suma un segundo criterio: en cuántos folds la pérdida de parada temprana terminó al menos 30 % sobre su mínimo mientras la de entrenamiento seguía bajando.

Escalera de la Fase 1, dejando un grupo fuera:

Fuente: `outputs/regional/escalera.csv`.

| Modelo | Capturados / evaluados | Captura | Lift | AUC píxeles |
|---|---|---|---|---|
| Azar | 3/19 | 0,16 | 1,58 | 0,50 |
| Índice B11/B12 | 3/19 | 0,16 | 1,58 | 0,53 |
| Logística | 2/19 | 0,11 | 1,05 | 0,54 |
| XGBoost | 4/19 | 0,21 | 2,11 | 0,62 |

## Lectura de la escalera

XGBoost quedó primero en las dos validaciones, con 4 de 19 sitios y un AUC de píxeles de 0,63 en los 5 folds. Es poco: la diferencia con el índice B11/B12 es un solo yacimiento. El rango entre folds va de 0 a 0,33, así que el resultado depende de qué grupos tocan en cada fold.

La señal de alarma es la brecha. XGBoost captura 18 de 20 sitios en sus propias ventanas de entrenamiento y 4 de 19 en grupos que no vio. Es el mismo patrón del proyecto anterior (0,92 contra 0,39), ahora medido de forma directa.

La CNN 1D y la SmallUNet capturaron 1 de 19 cada una, igual que el azar de esa corrida. En las dos, la pérdida de entrenamiento bajó mientras la de parada temprana subió desde las primeras épocas en los 5 folds (`curva_entrenamiento_unet.png`). Con 23 grupos para aprender, las redes memorizan rasgos de cada zona en vez de una firma que se transfiera.

## Prueba final

Se evaluó una sola vez, con XGBoost reentrenado en todas las ventanas entrenables. Un candado (`outputs/regional/prueba_final.lock`) impide repetirla.

Fuente: `outputs/regional/prueba_final.csv` y `outputs/regional/prueba_final_por_ventana.csv`.

| Modelo | Capturados / evaluados | Captura | Lift | AUC píxeles |
|---|---|---|---|---|
| XGBoost | 1/5 | 0,20 | 2,00 | 0,65 |
| Azar | 0/5 | 0,00 | 0,00 | 0,50 |

| Ventana | Sitios | Modelo | Capturados / evaluados | Inválidos | AUC píxeles |
|---|---|---|---|---|---|
| g003_0 | Betito | XGBoost | 0/1 | 0 | 0,46 |
| g003_0 | Betito | Azar | 0/1 | 0 | 0,50 |
| g011_0 | Polo Sur | XGBoost | 0/1 | 0 | 0,63 |
| g011_0 | Polo Sur | Azar | 0/1 | 0 | 0,50 |
| g016_0 | Maní | XGBoost | 1/1 | 0 | 0,86 |
| g016_0 | Maní | Azar | 0/1 | 0 | 0,50 |
| g020_0 | Puntillas-Galenosa | XGBoost | 0/1 | 0 | 0,56 |
| g020_0 | Puntillas-Galenosa | Azar | 0/1 | 0 | 0,50 |
| g022_0 | La Planada | XGBoost | 0/1 | 0 | 0,75 |
| g022_0 | La Planada | Azar | 0/1 | 0 | 0,50 |

El modelo encontró Maní (AUC de píxeles 0,86) y falló en los otros cuatro. En La Planada el sitio quedó fuera del 10 %, aunque en la figura la mancha de mayor puntaje queda pegada al sitio (AUC 0,75; `ejemplo_ventana_fallo.png`). En Betito el AUC fue 0,46, peor que el azar.

## Sentinel-2 con y sin EMIT

EMIT es un espectrómetro de imágenes de la NASA con 285 bandas, capaz de ver rasgos de absorción finos que Sentinel-2 no resuelve. Se usaron 16 granulos EMIT versión 002, 15 bajados esta noche (29,8 GB) y uno que ya estaba en el repo, que cubren 73 de las 110 ventanas entrenables: las 30 ventanas de grupo y 43 de fondo. Las ventanas de prueba final no se tocaron.

Por píxel se agregaron 11 variables: la profundidad de banda de AlOH a 2200 nm (hombros 2120 y 2250), de caolinita a 2165, de MgOH a 2330 y de Fe³⁺ a 900, más el puntaje L2B de caolinita, montmorillonita, sericita, goethita, hematita, clorita y calcita. La comparación usa los mismos 5 folds por grupo y el mismo conjunto de píxeles para las dos variantes: solo donde hay dato de Sentinel-2 y de EMIT.

Fuente: `outputs/regional/emit_comparacion.csv`. Ventanas con EMIT: 73 (30 de grupo).

| Modelo | Capturados / evaluados | Captura | Lift | AUC píxeles |
|---|---|---|---|---|
| Azar | 2/19 | 0,11 | 1,05 | 0,50 |
| Logística, Sentinel-2 + DEM | 1/19 | 0,05 | 0,53 | 0,50 |
| Logística, Sentinel-2 + DEM + EMIT | 2/19 | 0,11 | 1,05 | 0,52 |
| XGBoost, Sentinel-2 + DEM | 6/19 | 0,32 | 3,16 | 0,62 |
| XGBoost, Sentinel-2 + DEM + EMIT | 4/19 | 0,21 | 2,11 | 0,60 |

Agregar EMIT no mejoró. XGBoost bajó de 6 a 4 sitios capturados y la logística subió de 1 a 2, cambios de uno o dos yacimientos que están dentro del ruido. El AUC de píxeles casi no se movió. Como hay 73 ventanas con EMIT, esto se presenta como resultado de la región y no como caso de estudio, aunque sigue limitado por los mismos 19 sitios evaluables.

Llama la atención que XGBoost solo con Sentinel-2 capture 6 de 19 en este subconjunto y 4 de 19 en la escalera completa. La diferencia viene de tener menos ventanas de fondo y de evaluar solo donde hay EMIT, y muestra cuánto se mueve la captura con 19 puntos (`emit_vs_s2.png`).

## Limitaciones

1. Hay pocos sitios evaluables: 19 en validación y 5 en la prueba final. Ninguna diferencia de estas tablas resiste un intervalo de confianza.
2. Los positivos son un disco de 2 km alrededor de un punto, no alteración cartografiada. Dentro del disco hay roca sana y fuera puede haber alteración.
3. En los mapas de puntaje se ven bordes rectos y arcos que coinciden con los cortes entre escenas del mosaico (`ejemplo_ventana.png`). El modelo responde a diferencias de fecha y radiometría, no solo al terreno.
4. Se usó la base del USGS de 2016 en vez de la de 2022, que trae más sitios.
5. Las redes se probaron con una sola configuración y una GPU de 4 GB. Prithvi-EO-2.0 no se intentó porque necesitaba 12 GB.

## Próximos pasos

Bajar a mano la base de Hammarstrom 2022 y rehacer el split con más sitios. Normalizar cada escena o usar compuestos de varias fechas para que el mosaico no deje costuras. Cambiar la etiqueta de disco por polígonos de alteración cuando existan. Con EMIT, probar la máscara de nubes del producto y espectros completos en vez de cuatro profundidades de banda.

## Figuras

Todas en `outputs/figures/presentacion/`:

- `mapa_yacimientos.png`: los 40 sitios, los 5 grupos escondidos y las ventanas.
- `ejemplo_ventana.png`: Maní, con imagen, etiqueta y puntaje de XGBoost en la prueba final.
- `ejemplo_ventana_fallo.png`: La Planada, un sitio que el modelo no encontró.
- `escalera.png`: captura de los seis modelos con la línea del azar.
- `curva_entrenamiento_unet.png`: pérdida por época de la SmallUNet en los 5 folds.
- `emit_vs_s2.png`: captura y AUC de logística y XGBoost con y sin EMIT, en las mismas 73 ventanas.
- `revision_mascara_minera_1.png` a `revision_mascara_minera_3.png`: las tres ventanas con más huella minera.

## Cómo reproducir

Desde la raíz del repo, con el entorno `mineralmap` activado:

```
python scripts/regional_construir.py --paso imagenes --fondo 80
python scripts/regional_construir.py --paso pbf --fondo 80
python scripts/regional_construir.py --paso osm --fondo 80
python scripts/regional_escalera.py
python scripts/regional_dl.py --modelos clasicos
python scripts/regional_dl.py --modelos cnn1d
python scripts/regional_dl.py --modelos unet
python scripts/regional_dl.py --resumir
python scripts/regional_figuras.py presentacion
python scripts/regional_emit.py buscar
python scripts/regional_emit.py descargar
python scripts/regional_emit.py grilla
python scripts/regional_emit_comparar.py
python scripts/regional_figuras.py emit
python scripts/regional_informe.py
```

La fase EMIT necesita una cuenta NASA Earthdata en `~/.netrc` y ~30 GB libres. El paso `pbf` necesita los extractos de Geofabrik de Chile, Argentina y Bolivia en `data/regional/fuentes/geofabrik/`. La prueba final (`scripts/regional_prueba_final.py`) ya se usó y no debe volver a correrse.
