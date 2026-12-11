# Prithvi-EO-2.0 y autoencoder EMIT en la escalera regional

Corridas del 8 y 9 de diciembre de 2026 en el servidor UCN. Rama `feat/multimineral`. Código en los commits `d024a92`, `4e2018a`, `77430a3` y `a61d9e0`; resultados en `401cfa7`.

**Cómo leer las etiquetas.** VERIFICADO: la cifra sale tal cual de un archivo del repositorio, de un log del servidor o de un cálculo reproducible sobre esos archivos (`python scripts/figuras_noche.py`). INFERIDO: es una interpretación de este informe. "No registrado": no se puede saber desde los archivos disponibles.

## 1. Resumen

1. Se probaron dos modelos nuevos contra la escalera regional: Prithvi-EO-2.0 300M (NASA e IBM), ajustado con 6 bandas de Sentinel-2, y un autoencoder por píxel sobre el espectro completo de EMIT. (VERIFICADO: `scripts/regional_prithvi.py`, `scripts/regional_autoencoder.py`)
2. Prithvi capturó 2 de 19 sitios escondidos (AUC medio 0,56); XGBoost con Sentinel-2 capturó 4 de 19 (AUC 0,63) en las mismas ventanas y pliegues. (VERIFICADO: `prithvi_resumen.csv`, columnas `n_capturados`, `n_evaluados`, `auc_medio`)
3. El autoencoder capturó 4 de 19 con AUC medio 0,50, el valor del azar; XGBoost con Sentinel-2 capturó 6 de 19 (AUC 0,62) en las mismas ventanas con EMIT. (VERIFICADO: `ae_emit_resumen.csv`, mismas columnas)
4. XGBoost sigue siendo el mejor modelo. Ninguna diferencia de captura es significativa con 19 sitios; en AUC, XGBoost es el único que supera a 0,5 con claridad. (VERIFICADO para las pruebas, sección 6; INFERIDO para la conclusión)
5. Importa porque descarta dos enfoques más caros: un modelo fundacional preentrenado y el espectro hiperespectral completo no resuelven el problema de fondo, que es transferir lo aprendido a familias de roca que el modelo no vio. (INFERIDO)

## 2. Datos

### Ventanas

| Dato | Valor | Fuente | Etiqueta |
|---|---|---|---|
| Ventanas del plan | 115 (35 de grupo y 80 de fondo) | `data/regional/plan_ventanas.csv`, columnas `tipo` y `prueba_final` | VERIFICADO |
| Ventanas de prueba final, excluidas | 5 (todas de grupo) | mismo archivo, `prueba_final == True` | VERIFICADO |
| Ventanas entrenables | 110 (30 de grupo y 80 de fondo) | mismo archivo; el log de Prithvi dice "110 ventanas" | VERIFICADO |
| Tamaño de cada ventana | 672 × 672 píxeles de 30 m (20,16 km) | `docs/es/resultados_regional.md` | VERIFICADO |
| Ventanas con EMIT | 73 (30 de grupo y 43 de fondo) | conteo de `data/regional/ventanas/*_emit.npz` | VERIFICADO |
| Ventanas con EMIT que el autoencoder llevó a su caché y usó | no registrado en el repositorio (está en `outputs/regional/noche_autoencoder.log` del servidor) | | no registrado |

### Pliegues

Los dos modelos usan los mismos 5 pliegues por grupo de `outputs/regional/folds.json`: 103 claves, que son 23 grupos entrenables y 80 fondos (una clave por fondo, 10000 + j). Los dos scripts recalculan los pliegues y los comparan con el archivo; los dos logs dicen "folds.json: 103 claves; 0 distintas a las recalculadas". (VERIFICADO: `folds.json` y log de Prithvi del 9 de diciembre)

Dentro de cada pliegue, alrededor del 15 % de las claves de entrenamiento se aparta para la parada temprana (al menos 2 grupos y 1 fondo, semilla 100 + pliegue), y los píxeles a menos de 10 km de los sitios escondidos y de los de prueba final quedan con etiqueta 255, que no se usa. (VERIFICADO: `scripts/regional_dl.py`, funciones `claves_parada` y `etiqueta_fold`)

| Pliegue | Grupos escondidos | Ventanas de validación (de grupo) | Prithvi: entrenamiento / parada / validación | Autoencoder: entrenamiento / parada / validación |
|---|---|---|---|---|
| 0 | 8 | 23 (10) | 72 / 15 / 23 | 46 / 11 / 16 |
| 1 | 3 | 21 (3) | 75 / 14 / 21 | 52 / 10 / 11 |
| 2 | 3 | 21 (3) | 77 / 12 / 21 | 52 / 8 / 13 |
| 3 | 3 | 20 (3) | 78 / 12 / 20 | 52 / 8 / 13 |
| 4 | 6 | 25 (11) | 72 / 13 / 25 | 45 / 8 / 20 |

Fuente: recalculado desde `folds.json` con las mismas funciones del script. Las columnas de Prithvi son VERIFICADO y coinciden con el log en los pliegues 0 (72 / 15 / 23) y 1 (75 / 14 / 21). Las del autoencoder son INFERIDO: suponen que las 73 ventanas con EMIT entraron a la caché, cosa que no quedó registrada en el repositorio.

### Sitios evaluables

De los 35 sitios de los 23 grupos entrenables, 19 son evaluables y 16 no, porque caen sobre la máscara minera, una nube o un dato faltante. Un sitio no evaluable no entra al denominador de la captura. Los dos modelos y todas las referencias usan los mismos 19. (VERIFICADO: 35 sitios con `prueba_final == False` en `outputs/regional/sitios.csv`; suma de `n_evaluados` = 19 y de `n_invalidos` = 16 en las filas `parte == validacion` de `folds_prithvi.csv` y `folds_ae_emit.csv`)

### La prueba final no se tocó

- Ninguna de las 5 ventanas con `prueba_final == True` aparece en `folds_prithvi.csv` ni en `folds_ae_emit.csv`. (VERIFICADO: cruce de la columna `ventana` con `plan_ventanas.csv`)
- Los dos scripts descartan esas ventanas al cargar y lo comprueban con `assert not any(i.prueba_final for i in infos)`. (VERIFICADO: código)
- `scripts/regional_prueba_final.py` no se ejecutó, y ni `outputs/regional/prueba_final.csv` ni `prueba_final_por_ventana.csv` cambiaron en los commits de este trabajo: su último cambio es `67bcb68`, anterior a `d024a92`. (VERIFICADO: `git log`)

## 3. Modelos

### 3.1 Prithvi-EO-2.0

| Aspecto | Valor | Fuente | Etiqueta |
|---|---|---|---|
| Imagen | Sentinel-2 L2A de cada ventana | `scripts/regional_prithvi.py` | VERIFICADO |
| Bandas | B02, B03, B04, B8A, B11 y B12, las equivalentes a HLS (BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2) | `src/mineralmap/regional/noche.py`, `HLS_S2` y `HLS_NOMBRES` | VERIFICADO |
| Normalización | media [1087, 1342, 1433, 2734, 1958, 1363] y desviación [2248, 2179, 2178, 1850, 1242, 1049] del preentrenamiento, divididas por 10 000 | `noche.py`, `PRITHVI_MEDIA` y `PRITHVI_DESV` | VERIFICADO |
| Backbone | `prithvi_eo_v2_300_tl` de terratorch 1.0, pesos preentrenados de Hugging Face | `CFG["modelo"]`, `requirements-noche.txt` | VERIFICADO |
| Tamaño del backbone | unos 300 millones de parámetros, 24 bloques de transformador, dimensión 1024, parches de 16 px | nombre del modelo y configuración de terratorch; no queda escrito en las salidas | INFERIDO |
| Partes congeladas | el embebido de parches y los primeros 12 bloques | `CFG["congelar"] = 12`, `construir_modelo` | VERIFICADO |
| Decodificador | tokens de 4 bloques (a 1/4, 1/2, 3/4 y al final de la profundidad) concatenados; convolución 1×1 a 256 canales; 4 etapas que duplican la resolución (128, 64, 32 y 16 canales; convolución transpuesta, convolución 3×3, BatchNorm y ReLU); convolución 1×1 a 1 logit por píxel | `construir_modelo`, clase `PrithviSeg` | VERIFICADO |
| Pérdida | entropía cruzada binaria con pesos por clase que ignora los píxeles 255 | `dl.perdida_enmascarada` | VERIFICADO |
| Pesos por clase | pliegue 0: negativo 0,600 y positivo 3,008; pliegue 1: 0,597 y 3,074; pliegues 2 a 4: no registrado en el extracto del log | log `noche_prithvi.log` del servidor | VERIFICADO / no registrado |
| Optimizador | AdamW, tasa 1e-5 en el backbone y 1e-4 en el decodificador, decaimiento 0,05 | `optimizador` | VERIFICADO |
| Entrada | parches de 224 × 224, lote de 8, 1024 parches por época (la mitad centrados en un píxel positivo), giros de 90° y volteo como aumento | `CFG`, `dl.muestrear_parches`, `dl.armar_lote` | VERIFICADO |
| Precisión | bfloat16 con autocast en CUDA | `correr_fold` | VERIFICADO |
| Épocas | máximo 30; se corrieron 6, 6, 7, 6 y 6 por pliegue | `CFG["epocas"]`; `curvas_prithvi.csv`, filas por `fold` | VERIFICADO |
| Parada temprana | paciencia 5 sobre la pérdida de 128 parches fijos de las ventanas de parada; se guarda la mejor época | `CFG["paciencia"]`, `dl.ParadaTemprana` | VERIFICADO |
| Mejor época por pliegue | 0, 0, 1, 0 y 0 | `curvas_prithvi.csv`, mínimo de `perdida_validacion` con la regla de `ParadaTemprana`; el log confirma "mejor epoca 0" en el pliegue 0 | VERIFICADO |
| Tope de tiempo | 75 minutos por pliegue (no se alcanzó) | `CFG["minutos_por_fold"]` | VERIFICADO |
| Tiempo por pliegue | pliegue 0: 168 s; pliegues 1 a 4 juntos: 530 s (de 12:15:54 a 12:24:44); por separado: no registrado | log `noche_prithvi.log` | VERIFICADO / no registrado |
| Tiempo total | 12 min 25 s, de 12:12:21 a 12:24:46 del 9 de diciembre, con la descarga de los pesos | log `noche_prithvi.log` | VERIFICADO |
| GPU | una NVIDIA RTX A5000 de 24 564 MiB, `CUDA_VISIBLE_DEVICES=0` | `nvidia-smi` y log ("GPU visible: NVIDIA RTX A5000") | VERIFICADO |
| Memoria de GPU | 3634 MiB y 2374 MiB en dos lecturas puntuales de `nvidia-smi`; el máximo no se registró | salida de `nvidia-smi` | VERIFICADO / no registrado |
| Predicción | ventana completa con parches de 224 px solapados 32 px | `dl.predecir_ventana_unet` | VERIFICADO |

### 3.2 Autoencoder EMIT

| Aspecto | Valor | Fuente | Etiqueta |
|---|---|---|---|
| Imagen | EMIT L2A reflectancia (RFL) versión 002, llevada a la grilla de 30 m de cada ventana con la GLT y reproyección bilineal | `scripts/regional_autoencoder.py`, `construir_cache_emit` | VERIFICADO |
| Bandas | todas las de EMIT salvo 1320 a 1450 nm, 1770 a 1970 nm y las sobre 2450 nm | `noche.py`, `AGUA_NM` y `MAX_NM` | VERIFICADO |
| Número de bandas usadas | no registrado en el repositorio (está en `data/regional/cache_ae/emit_bandas.json` y en el log del servidor) | | no registrado |
| Granulos | 16 granulos distintos para las 73 ventanas | columna `granulo` de los 73 `*_emit.npz` | VERIFICADO |
| Píxeles de entrenamiento | hasta 20 000 por ventana, solo de etiqueta 0, válidos, dentro del área con EMIT y a más de 10 km de los sitios escondidos; la etiqueta nunca es el objetivo | `CFG["pix_por_ventana"]`, `tabla_pixeles`, opción `--pixeles negativos` | VERIFICADO |
| Píxeles por pliegue | pliegue 4: 886 621; pliegues 0 a 3: no registrado en el extracto del log | log `noche_autoencoder.log` | VERIFICADO / no registrado |
| Normalización | media y desviación por banda de los píxeles de entrenamiento de cada pliegue | `entrenar_fold` | VERIFICADO |
| Arquitectura | perceptrón multicapa simétrico por píxel, con GELU: entrada, 256, 64, latente 12 y de vuelta | `noche.capas_autoencoder` y `construir_autoencoder`, `CFG["latente"]["emit"]` | VERIFICADO para la regla y el latente; INFERIDO para 256 y 64, que dependen del número de bandas no registrado (son esos valores si hay 128 bandas o más) |
| Pérdida | error cuadrático medio de reconstrucción | `entrenar_fold` | VERIFICADO |
| Optimizador | Adam, tasa 1e-3, lote 4096 | `CFG` | VERIFICADO |
| Épocas | máximo 60; se corrieron 51, 60, 43, 43 y 49 por pliegue | `CFG["epocas"]`; `curvas_ae_emit.csv` | VERIFICADO |
| Parada temprana | paciencia 6 sobre el error de reconstrucción de los píxeles de las ventanas de parada | `CFG["paciencia"]` | VERIFICADO |
| Mejor época por pliegue | 44, 58, 36, 36 y 42 | `curvas_ae_emit.csv`, `perdida_validacion`; el log confirma 42 en el pliegue 4 | VERIFICADO |
| Puntaje | e / (e + mediana del error en entrenamiento), entre 0 y 1; en el pliegue 4 la mediana fue 0,0002 | `noche.error_a_puntaje`; log | VERIFICADO |
| Área evaluada | solo donde hay las 17 capas de Sentinel-2 y DEM y las 11 de EMIT, la misma área que la comparación con XGBoost | `Fuente.area_emit`; columna `frac_area` de `folds_ae_emit.csv` | VERIFICADO |
| Tope de tiempo | 60 minutos por pliegue (no se alcanzó) | `CFG["minutos_por_fold"]` | VERIFICADO |
| Tiempo por pliegue | pliegue 4: 287 s; pliegues 0 a 3: no registrado en el extracto del log | log | VERIFICADO / no registrado |
| Tiempo total de la segunda corrida | 65 min 34 s, de 12:12:19 a 13:17:53 del 9 de diciembre, con el resto de la descarga EMIT, la caché y los 5 pliegues | log | VERIFICADO |
| Dispositivo | CPU, 16 hilos (`OMP_NUM_THREADS=16`), prioridad `nice 10`; sin GPU | `scripts/noche_modelos.sh` con `MODO=cpu`; log "Autoencoder en CPU (OMP_NUM_THREADS=16)" | VERIFICADO |

### 3.3 Errores y reinicios

| Fecha y hora | Qué pasó | Efecto | Fuente | Etiqueta |
|---|---|---|---|---|
| 8 dic | El nodo Slurm del servidor estaba `down*` ("Not responding") y `slurmd` en `failed`; fuera de Slurm la GPU daba "Failed to initialize NVML" | Ese día no hubo GPU; el autoencoder se lanzó en CPU y Prithvi quedó pendiente | salidas de `sinfo`, `systemctl` y `nvidia-smi` | VERIFICADO |
| 8 dic | Conflictos de dependencias (terratorch 1.0 con jsonargparse y packaging) y error `CXXABI_1.3.15` de `libstdc++` al importar | Se fijaron versiones en `requirements-noche.txt` y `LD_LIBRARY_PATH` en el entorno conda | commits `77430a3`; salida de `pip` | VERIFICADO |
| 8 dic, 14:13:05 a 14:51:53 | Primera corrida del autoencoder: bajó 16 archivos MIN y 13 RFL (casi todos de 1876 MB en unos 313 s; uno de 3659 MB en 610 s) | | log `noche_autoencoder.log` | VERIFICADO |
| 8 dic, 14:55:45 | El servidor se reinició | Cortó la primera corrida durante la descarga, antes de entrenar | `uptime -s` | VERIFICADO |
| 9 dic, 12:12:19 | Segunda corrida del autoencoder; el paso de descarga alcanzó su tope de 30 GB y saltó 2 granulos RFL (20230114T202337 y 20230220T200150) | El autoencoder baja aparte los granulos que falten antes de entrenar; si los bajó, no quedó en el extracto del log | log | VERIFICADO / no registrado |
| 9 dic | La GPU quedó accesible fuera de Slurm (una sola RTX A5000 visible); Slurm seguía `down*` | Prithvi corrió en tmux con `CUDA_VISIBLE_DEVICES=0` | `nvidia-smi`, `sinfo` | VERIFICADO |
| 9 dic | Aviso de Hugging Face por descarga sin token | Ninguno | log de Prithvi | VERIFICADO |
| 9 dic | Ningún pliegue falló ni se quedó sin memoria; los dos terminaron "fin con codigo 0" | Los CSV tienen los 5 pliegues | logs; columna `fold` de los CSV (0 a 4) | VERIFICADO |

## 4. Resultados

Captura: fracción de sitios escondidos que cae en el 10 % de la ventana con mayor puntaje; al azar se espera 0,10. Lift: captura dividida por la captura esperada al azar (columna `azar`). AUC: AUC de píxeles con etiqueta 1 contra 0 dentro de cada ventana; el AUC medio promedia las ventanas que lo tienen, incluidas las de sitio no evaluable. (VERIFICADO: `src/mineralmap/regional/evaluacion.py`, funciones `evaluar_mapa` y `resumir`)

### 4.1 Tablas comparativas en las mismas ventanas

**Prithvi frente a la escalera con Sentinel-2.** Mismas 30 ventanas de grupo y mismos pliegues.

| Modelo | Capturados / evaluados | Captura | Lift | AUC medio | Grupos |
|---|---|---|---|---|---|
| **Prithvi** | 2/19 | 0,11 | 1,05 | 0,56 | 23 |
| Azar | 1/19 | 0,05 | 0,53 | 0,50 | 23 |
| Índice B11/B12 | 3/19 | 0,16 | 1,58 | 0,53 | 23 |
| Logística, Sentinel-2 + DEM | 2/19 | 0,11 | 1,05 | 0,52 | 23 |
| XGBoost, Sentinel-2 + DEM | 4/19 | 0,21 | 2,11 | 0,63 | 23 |

Fuente: `outputs/regional/prithvi_resumen.csv`, columnas `n_capturados`, `n_evaluados`, `captura`, `lift`, `auc_medio` y `n_grupos`; las filas de referencia vienen de `folds_clasicos.csv`. VERIFICADO.

**Autoencoder frente a los modelos con y sin EMIT.** Mismas 30 ventanas de grupo, mismos pliegues y misma área con EMIT.

| Modelo | Capturados / evaluados | Captura | Lift | AUC medio | Grupos |
|---|---|---|---|---|---|
| **Autoencoder EMIT** | 4/19 | 0,21 | 2,11 | 0,50 | 23 |
| Logística, Sentinel-2 + DEM | 1/19 | 0,05 | 0,53 | 0,50 | 23 |
| XGBoost, Sentinel-2 + DEM | 6/19 | 0,32 | 3,16 | 0,62 | 23 |
| Logística, Sentinel-2 + DEM + EMIT | 2/19 | 0,11 | 1,05 | 0,52 | 23 |
| XGBoost, Sentinel-2 + DEM + EMIT | 4/19 | 0,21 | 2,11 | 0,60 | 23 |
| Azar | 2/19 | 0,11 | 1,05 | 0,50 | 23 |

Fuente: `outputs/regional/ae_emit_resumen.csv`, mismas columnas; las filas de referencia vienen de `emit_comparacion_por_ventana.csv`. VERIFICADO.

El azar no da lo mismo en las dos tablas (1/19 y 2/19) porque son corridas distintas del mapa aleatorio y el área evaluada cambia. Esa diferencia da una idea del ruido con 19 sitios. (VERIFICADO para las cifras; INFERIDO para la causa)

![Captura de los modelos](../../outputs/figures/presentacion/captura_modelos_noche.png)

### 4.2 Por pliegue

**Prithvi**, con XGBoost en las mismas ventanas:

| Pliegue | Ventanas de grupo | Capturados / evaluados | Captura | Lift | AUC medio | XGBoost capturados / evaluados | XGBoost AUC medio |
|---|---|---|---|---|---|---|---|
| 0 | 10 | 1/6 | 0,17 | 1,67 | 0,56 | 2/6 | 0,70 |
| 1 | 3 | 0/2 | 0,00 | 0,00 | 0,64 | 0/2 | 0,60 |
| 2 | 3 | 0/1 | 0,00 | 0,00 | 0,88 | 0/1 | 0,53 |
| 3 | 3 | 1/4 | 0,25 | 2,50 | 0,75 | 0/4 | 0,64 |
| 4 | 11 | 0/6 | 0,00 | 0,00 | 0,42 | 2/6 | 0,58 |
| Total | 30 | 2/19 | 0,11 | 1,05 | 0,56 | 4/19 | 0,63 |

**Autoencoder EMIT**, con XGBoost solo Sentinel-2 en las mismas ventanas y área:

| Pliegue | Ventanas de grupo | Capturados / evaluados | Captura | Lift | AUC medio | XGBoost S2 capturados / evaluados | XGBoost S2 AUC medio |
|---|---|---|---|---|---|---|---|
| 0 | 10 | 0/6 | 0,00 | 0,00 | 0,38 | 2/6 | 0,66 |
| 1 | 3 | 0/2 | 0,00 | 0,00 | 0,50 | 0/2 | 0,60 |
| 2 | 3 | 0/1 | 0,00 | 0,00 | 0,40 | 0/1 | 0,53 |
| 3 | 3 | 3/4 | 0,75 | 7,50 | 0,66 | 2/4 | 0,62 |
| 4 | 11 | 1/6 | 0,17 | 1,67 | 0,57 | 2/6 | 0,58 |
| Total | 30 | 4/19 | 0,21 | 2,11 | 0,50 | 6/19 | 0,62 |

Fuente: filas `parte == validacion` de `folds_prithvi.csv`, `folds_ae_emit.csv`, `folds_clasicos.csv` (modelo `xgboost`) y `emit_comparacion_por_ventana.csv` (modelo `xgboost_s2`); columnas `n_capturados`, `n_evaluados`, `azar` y `auc`, agregadas por `fold` como en `evaluacion.resumir`. VERIFICADO.

### 4.3 Por grupo

"n/a" indica que el grupo no tiene sitio evaluable (captura y lift no se definen) o que la ventana no tiene píxeles de las dos clases (AUC). Con 1 o 2 sitios por grupo, la captura solo puede valer 0, 0,5 o 1, y el lift de un grupo es poco informativo. (VERIFICADO para las cifras; INFERIDO para la advertencia)

**Prithvi:**

| Grupo | Sitios | Pliegue | Ventanas | Capturados / evaluados | Inválidos | Captura | Lift | AUC | XGBoost capturados | XGBoost AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Cerro Casale | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,42 | 0/1 | 0,56 |
| 1 | Inca de Oro | 2 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,88 | 0/1 | 0,53 |
| 2 | Potrerillos | 0 | 1 | 0/0 | 1 | n/a | n/a | 0,75 | 0/0 | 0,47 |
| 4 | El Salvador | 1 | 1 | 0/0 | 1 | n/a | n/a | 0,87 | 0/0 | 0,73 |
| 5 | Rio Frio | 4 | 1 | 0/0 | 1 | n/a | n/a | 0,32 | 0/0 | 0,49 |
| 6 | Taca Taca Bajo, Taca Taca Alto | 0 | 1 | 1/2 | 0 | 0,50 | 5,00 | 0,56 | 1/2 | 0,76 |
| 7 | Angelina | 3 | 1 | 1/1 | 0 | 1,00 | 10,00 | 0,79 | 0/1 | 0,83 |
| 8 | Escondida, Chimborazo | 0 | 3 | 0/1 | 1 | 0,00 | 0,00 | 0,42 | 0/1 | 0,76 |
| 9 | Lomas Bayas | 2 | 1 | 0/0 | 1 | n/a | n/a | n/a | 0/0 | n/a |
| 10 | Gaby | 2 | 1 | 0/0 | 1 | n/a | n/a | n/a | 0/0 | n/a |
| 12 | Centinela | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,80 | 1/1 | 0,74 |
| 13 | Esperanza, El Telégrafo | 0 | 1 | 0/0 | 2 | n/a | n/a | n/a | 0/0 | n/a |
| 14 | Sierra Gorda, Spence | 3 | 1 | 0/2 | 0 | 0,00 | 0,00 | 0,67 | 0/2 | 0,36 |
| 15 | Lilian | 1 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,63 | 0/1 | 0,65 |
| 17 | Antucoya | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,54 | 0/1 | 0,74 |
| 18 | Opache, Toki, Mansa Mina, Chuquicamata | 4 | 3 | 0/2 | 2 | 0,00 | 0,00 | 0,38 | 1/2 | 0,60 |
| 19 | Conchi, El Abra | 1 | 1 | 0/1 | 1 | 0,00 | 0,00 | 0,42 | 0/1 | 0,42 |
| 21 | El Loa, Quebrada Blanca, Ujina, Collahuasi, Copaquire | 4 | 4 | 0/1 | 4 | 0,00 | 0,00 | 0,49 | 0/1 | 0,44 |
| 23 | Cerro Colorado | 0 | 1 | 0/0 | 1 | n/a | n/a | 0,71 | 0/0 | 0,79 |
| 24 | Queen Elizabeth | 4 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,47 | 1/1 | 0,83 |
| 25 | Mocha | 4 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,47 | 0/1 | 0,55 |
| 26 | Ticnámar | 4 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,45 | 0/1 | 0,64 |
| 27 | Dos Hermanos | 3 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,79 | 0/1 | 0,72 |

**Autoencoder EMIT** (la última columna es la fracción media de cada ventana que entra al área evaluada con EMIT, columna `frac_area`):

| Grupo | Sitios | Pliegue | Ventanas | Capturados / evaluados | Inválidos | Captura | Lift | AUC | XGBoost S2 capturados | XGBoost S2 AUC | Fracción evaluada |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Cerro Casale | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,39 | 0/1 | 0,59 | 0,81 |
| 1 | Inca de Oro | 2 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,40 | 0/1 | 0,53 | 0,98 |
| 2 | Potrerillos | 0 | 1 | 0/0 | 1 | n/a | n/a | 0,46 | 0/0 | 0,44 | 0,99 |
| 4 | El Salvador | 1 | 1 | 0/0 | 1 | n/a | n/a | 0,93 | 0/0 | 0,69 | 0,65 |
| 5 | Rio Frio | 4 | 1 | 0/0 | 1 | n/a | n/a | 0,87 | 0/0 | 0,50 | 0,86 |
| 6 | Taca Taca Bajo, Taca Taca Alto | 0 | 1 | 0/2 | 0 | 0,00 | 0,00 | 0,46 | 1/2 | 0,76 | 1,00 |
| 7 | Angelina | 3 | 1 | 1/1 | 0 | 1,00 | 10,00 | 0,79 | 1/1 | 0,81 | 1,00 |
| 8 | Escondida, Chimborazo | 0 | 3 | 0/1 | 1 | 0,00 | 0,00 | 0,43 | 0/1 | 0,69 | 0,58 |
| 9 | Lomas Bayas | 2 | 1 | 0/0 | 1 | n/a | n/a | n/a | 0/0 | n/a | 0,10 |
| 10 | Gaby | 2 | 1 | 0/0 | 1 | n/a | n/a | n/a | 0/0 | n/a | 0,89 |
| 12 | Centinela | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,38 | 1/1 | 0,64 | 0,70 |
| 13 | Esperanza, El Telégrafo | 0 | 1 | 0/0 | 2 | n/a | n/a | n/a | 0/0 | n/a | 0,91 |
| 14 | Sierra Gorda, Spence | 3 | 1 | 1/2 | 0 | 0,50 | 5,00 | 0,67 | 1/2 | 0,39 | 0,91 |
| 15 | Lilian | 1 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,46 | 0/1 | 0,67 | 0,77 |
| 17 | Antucoya | 0 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,10 | 0/1 | 0,69 | 1,00 |
| 18 | Opache, Toki, Mansa Mina, Chuquicamata | 4 | 3 | 0/2 | 2 | 0,00 | 0,00 | 0,49 | 0/2 | 0,55 | 0,60 |
| 19 | Conchi, El Abra | 1 | 1 | 0/1 | 1 | 0,00 | 0,00 | 0,12 | 0/1 | 0,45 | 1,00 |
| 21 | El Loa, Quebrada Blanca, Ujina, Collahuasi, Copaquire | 4 | 4 | 0/1 | 4 | 0,00 | 0,00 | 0,42 | 0/1 | 0,46 | 0,74 |
| 23 | Cerro Colorado | 0 | 1 | 0/0 | 1 | n/a | n/a | 0,34 | 0/0 | 0,78 | 1,00 |
| 24 | Queen Elizabeth | 4 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,59 | 1/1 | 0,87 | 0,83 |
| 25 | Mocha | 4 | 1 | 1/1 | 0 | 1,00 | 10,00 | 0,63 | 0/1 | 0,57 | 1,00 |
| 26 | Ticnámar | 4 | 1 | 0/1 | 0 | 0,00 | 0,00 | 0,78 | 1/1 | 0,70 | 1,00 |
| 27 | Dos Hermanos | 3 | 1 | 1/1 | 0 | 1,00 | 10,00 | 0,51 | 0/1 | 0,66 | 1,00 |

Fuente: las mismas filas de la sección 4.2, agregadas por `grupo`; nombres de sitios de `outputs/regional/sitios.csv`, columna `nombre`. VERIFICADO.

### 4.4 Ventanas de entrenamiento

Cada pliegue también evalúa hasta 6 ventanas de grupo que el modelo sí vio. Prithvi captura ahí 8 de 15 sitios (AUC medio 0,88), contra 2 de 19 en validación. El autoencoder captura 3 de 15 (AUC 0,60). (VERIFICADO: filas `parte == entrenamiento` de `folds_prithvi.csv` y `folds_ae_emit.csv`)

## 5. Curvas de entrenamiento

![Curvas de Prithvi](../../outputs/figures/presentacion/curva_entrenamiento_prithvi.png)

`outputs/figures/presentacion/curva_entrenamiento_prithvi.png`: en los 5 pliegues, la pérdida de entrenamiento baja (por ejemplo, de 0,31 a 0,18 en el pliegue 0) mientras la de parada temprana sube desde la primera época (de 0,62 a 1,11 en el mismo pliegue). (VERIFICADO: `curvas_prithvi.csv`, columnas `perdida_entrenamiento` y `perdida_validacion`)

![Curvas del autoencoder](../../outputs/figures/presentacion/curva_entrenamiento_ae_emit.png)

`outputs/figures/presentacion/curva_entrenamiento_ae_emit.png`, en escala logarítmica: las dos pérdidas bajan juntas, desde valores entre 0,01 y 0,1 en la primera época hasta alrededor de 0,001 o menos al final. La mejor época está entre la 36 y la 58, y en el pliegue 1 se llegó al máximo de 60 épocas. (VERIFICADO: `curvas_ae_emit.csv`)

En el autoencoder, la pérdida de entrenamiento es el promedio de los lotes durante la época, y la de parada se mide al final. En Prithvi, las dos se miden al final de la época sobre 128 parches fijos. (VERIFICADO: código de cada script)

Las tres figuras se generan con `python scripts/figuras_noche.py`.

## 6. Interpretación

**Prithvi memoriza y no transfiere.** La mejor época fue la primera en 4 de los 5 pliegues y la segunda en el otro (VERIFICADO: sección 3.1). A partir de ahí, cada época mejora el ajuste a las ventanas de entrenamiento y empeora el de las ventanas de parada. La brecha también se ve en la captura: 8 de 15 en ventanas vistas contra 2 de 19 en grupos escondidos (VERIFICADO: sección 4.4). Con 23 grupos y positivos definidos como un disco de 2 km alrededor de un punto, el modelo aprende rasgos de cada zona y no una firma común de la alteración. Es el mismo patrón que mostraron la CNN 1D y la SmallUNet en `docs/es/resultados_regional.md`. (INFERIDO)

**El autoencoder mide rareza, no alteración.** Sus curvas son sanas: reconstruye bien píxeles que no vio (VERIFICADO: sección 5). Pero lo raro en el espectro EMIT de estas ventanas no coincide con los alrededores de los pórfidos: el AUC medio es 0,50, en 15 de 25 ventanas no supera 0,5, y llega a 0,10 en Antucoya y 0,12 en Conchi y El Abra (VERIFICADO: `folds_ae_emit.csv`, columna `auc`). Salares, sombras, restos de nubes o bordes entre granulos pueden ser más anómalos que una zona alterada. (INFERIDO) Sus 4 capturas se concentran en un pliegue: 3 de 4 en el pliegue 3, y 1 de 15 en los otros cuatro (VERIFICADO: tabla de la sección 4.2). Lo más probable es que sean suerte. (INFERIDO)

**Por qué XGBoost sigue arriba.** XGBoost trabaja sobre las 17 capas de Sentinel-2 y DEM, con cocientes de bandas ya diseñados para arcillas (B11/B12, B11/B8A), y es el único modelo con AUC claramente sobre 0,5 en las mismas ventanas (VERIFICADO: tabla de abajo). Prithvi recibe solo 6 bandas, sin el DEM ni los cocientes, y el autoencoder no usa las etiquetas como objetivo. (VERIFICADO para las entradas; INFERIDO para la explicación)

**Significancia con 19 sitios.** Todas las cifras de esta tabla salen de `python scripts/figuras_noche.py` sobre los CSV citados. (VERIFICADO)

| Prueba | Resultado |
|---|---|
| Probabilidad de capturar al menos k de 19 al azar (binomial, p = 0,10) | 2 o más: 0,58; 4 o más: 0,115; 6 o más: 0,0086 |
| IC 95 % de Wilson para la captura | 2/19: 0,03 a 0,31; 4/19: 0,09 a 0,43; 6/19: 0,15 a 0,54 |
| Prithvi contra XGBoost, captura pareada por ventana (prueba del signo) | Prithvi captura más en 1 ventana y XGBoost en 3; p = 0,625 |
| Autoencoder contra XGBoost S2, captura pareada (signo) | 2 contra 4 ventanas; p = 0,688 |
| Autoencoder contra azar, captura pareada (signo) | 4 contra 2 ventanas; p = 0,688 |
| Prithvi contra XGBoost, AUC pareado (Wilcoxon, 25 ventanas) | medias 0,556 y 0,631; p = 0,071 |
| Autoencoder contra XGBoost S2, AUC pareado (Wilcoxon, 25 ventanas) | medias 0,499 y 0,616; p = 0,026 |
| Autoencoder contra XGBoost S2 + EMIT, AUC pareado (Wilcoxon) | medias 0,499 y 0,602; p = 0,039 |
| AUC por ventana contra 0,5 (Wilcoxon) | Prithvi p = 0,25 (13 de 25 sobre 0,5); autoencoder p = 0,69 (10 de 25); XGBoost p = 0,0004 (19 de 25); XGBoost S2 en área EMIT p = 0,0004 (19 de 25) |

Lectura (INFERIDO):

- Ninguna diferencia de captura es significativa. Los intervalos se solapan, y 4 de 19 tiene una probabilidad de 0,115 de salir por azar. Solo los 6 de 19 de XGBoost S2 en el área EMIT quedan bajo 0,05, y con varias comparaciones a la vez eso tampoco es concluyente.
- El AUC separa mejor, porque usa todos los píxeles y no solo 19 puntos. XGBoost queda sobre 0,5 con claridad y Prithvi y el autoencoder no. El autoencoder queda por debajo de XGBoost con p = 0,026 y 0,039.
- Estas pruebas suponen ventanas independientes. No lo son del todo, porque algunos grupos tienen hasta 4 ventanas, y no se corrigió por comparaciones múltiples. Los valores p deben leerse como orientación.

## 7. Limitaciones y trabajo futuro

**Limitaciones**

1. Hay 19 sitios evaluables. Un sitio más o menos cambia la captura en 0,05. (VERIFICADO para el número; INFERIDO para el efecto)
2. Los positivos son discos de 2 km alrededor de un punto, no alteración cartografiada. Esto afecta a todos los modelos. (VERIFICADO: `docs/es/resultados_regional.md`)
3. Prithvi se probó con una sola configuración, sin buscar hiperparámetros, con 6 bandas y sin el DEM. Una búsqueda habría necesitado otra validación para no sobreajustar a estos 19 sitios. (VERIFICADO para la configuración; INFERIDO para lo demás)
4. Prithvi recibió una sola imagen por ventana, sin fecha ni ubicación, aunque la variante `_tl` del modelo puede usarlas. (VERIFICADO: el script solo entrega la imagen; INFERIDO: que `_tl` admite fecha y ubicación, y su efecto)
5. El autoencoder se entrenó solo con píxeles de etiqueta 0 y no aprende nada sobre alteración. La comparación con XGBoost cambia a la vez el modelo y el sensor. La comparación justa del sensor es XGBoost con y sin EMIT, que no mejoró (de 6/19 a 4/19). (VERIFICADO: `ae_emit_resumen.csv`; INFERIDO: la lectura)
6. En la segunda corrida, la descarga saltó 2 granulos RFL por el tope de 30 GB. Que el autoencoder los haya bajado después, y cuántas ventanas EMIT usó, no quedó en el repositorio. Las 30 ventanas de grupo sí se evaluaron. (VERIFICADO: log y `folds_ae_emit.csv`; no registrado lo demás)
7. Los logs completos (`noche_prithvi.log`, `noche_autoencoder.log`, `noche_emit_descarga.log`) quedaron solo en el servidor, porque `.gitignore` excluye todo `outputs/regional/` salvo los CSV. Por eso varias cifras de la sección 3 figuran como no registradas. (VERIFICADO: `.gitignore`, reglas `outputs/regional/*` y `!outputs/regional/*.csv`)
8. En `scripts/regional_prithvi.py`, el reintento ante falta de memoria baja el lote pero sale del ciclo sin volver a intentar el pliegue. No afectó esta corrida porque no hubo falta de memoria. (VERIFICADO: no hubo fallos, sección 3.3; INFERIDO: la lectura del código)

**Trabajo futuro**

1. Copiar los logs del servidor al repositorio de documentación o a un anexo, para completar las cifras no registradas.
2. Si se quiere probar el sensor con Prithvi: Prithvi con Sentinel-2 y con EMIT reducido a las 6 bandas HLS en las mismas 73 ventanas, con el mismo modelo y los mismos pliegues. Usar el espectro EMIT completo requiere un modelo preentrenado para hiperespectral.
3. Agregar a Prithvi el DEM y los cocientes, o entregarle sus embeddings congelados a XGBoost, en vez de ajustar el backbone con 23 grupos.
4. Mejorar las etiquetas (polígonos de alteración) y sumar sitios (Hammarstrom 2022) antes de probar modelos más grandes. Con 19 sitios no se puede distinguir un modelo bueno de uno con suerte.
5. Arreglar el reintento por falta de memoria de `regional_prithvi.py`.

## 8. Cómo reproducir

### Requisitos previos

Ventanas, escalera clásica y comparación EMIT, como en `docs/es/resultados_regional.md` (producen `folds.json`, `folds_clasicos.csv` y `emit_comparacion_por_ventana.csv`):

```
python scripts/regional_construir.py --paso imagenes --fondo 80
python scripts/regional_construir.py --paso pbf --fondo 80
python scripts/regional_construir.py --paso osm --fondo 80
python scripts/regional_dl.py --modelos clasicos
python scripts/regional_emit.py buscar
python scripts/regional_emit.py descargar
python scripts/regional_emit.py grilla
python scripts/regional_emit_comparar.py
```

### Entorno en el servidor (Python 3.10, entorno conda `mineralmap`)

```
conda activate mineralmap
pip install "torch==2.10.0" -r requirements-noche.txt
pip check
conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
conda deactivate
conda activate mineralmap
```

La cuenta de NASA Earthdata va solo en `~/.netrc`, con permisos 600; no va en el código.

### Prueba rápida

```
python scripts/regional_prithvi.py --muestra 3 --device cpu
python scripts/regional_autoencoder.py --fuente s2 --muestra 3 --device cpu
pytest -q tests/test_regional_noche.py
```

### Corridas completas, como se hicieron

Autoencoder en CPU, en la sesión tmux `noche_ae` (descarga EMIT si falta y, si EMIT falla, repite con `--fuente s2`):

```
MODO=cpu bash scripts/noche_modelos.sh
```

Prithvi en la GPU 0, en la sesión tmux `noche_prithvi`:

```
tmux new-session -d -s noche_prithvi -c "$PWD" "CUDA_VISIBLE_DEVICES=0 PY=$(command -v python) bash scripts/noche_modelos.sh prithvi 2>&1 | tee -a outputs/regional/noche_prithvi.log; exec bash"
```

Si Slurm funciona, `bash scripts/noche_modelos.sh` lanza los dos con `sbatch`, una GPU por trabajo.

Equivalente sin el lanzador:

```
python scripts/regional_prithvi.py --device cuda
python scripts/regional_autoencoder.py --fuente emit --device cpu
```

### Figuras y pruebas de este informe

```
python scripts/figuras_noche.py
```

Escribe las tres figuras en `outputs/figures/presentacion/` e imprime las pruebas de la sección 6.

### Revisar el avance en el servidor

```
tmux ls
tail -n 30 outputs/regional/noche_prithvi.log
tail -n 30 outputs/regional/noche_autoencoder.log
```

## Archivos

| Archivo | Contenido |
|---|---|
| `outputs/regional/folds_prithvi.csv` | una fila por ventana, pliegue y parte (validación o entrenamiento) |
| `outputs/regional/curvas_prithvi.csv` | pérdida por época y pliegue |
| `outputs/regional/prithvi_resumen.csv` | Prithvi junto a la escalera clásica en las mismas ventanas |
| `outputs/regional/folds_ae_emit.csv` | igual que el de Prithvi, más `frac_area` |
| `outputs/regional/curvas_ae_emit.csv` | error de reconstrucción por época y pliegue |
| `outputs/regional/ae_emit_resumen.csv` | autoencoder junto a logística y XGBoost con y sin EMIT |
| `outputs/figures/presentacion/curva_entrenamiento_prithvi.png` | curvas de Prithvi |
| `outputs/figures/presentacion/curva_entrenamiento_ae_emit.png` | curvas del autoencoder |
| `outputs/figures/presentacion/captura_modelos_noche.png` | captura con IC 95 % en las dos comparaciones |
| `scripts/figuras_noche.py` | genera las figuras y las pruebas |
