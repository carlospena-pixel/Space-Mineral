# Bitácora Space Mineral · sesión nocturna 26-27 nov 2026

Etiquetas: **VERIFICADO** (cifra copiada de un archivo, con su ruta), **INFERIDO**
(deducido de lo verificado), **SUPUESTO** (decisión mía sin poder consultar).

## ESTADO ACTUAL / PRÓXIMO PASO

- Hora de la última actualización: 03:32 (Chile). **Todo cerrado**, incluida la
  fase EMIT (03:27), antes del tope de las 06:00 para EMIT y de las 08:00 para
  todo. Nada queda marcado como preliminar.
- Respuesta corta: el mejor modelo (XGBoost) encontró 1 de 5 yacimientos
  escondidos dentro del 10 % del área, contra 1 de 10 del azar. Las redes no le
  ganaron. Agregar EMIT tampoco mejoró. Informe en `docs/es/resultados_regional.md`.
- Falta solo que Camila revise y corra los comandos git del final.
  **No volver a correr** `scripts/regional_prueba_final.py`.

---

## Puesta a punto (00:13 – 00:45, ~30 min)

**git status al empezar** (VERIFICADO, salida de `git status`): rama
`feat/multimineral`, al día con origin; un solo archivo sin seguimiento,
`historial.txt`. No lo toqué; trabajo encima.

**Lectura**: CLAUDE.md, environment.yml, pyproject.toml. No existen
`docs/superpowers/specs` ni `docs/superpowers/plans`.

**Hardware** (VERIFICADO, `nvidia-smi` y PowerShell):
- GPU: NVIDIA GeForce RTX 3050 Laptop, **4 GB** de VRAM, driver 616.92.
- RAM: 12,2 GB en total; **0,7 GB libres** al empezar (Discord, Spotify,
  WhatsApp y otras apps abiertas). Esto obliga a procesar ventana por ventana.
- Disco: C: 12,6 GB libres; D: 722 GB libres. Todo lo nuevo va en D:.
- CPU: 12 hilos.

**Entorno**:
- Existe `mineralmap` (Python 3.10.22, numpy 2.2.6, rasterio 1.4.3,
  geopandas 1.1.4, xgboost 3.2.0). No creé `mineralmap-v2`.
- Falla 1: `pytest` caía con `Windows fatal exception 0xc06d007f` en
  matplotlib y en sklearn. Causa: llamar al `python.exe` del entorno sin activar
  conda deja fuera `Library\bin` del PATH y la MKL no encuentra sus DLL. Hasta
  `a @ a` en numpy caía. Arreglo: exportar el PATH como lo hace la activación.
- Falla 2: 5 tests de `test_scene_builder.py` no abrían los `.jp2`. Causa: faltaba
  `GDAL_DRIVER_PATH`. Arreglo: exportarlo.
- Resultado: `283 passed, 1 skipped` (VERIFICADO, salida de `pytest -q`).
- Instalé con pip: `pystac-client`, `requests` y `torch 2.14.1+cu126`
  (`torch.cuda.is_available() == True`, VERIFICADO).

**Decisión sobre la Fase 4 (Prithvi)**: la regla pide 12 GB o más de VRAM y hay
4 GB. **Se salta** (VERIFICADO por `nvidia-smi`).

**Decisión sobre la Fase 3 con GPU de 4 GB** (SUPUESTO): hay GPU, pero el lote
de 64 con 4 niveles probablemente no cabe en 4 GB. Pruebo esa configuración y,
si se queda sin memoria, bajo el lote hasta que quepa. Queda anotado lo que se
use realmente.

## Fase 1 · Base regional

### a) Yacimientos

- **Falla**: la base de Hammarstrom 2022 (DOI 10.5066/P9AVKJVY) está en
  ScienceBase, que responde 403 con un desafío de Cloudflare para curl y
  también para el navegador integrado ("Performing security verification").
  Chrome con la extensión no estaba conectado. No intenté saltarme la
  verificación. Tampoco hay enlace directo en data.usgs.gov ni en data.gov
  (solo el XML de metadatos, que sí bajé y usé para conocer las columnas).
- **Decisión (SUPUESTO)**: uso la base espacial global USGS 2016 (Dicken y
  otros, SIR 2010-5090-Z, `sir20105090z_gis.zip`, 66 MB, dominio público),
  capa `pCu_deps_pros`. Es la base que Hammarstrom 2022 actualiza para los
  Andes (sus columnas de 2015 vienen de ahí). Queda en
  `data/regional/fuentes/usgs_sir2010_5090z/`. Pendiente para Camila: bajar a
  mano el zip de Hammarstrom 2022 desde el navegador y repetir.
- Filtro latitud −28 a −18 y longitud −71,5 a −67: **40 sitios**, 25 con
  `SiteStatus = deposit` y 15 `prospect` (VERIFICADO, conteo de la capa).
- Criterio yacimiento/prospecto (el más conservador): yacimiento solo si
  `SiteStatus = deposit` **y** tonelaje y ley de Cu válidos (> 0; el USGS usa
  −9999 como vacío). Todo lo demás es prospecto. "Explotado" si `Dev_Status`
  es Producer o Past Producer. En la base de 2022 la columna equivalente es
  `Status_21`, con la misma regla según su metadato.

### b) Grupos y prueba final

- Agrupación por componentes conexas a menos de 15 km (transitiva), en
  EPSG:32719: **28 grupos** de los 40 sitios (VERIFICADO, salida de
  `regional_construir.py`).
- Prueba final con semilla 42, prefiriendo grupos sin ningún sitio explotado y
  con al menos un prospecto: grupos **3, 11, 16, 20 y 22** (Betito, Polo Sur,
  Maní, Puntillas-Galenosa y La Planada; VERIFICADO,
  `configs/regional_split.yaml`). Quedan 23 grupos para entrenar y elegir.
- Bloqueo: `tests/test_regional_base.py::test_split_del_repo_bloquea_al_menos_5_grupos`
  y `test_grupos_de_prueba_final_quedan_bloqueados`. Además los scripts de
  evaluación no cargan ventanas de prueba final y descartan los píxeles a menos
  de 10 km de sus sitios (SUPUESTO conservador: un grupo vecino puede compartir
  terreno con una ventana de prueba).

### c) Ventanas

- Una ventana por grupo (28) centrada en el centroide con desplazamiento
  aleatorio uniforme en un disco de 5 km, exigiendo que todos los sitios del
  grupo queden a 4 km o más del borde. 40 ventanas de fondo con el centro a más
  de 30 km de todo sitio y a menos de 80 km (SUPUESTO: el tope de 80 km las deja
  en la franja con pórfidos y fuera del mar), sin solaparse entre sí.
- Total de la muestra chica: 68 ventanas (28 de grupo, 5 de ellas de prueba
  final, y 40 de fondo).

### d) Sentinel-2

- STAC Earth Search, `sentinel-2-l2a`, 2024-01-01 a 2025-12-31, nubes < 20 %,
  ordenado por nubosidad; se toma la primera escena que cubre entera la ventana.
  Lectura con `WarpedVRT` directo a la grilla de 30 m: 10 m con promedio, 20 m
  con bilineal, SCL con vecino más cercano. ~15 s por ventana.
- SCL enmascarado: 0, 1, 3, 6, 8, 9, 10, 11 (sin dato, saturado, sombra, agua,
  nubes, cirros, nieve). SUPUESTO: agua y nieve también, porque no son roca.
- **Falla corregida**: la primera ventana daba azul negativo (percentil 1 =
  −0,031). Earth Search ya aplica el offset BOA (`earthsearch:boa_offset_applied
  = True`) y yo lo restaba otra vez. Ahora se omite si esa propiedad es verdadera
  (test `test_escala_no_resta_offset_si_ya_esta_aplicado`). Se borró y rehízo esa
  ventana.

### e) DEM

- Copernicus GLO-30 desde `copernicus-dem-30m` (AWS, sin cuenta), mosaico de las
  tiles de 1° que tocan la ventana, bilineal a 30 m. Pendiente (grados),
  curvatura (laplaciano) y rugosidad (TRI, media de |Δz| con los 8 vecinos).

### f) Máscara minera (OSM)

- **Falla**: Overpass respondió 502 (servidor saturado) a la consulta de toda la
  región, y el espejo kumi no respondió. curl sin User-Agent recibe 406.
- Arreglo: consulta compacta `nwr` por ventana, con User-Agent explícito y caché
  en `data/regional/fuentes/osm/`. Filtros: `landuse=quarry`,
  `man_made=mineshaft|adit|spoil_heap|tailings_pond`, `industrial=mine`,
  `water=tailings`, `reservoir_type=tailings`, `landfill=tailings`. Buffer 150 m.
- La descarga de imágenes y la de OSM se separaron en dos pasos
  (`--paso imagenes` y `--paso osm`) para que una no frene a la otra.
- **Segunda falla**: aun así Overpass entregó ~0,7 ventanas por minuto (~40 s
  por consulta, cola del servidor). **Decisión**: bajé los extractos Geofabrik
  de Chile, Argentina y Bolivia (353 + 437 + 175 MB, ODbL, tamaños iguales al
  Content-Length) y filtré con el driver OSM de GDAL (`--paso pbf`, ~4 min):
  **1004 geometrías mineras** en `data/regional/fuentes/osm_minero.gpkg`
  (VERIFICADO, log de `regional_construir.py`). Filtros equivalentes: polígonos
  con `landuse=quarry`, `man_made` en spoil_heap, tailings_pond, mineshaft o
  adit, `industrial=mine` o `water=tailings`; puntos con `man_made` mineshaft o
  adit. Detuve el proceso de Overpass (que había empezado yo).
- Huella minera por ventana (VERIFICADO, `data/regional/resumen_etiquetas.csv`):
  media 3,7 % de la ventana, máximo 46,4 % (g008_0, Escondida y Chimborazo).
  Las 3 con más huella (g008_0, g013_0, g021_0) están en
  `outputs/figures/presentacion/revision_mascara_minera_{1,2,3}.png`. En g008_0
  la máscara cubre los rajos, botaderos y tranques de Escondida.
- g013_0 y g021_0 quedan con **0 píxeles positivos**: todo su anillo de 2 km cae
  bajo la máscara minera. Sus sitios cuentan como "inválidos" en la captura.

### g) Etiquetas y h) features

- Etiqueta 1 a ≤ 2 km de **cualquier** sitio USGS (yacimiento o prospecto), 255
  entre 2 y 4 km, 0 en el resto, y 255 donde hay mina, nube o NaN. SUPUESTO:
  todos los sitios cuentan como positivos, porque dejar un prospecto como 0
  enseñaría que un pórfido conocido es fondo.
- 17 features: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, B11/B12, B4/B2,
  B11/B8A, elevación, pendiente, curvatura y rugosidad.
- Cada ventana: `data/regional/ventanas/<id>.npz` (imagen) y `<id>_lab.npz`
  (máscara minera y etiqueta).

### i) a k) Métrica, evaluación y escalera

- Captura con `validation/capture.py::capture_rate` (ya existía), top 10 %,
  puntos a píxel con `floor` (`Ventana.a_pixel`). Área evaluada = píxeles de la
  ventana sin mina, nube ni NaN. Un sitio que cae sobre la máscara minera queda
  como "inválido" y no entra al denominador (se reporta `n_invalidos`).
- Dejar un grupo fuera sobre los 23 grupos entrenables; submuestreo 10:1 de
  ceros contra unos; por ventana se toman hasta 3000 unos y 30000 ceros.
- Modelos: azar, b11_b12 (índice solo, sin entrenar), logística
  (`LogisticDetector`, C = 1) y XGBoost (`XGBoostDetector`, profundidad 4).
  Hiperparámetros fijos, sin ajuste (SUPUESTO: profundidad 4 en vez de 6 para
  frenar el sobreajuste, decidido antes de ver resultados).

### Tests de la Fase 1

- `tests/test_regional_base.py` (27), `tests/test_regional_evaluacion.py` (7),
  `tests/test_regional_dl.py` (11): todos pasan (VERIFICADO, salida de pytest).

### Primera escalera (muestra chica, 68 ventanas) · 01:19 – 01:25

Corrió de punta a punta en ~6 min (~13 s por grupo). Cifras VERIFICADAS en
`outputs/regional/escalera_v1_68ventanas.csv` (copia de la primera
`escalera.csv`): 23 grupos entrenables, **18 sitios evaluables y 13 inválidos**.

| modelo | capturados / evaluados | captura | AUC de píxeles medio |
|---|---|---|---|
| azar | 3 / 18 | 0,17 | 0,50 |
| b11_b12 | 3 / 18 | 0,17 | 0,54 |
| logística | 2 / 18 | 0,11 | 0,58 |
| XGBoost | 3 / 18 | 0,17 | 0,64 |

- El azar teórico es 0,10; que el azar empírico dé 3/18 muestra cuánto ruido
  hay con 18 puntos (INFERIDO).
- Por qué hay tantos inválidos (VERIFICADO, revisión píxel a píxel de los 40
  sitios): 11 sitios caen sobre la máscara minera (rajos como Escondida,
  Collahuasi, El Abra), 2 bajo nube y **4 quedaban fuera de su ventana** porque
  los grupos de Chuquicamata y Collahuasi miden más de 20 km.

### Ampliación (01:26 en adelante)

- Ventanas extra centradas en los sitios que quedaban fuera (7 nuevas, grupos 8,
  18 y 21) y 40 ventanas de fondo más: **115 ventanas** en total. Cada sitio
  tiene una sola ventana "propia" donde se evalúa (columna `sitios` de
  `data/regional/plan_ventanas.csv`), para no contarlo dos veces. Las 68
  ventanas previas quedan idénticas (VERIFICADO: mismas coordenadas en el plan
  nuevo y en `plan_ventanas_v1.csv`).

### Escalera de la Fase 1 con 115 ventanas · cierre de la Fase 1 (01:49)

- Descarga de las 47 ventanas nuevas: 01:26 – 01:43, sin ninguna saltada
  (VERIFICADO, `data/regional/log_imagenes3.txt`). Etiquetado de las 115: 115
  ventanas (35 de grupo, 80 de fondo), 6 con más de la mitad inválida (g008_1,
  g009_0, f004, f032, f053, f055). 390 952 píxeles positivos y 44,7 millones
  negativos (VERIFICADO, `data/regional/resumen_etiquetas.csv`).
- Disco usado por `data/regional/`: 5,5 GB (VERIFICADO, `du -sh`). Muy por debajo
  del tope de 50 GB.
- Escalera de dejar un grupo fuera, 23 grupos, cifras VERIFICADAS en
  `outputs/regional/escalera.csv`:

| modelo | capturados / evaluados | captura | lift | AUC de píxeles medio |
|---|---|---|---|---|
| azar | 3 / 19 | 0,16 | 1,6 | 0,50 |
| b11_b12 | 3 / 19 | 0,16 | 1,6 | 0,53 |
| logística | 2 / 19 | 0,11 | 1,1 | 0,54 |
| XGBoost | 4 / 19 | 0,21 | 2,1 | 0,62 |

- 16 sitios inválidos de 35 entrenables (máscara minera o nube). INFERIDO: con
  19 puntos, 1 sitio más o menos mueve la captura en 0,05, así que la diferencia
  entre XGBoost (4) y el azar (3) es un solo yacimiento y no es concluyente.
  El AUC de píxeles es más estable y sí ordena XGBoost > logística ≈ b11_b12 >
  azar.
- Duración de la Fase 1: 00:45 – 01:49 (~1 h). Meta 01:30: pasada por ~20 min,
  por la caída de Overpass y el arreglo de las ventanas en bordes de tile.

## Fase 2 · Preparar deep learning (01:00 – 01:30, en paralelo a las descargas)

Código: `src/mineralmap/regional/dl.py`, `scripts/regional_dl.py`,
`configs/dl_unet.yaml`; tests `tests/test_regional_dl.py` (11, pasan).

- **5 folds por grupo** (`folds_por_grupo`, semilla 42). La clave de fold es el
  grupo; cada ventana de fondo es su propia clave, así el fondo también se
  reparte. Ninguna ventana de un mismo grupo queda partida entre entrenamiento y
  validación (test `test_folds_no_parten_grupos_y_usan_los_5`).
- **Todos los modelos se evalúan con los mismos 5 folds** (clásicos y redes),
  para que la escalera completa sea comparable. La escalera de dejar un grupo
  fuera de la Fase 1 queda aparte (`escalera.csv`). SUPUESTO: entrenar una red
  por cada uno de los 23 grupos no cabía en la noche.
- **Parada temprana sin mirar la validación**: dentro del entrenamiento de cada
  fold se aparta ~15 % de las claves (al menos 2 grupos) para la parada
  temprana. La validación del fold solo se usa para medir.
- **Normalización** con media y desviación de los píxeles válidos de las
  ventanas de entrenamiento del fold (`estadisticas`; test
  `test_estadisticas_solo_con_las_ventanas_dadas_e_ignoran_255`).
- **Pesos por clase** inversos a la frecuencia (`pesos_clase`) y pérdida BCE que
  ignora los 255 (`perdida_enmascarada`; test `test_perdida_ignora_255`).
- **Exclusión espacial**: en las ventanas de entrenamiento, los píxeles a menos de
  10 km de un sitio de validación o de prueba final pasan a 255.
- **Parches**: la mitad de los parches se centra cerca de un positivo (con
  corrimiento aleatorio de hasta un cuarto de parche) y la otra mitad al azar;
  aumentación con rotaciones de 90° y espejo.
- **RAM**: las ventanas se copian una vez a float16 en `data/regional/cache_dl/`
  y se leen con `memmap`, porque la máquina tenía ~1 GB de RAM libre.
- Solo Sentinel-2 + DEM (17 canales). EMIT, EnMAP y ASTER quedan fuera.

## Fase 3 · Redes (01:49 en adelante)

Cadena `data/regional/cadena.sh`: escalera de dejar un grupo fuera → clásicos
con 5 folds → CNN 1D → SmallUNet → resumen.

- **Clásicos con 5 folds** (01:49 – 01:52): 110 ventanas entrenables, 103 claves
  de fold, entre 0,49 y 0,75 millones de píxeles de entrenamiento por fold tras
  el 10:1 (VERIFICADO, `outputs/regional/log_clasicos.txt`).
- **CNN 1D espectral** (01:52 – 01:54, ~10 s por fold en la GPU): tres
  convoluciones 1D sobre las 10 bandas ordenadas por longitud de onda, más las 7
  features restantes en la capa densa; Adam lr 1e-3, lote 4096, hasta 40
  épocas, paciencia 6. **En los 5 folds la mejor época fue la 0** y después la
  pérdida de parada temprana solo sube (fold 0: entrenamiento 0,60 → 0,31,
  parada 0,91 → 1,86; VERIFICADO, `outputs/regional/curvas_cnn1d.csv`).
  INFERIDO: la red memoriza rasgos de los grupos de entrenamiento que no se
  transfieren a grupos nuevos. Es el mismo síntoma del proyecto original
  (CV 0,92 contra 0,39 en la prueba final). No lo "arreglé" ajustando la red
  contra la validación, para no elegir con ella.
- **SmallUNet**: con GPU se usa el bloque `gpu` de `configs/dl_unet.yaml`
  (lote 64, 4 niveles, base 16, parches de 128, 2048 parches por época, lr 1e-3,
  hasta 40 épocas, paciencia 6, tope de 18 min por fold, AMP). Prueba de memoria:
  pico de 0,93 GB con lote 64 y 0,12 s por iteración en caliente (VERIFICADO,
  prueba en consola), así que **el lote de 64 cabe** en la RTX 3050 de 4 GB y no
  hubo que bajarlo.
- **SmallUNet v1 detenida (01:58)**: en el fold 0 las pérdidas fueron enormes y
  ruidosas (parada temprana entre 24 y 44, mejor época 0; VERIFICADO,
  `outputs/regional/log_unet_v1_detenido.txt`). Causa: **doble compensación de
  clases**. La mitad de los parches se centra en positivos y además los pesos se
  calculaban con la frecuencia de positivos de las ventanas completas (~1 %), así
  que cada positivo pesaba ~50 veces más sobre un lote que ya tenía muchos
  positivos. **Decisión**: los pesos se calculan con la distribución de 2048
  parches muestreados igual que en el entrenamiento (`pesos_clase_parches`, test
  `test_pesos_parches_usan_la_distribucion_muestreada`). La decidí mirando solo
  la pérdida del 15 % de parada temprana (que sale de los grupos de
  entrenamiento), **antes de ver ninguna captura de validación** de la U-Net, y
  la v2 queda como la oficial sea cual sea su resultado. La v1 no se evaluó.

## Fase 4 · Prithvi-EO-2.0 · NO SE INTENTÓ

- Condición del plan: GPU con 12 GB o más y Fase 3 terminada antes de las 04:30.
  La GPU tiene **4 GB** (RTX 3050 Laptop; VERIFICADO, `nvidia-smi`), así que no
  se cumple aunque haya tiempo. No se instaló terratorch ni se bajaron pesos.

## Calidad de código (02:05)

- black, isort y `ruff --fix` aplicados **solo** a los archivos nuevos de esta
  noche. Los 49 tests regionales pasan después del formateo (VERIFICADO, salida
  de pytest). Quedan 12 avisos de ruff sin arreglar (7 nombres de variable `l`,
  3 líneas largas, 2 lambdas asignadas): pendiente menor.
- No corrí `pre-commit run --all-files` porque reformatearía archivos que no son
  míos de esta noche.

### Cierre de la Fase 3 (02:10)

- SmallUNet v2, 5 folds, 01:59 – 02:10 (~2 a 3 min por fold, lejos del tope de
  90 min). Mejores épocas: 7, 2, 2, 1, 1. Pesos por fold ~0,72 para negativos y
  ~1,6 para positivos (VERIFICADO, `outputs/regional/log_unet.txt`).
- Criterio de sobreajuste: (1) captura en una muestra de ventanas de
  entrenamiento menos captura en validación > 0,30, o (2) solo en redes, en 3 o
  más folds la pérdida de parada temprana termina ≥ 30 % sobre su mínimo
  mientras la de entrenamiento baja. El segundo lo agregué después de ver que
  las curvas lo mostraban y el primero no (con 15 a 20 sitios la captura en
  entrenamiento es poco sensible). Es un cambio de reporte, no de modelo.
- Nota: la "captura en entrenamiento" de las redes usa 15 sitios y la de los
  clásicos 20, porque en las redes se excluyen los grupos de parada temprana.

Escalera completa, copiada de `outputs/regional/tablas_informe.md` (generado
desde `outputs/regional/escalera_completa.csv`; VERIFICADO):

Fuente: `outputs/regional/escalera_completa.csv`.

| Modelo | Capturados / evaluados | Captura | Lift | Rango entre folds | AUC píxeles | Captura en entrenamiento | Sobreajuste |
|---|---|---|---|---|---|---|---|
| Azar | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,50 | — | — |
| Índice B11/B12 | 3/19 | 0,16 | 1,58 | 0,00 a 0,25 | 0,53 | — | — |
| Logística | 2/19 | 0,11 | 1,05 | 0,00 a 0,50 | 0,52 | 4/20 (0,20) | no |
| XGBoost | 4/19 | 0,21 | 2,11 | 0,00 a 0,33 | 0,63 | 18/20 (0,90) | sí |
| CNN 1D espectral | 1/19 | 0,05 | 0,53 | 0,00 a 0,25 | 0,50 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |
| SmallUNet | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,53 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |

- **Las redes no le ganan a XGBoost**: CNN 1D y SmallUNet capturan 1 de 19,
  igual que el azar de esta corrida, y su AUC de píxeles es 0,50 y 0,53.
  XGBoost captura 4 de 19 (0,21) con AUC 0,63, pero en sus propias ventanas de
  entrenamiento captura 18 de 20: memoriza.
- INFERIDO: con 19 sitios evaluables, la diferencia entre 4/19 y 1/19 son 3
  yacimientos. El rango entre folds (0 a 0,33 en XGBoost) muestra que el
  resultado depende mucho de qué grupos caen en cada fold.
- Duración de la Fase 3: 01:49 – 02:12 (~25 min).

**Decisión de horario (SUPUESTO)**: la Fase 4 no aplica y no queda nada que
entrenar que cambie la elección, así que paso a la Fase 5 a las ~02:15 en vez de
esperar a las 07:00. La regla de las 07:00 es un tope para dejar de entrenar, no
una hora de inicio.

## Fase 5 · Resultados para la presentación (02:11 – 02:20)

- Mejor modelo elegido **solo** con `outputs/regional/escalera_completa.csv`
  (regla `elegir_mejor`: mayor captura, empate por AUC, sin azar): **XGBoost**.
- Prueba final corrida **una vez** a las 02:12:39 con XGBoost reentrenado en
  las 110 ventanas entrenables (782 617 píxeles tras el 10:1). Candado escrito en
  `outputs/regional/prueba_final.lock` (VERIFICADO, contenido del archivo). El
  candado no se versiona (`.gitignore` solo deja pasar `.csv`); si se borra
  `data/`/`outputs/`, el script podría volver a correrse: no hacerlo.
- Resultado VERIFICADO (`outputs/regional/prueba_final.csv` y
  `prueba_final_por_ventana.csv`):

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

**Frase para la presentación** (VERIFICADO, misma fuente): *el mejor modelo
encontró 1 de 5 yacimientos escondidos dentro del 10 % del área, contra 1 de 10
del azar.* Las redes no le ganaron a XGBoost.

- Los 5 sitios de prueba final son prospectos sin explotar ("Occurrence"), por la
  preferencia del split (VERIFICADO, `outputs/regional/sitios.csv`).
- INFERIDO: 1 de 5 contra 0,5 de 5 esperado al azar no es una diferencia
  significativa. El resultado no permite afirmar que el modelo detecta pórfidos.
- Hallazgo al hacer las figuras (INFERIDO de `ejemplo_ventana.png`): el mapa de
  puntaje de Maní muestra arcos y bordes rectos que coinciden con los cortes del
  mosaico de escenas. El modelo responde a diferencias de fecha y radiometría.

### Informe

`docs/es/resultados_regional.md`, con las tablas insertadas por script desde
`outputs/regional/tablas_informe.md` (generado por `scripts/regional_informe.py`
desde los CSV), así ninguna cifra de tabla se escribió a mano. Las cifras de la
prosa las cotejé una por una contra esos CSV; una frase que daba una distancia
("a menos de 2 km") sacada solo de mirar la figura la cambié por una descripción
sin número. Se pasó el chequeo de estilo de la guía `humanizador-chileno`
(0 rayas, 0 signos menos tipográficos, 1 punto y coma).

No se marca como "preliminar, N de M ventanas" porque se pasó de la muestra
chica (40 + 40) a 115 ventanas (35 de grupo y 80 de fondo). Igual, el informe
deja claro que solo hay 19 sitios evaluables en validación y 5 en la prueba final.

## Tabla final (escalera completa, 5 folds por grupo)

Copiada de `outputs/regional/tablas_informe.md`, generado desde
`outputs/regional/escalera_completa.csv` (VERIFICADO):

| Modelo | Capturados / evaluados | Captura | Lift | Rango entre folds | AUC píxeles | Captura en entrenamiento | Sobreajuste |
|---|---|---|---|---|---|---|---|
| Azar | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,50 | n/a | n/a |
| Índice B11/B12 | 3/19 | 0,16 | 1,58 | 0,00 a 0,25 | 0,53 | n/a | n/a |
| Logística | 2/19 | 0,11 | 1,05 | 0,00 a 0,50 | 0,52 | 4/20 (0,20) | no |
| XGBoost | 4/19 | 0,21 | 2,11 | 0,00 a 0,33 | 0,63 | 18/20 (0,90) | sí |
| CNN 1D espectral | 1/19 | 0,05 | 0,53 | 0,00 a 0,25 | 0,50 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |
| SmallUNet | 1/19 | 0,05 | 0,53 | 0,00 a 0,17 | 0,53 | 4/15 (0,27) | sí (curvas: 5 de 5 folds) |

Prueba final: XGBoost 1/5, azar 0/5 (VERIFICADO, `outputs/regional/prueba_final.csv`).

## Figuras (`outputs/figures/presentacion/`)

- `mapa_yacimientos.png`: 40 sitios, 28 grupos, 5 escondidos y las ventanas.
- `ejemplo_ventana.png`: Maní (prueba final, capturado): RGB, etiqueta con
  anillo y máscara, y puntaje de XGBoost.
- `ejemplo_ventana_fallo.png`: La Planada (prueba final, no capturado).
- `escalera.png`: los seis modelos con la línea del azar y el rango entre folds.
- `curva_entrenamiento_unet.png`: pérdidas de la SmallUNet v2 en los 5 folds.
- `revision_mascara_minera_1.png`, `_2.png`, `_3.png`: g008_0, g013_0, g021_0.
- `emit_vs_s2.png`: logística y XGBoost con y sin EMIT en las 73 ventanas con EMIT.

## Verificación final

- `pytest -q` (cierre de la Fase 5): **332 passed, 1 skipped** (VERIFICADO, salida de pytest a las
  02:16). Antes de esta noche eran 283 passed; los 49 nuevos son los regionales.
- Disco: `data/regional/` 6,2 GB, `outputs/regional/` 39 MB (casi todo pesos
  `.pt` ignorados). Lo que entraría a git suma ~8 MB (figuras y CSV).
- No ejecuté `git commit`, `push` ni `merge`, ni toqué `.git/config`.
  `historial.txt` (sin seguimiento desde antes) quedó intacto y fuera del commit.
- No corrí `run_pipeline.py`, así que `outputs/figures/kaolinite_sam_angle.png`
  no cambió.

## Pendiente

1. Bajar a mano la base Hammarstrom 2022 desde ScienceBase (el navegador pide
   verificación anti-bots) y rehacer el split: más sitios darían una evaluación
   con algo de poder estadístico. Ojo: cambiar la base cambia los grupos y la
   prueba final ya usada deja de ser comparable.
2. Corregir las costuras del mosaico (normalizar por escena o usar compuestos
   multitemporales) antes de volver a entrenar.
3. Los 12 avisos menores de ruff en los archivos nuevos.
4. EMIT: probar la máscara de nubes (no venía en los enlaces de la v002) y el
   espectro completo en vez de 4 profundidades de banda. ASTER y EnMAP siguen
   pendientes, igual que Prithvi (necesita GPU ≥ 12 GB).
7. Los 29,8 GB de granulos EMIT en `data/regional/emit/granulos/` se pueden
   borrar si hace falta espacio: las features ya quedaron en `<id>_emit.npz`.
5. Sacar de la máscara minera solo los rajos y dejar los botaderos como 255
   aparte, para evaluar los 11 sitios que hoy caen sobre minas.
6. `scripts/regional_dl_final.py` (reentrenar una red para la prueba final) no
   se usó porque ganó XGBoost; no está probado.

## Comandos git para Camila

Revisar primero con `git status` y `git diff .gitignore`. Luego:

```
git add .gitignore BITACORA_SPACE_MINERAL.md configs/dl_unet.yaml configs/regional_split.yaml docs/es/resultados_regional.md outputs/figures/presentacion outputs/regional scripts/regional_construir.py scripts/regional_dl.py scripts/regional_dl_final.py scripts/regional_emit.py scripts/regional_emit_comparar.py scripts/regional_escalera.py scripts/regional_figuras.py scripts/regional_informe.py scripts/regional_prueba_final.py src/mineralmap/regional tests/test_regional_base.py tests/test_regional_dl.py tests/test_regional_emit.py tests/test_regional_evaluacion.py
git commit -m "feat(regional): escalera, prueba final y EMIT"
```

(El mensaje tiene 45 caracteres.)

## Fase EMIT (pedido nuevo, 02:34 en adelante)

Camila avisó que tiene cuenta NASA Earthdata en `~/.netrc` y pidió una fase
EMIT antes de Prithvi. La escalera con Sentinel-2 ya estaba terminada, así que
no hubo nada que frenar.

### 1. Lo que ya había en el repo (reutilizado)

- Granulo `EMIT_*_002_20240716T190259` (L2A RFL, RFLUNCERT, L2B MIN, MINUNCERT)
  en `data/raw/emit/`, que cubre Cerro Colorado. Lo uso tal cual, sin
  volver a bajarlo.
- Código: `mineralmap.io.emit` (lectura netCDF, GLT, reflectancia por trozos) y
  `mineralmap.spectral.emit_scores` (puntaje por mineral de L2B).
- Listas de la biblioteca L2B para los 7 minerales pedidos (caolinita,
  montmorillonita, sericita, goethita, hematita, clorita y calcita) con su grupo
  de absorción: `configs/pistas_cerro_colorado.yaml`. Las reutilizo sin cambios.
- `outputs/metrics/parte2/` no existe en el repo.

### 2. Búsqueda y elección de granulos

- earthaccess 0.x instalado con pip; `earthaccess.login(strategy="netrc")`
  autenticó (no leí ni imprimí el contenido de `.netrc`).
- Búsqueda en toda la región: 3316 granulos EMITL2ARFL y 3292 EMITL2BMIN (todas
  las versiones). Uso solo la **versión 002** (la vigente, igual que el repo).
- Por ventana entrenable (las de prueba final se excluyen: la prueba ya se
  usó), candidatos con L2A RFL y L2B MIN del mismo paso, ≥ 50 % de cobertura de
  la ventana y ≤ 30 % de nubes. Elección voraz: en cada paso el granulo que cubre
  más ventanas nuevas (una de grupo vale 3, una de fondo 1), con el granulo local
  primero (gratis), hasta 30 GB a ~1,95 GB por granulo. SUPUESTO: el pedido decía
  "la de menos nubes" por ventana; con 30 GB eso no alcanzaba para cubrir las
  ventanas, así que prioricé cobertura y dejé el tope de nubes en 30 %. Las
  elegidas quedaron entre 0 % y 11 % de nubes.
- Resultado (VERIFICADO, `data/regional/emit/plan_emit.csv`): **16 granulos,
  73 ventanas con EMIT: 30 de grupo (los 23 grupos entrenables) y 43 de fondo.**
- La versión 002 no trae el archivo MASK entre los enlaces de descarga, así que
  no hay máscara de nubes de EMIT. SUPUESTO: alcanza con granulos de ≤ 11 % de
  nubes y con que la reflectancia inválida ya viene como relleno (-9999 → NaN).
  No se bajan los archivos UNCERT.

### 3. Descarga

- `scripts/regional_emit.py descargar`: 2 hilos con tope de 6 MB/s cada uno,
  escritura a `.part` y renombre al final; tope total 30 GB.
- **Falla**: la primera corrida no reconocía el granulo local (comparaba el
  nombre con `.nc`) y empezó a bajarlo de nuevo. La detuve a ~275 MB, corregí el
  chequeo y borré solo los duplicados que había bajado yo esa misma noche
  (un `.part` y un L2B MIN repetido).

### 4. Grilla y features

- Profundidad de banda = 1 − R(centro) / continuo lineal entre hombros, en la
  geometría del sensor; luego GLT y reproyección bilineal a la grilla de 30 m de
  cada ventana. Rasgos: AlOH 2200 (hombros 2120 y 2250, como pidió Camila),
  caolinita 2165 (mismos hombros), MgOH 2330 (hombros 2250 y 2380) y Fe³⁺ 900
  (hombros 760 y 1050). SUPUESTO: los hombros de los últimos tres los fijé yo.
- Más los 7 minerales de L2B, reproyectados con vecino más cercano (puntaje
  categórico, igual que en el código existente). 11 features EMIT en total.
- En el granulo local las bandas elegidas fueron 2197, 2123, 2249, 2167, 2330,
  2382, 902, 760 y 1051 nm, todas marcadas como buenas (VERIFICADO, consola).
  En g023_0 (Cerro Colorado) AlOH 2200 va de −0,008 a 0,177 entre los
  percentiles 1 y 99 (VERIFICADO, consola): valores plausibles.
- Tests: `tests/test_regional_emit.py` (7, pasan).
- La grilla corrió en un bucle mientras bajaban los granulos (~22 s por granulo).
  73 ventanas con `<id>_emit.npz` (VERIFICADO, conteo de archivos). En las 30 de
  grupo, EMIT cubre en promedio el 80 % de la ventana (mínimo 10 %, mediana
  88 %; VERIFICADO, `outputs/regional/emit_comparacion_por_ventana.csv`).

### 3 bis. Descarga terminada

- 02:40 – 03:22: 15 RFL + 15 L2B MIN, **29,8 GB** nuevos, sin fallos ni
  saltados (VERIFICADO, `data/regional/emit/log_descarga2.txt`). El granulo de
  Cerro Colorado se reutilizó desde `data/raw/emit/`.
- Disco total de `data/regional/`: 36 GB (VERIFICADO, `du -sh`), bajo el tope
  de 50 GB.

### 5. Comparación con y sin EMIT (03:23 – 03:27)

`scripts/regional_emit_comparar.py`: mismos 5 folds por grupo que la escalera
(reutiliza `preparar()` de `regional_dl.py`), solo ventanas con EMIT, y el
mismo conjunto de píxeles para las dos variantes (donde las 17 features de
Sentinel-2 + DEM y las 11 de EMIT son finitas), al entrenar y al evaluar.
Hiperparámetros iguales a la escalera (C = 1; profundidad 4).

Copiado de `outputs/regional/tablas_informe.md`, generado desde
`outputs/regional/emit_comparacion.csv` (VERIFICADO):

Fuente: `outputs/regional/emit_comparacion.csv`. Ventanas con EMIT: 73 (30 de grupo).

| Modelo | Capturados / evaluados | Captura | Lift | AUC píxeles |
|---|---|---|---|---|
| Azar | 2/19 | 0,11 | 1,05 | 0,50 |
| Logística, Sentinel-2 + DEM | 1/19 | 0,05 | 0,53 | 0,50 |
| Logística, Sentinel-2 + DEM + EMIT | 2/19 | 0,11 | 1,05 | 0,52 |
| XGBoost, Sentinel-2 + DEM | 6/19 | 0,32 | 3,16 | 0,62 |
| XGBoost, Sentinel-2 + DEM + EMIT | 4/19 | 0,21 | 2,11 | 0,60 |

- Hay 73 ventanas con EMIT (≥ 8), así que se presenta como resultado general de
  esas ventanas y no como caso de estudio. Igual son los mismos 19 sitios
  evaluables de siempre.
- **EMIT no mejora**: XGBoost baja de 6/19 a 4/19 (los dos sitios que pierde
  son g007_0 y g014_0; VERIFICADO, CSV por ventana) y su AUC va de 0,62 a 0,60.
  La logística sube de 1/19 a 2/19 (AUC 0,50 → 0,52). INFERIDO: son
  diferencias de 1 o 2 yacimientos, dentro del ruido.
- INFERIDO: XGBoost solo con Sentinel-2 captura 6/19 aquí y 4/19 en la escalera
  completa. El cambio viene de tener 43 ventanas de fondo en vez de 80 y de
  evaluar solo donde hay EMIT. Es otra muestra de lo inestable de la captura con
  19 puntos.
- Figura: `outputs/figures/presentacion/emit_vs_s2.png`. Informe: sección
  "Sentinel-2 con y sin EMIT" de `docs/es/resultados_regional.md`.
- Duración de la fase EMIT: 02:34 – 03:30 (~1 h), casi todo descarga.
- Verificación: `pytest -q` → **339 passed, 1 skipped** (VERIFICADO, 03:29).
