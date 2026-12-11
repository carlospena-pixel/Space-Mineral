# Ocho preguntas probables del profesor

Cada respuesta cabe en unos 30 segundos y la etiqueta indica de dónde sale la cifra.

## 1. ¿Cómo validaron el modelo?

Lo validamos en dos niveles, ya que para comparar modelos usamos 5 folds por grupo de yacimientos, donde ningún grupo queda partido entre entrenamiento y validación, y para la respuesta final reservamos 5 grupos que se evaluaron una sola vez con XGBoost reentrenado. La métrica es la captura, es decir qué fracción de los sitios escondidos cae en el 10 % del área con más puntaje, y el azar esperado es 0,10. (VERIFICADO, `docs/es/resultados_regional.md` y `outputs/regional/prueba_final.csv`.)

## 2. ¿Cómo evitan la fuga de información entre entrenamiento y prueba?

Los sitios a menos de 15 km se agrupan, y el grupo completo queda de un solo lado. Además, en entrenamiento se descartan los píxeles a menos de 10 km de cualquier sitio de validación o de prueba final, la normalización se calcula solo con las ventanas de entrenamiento de cada fold y la parada temprana de las redes usa un 15 % de grupos de entrenamiento, nunca el fold que se mide. La prueba final quedó con un candado en `outputs/regional/prueba_final.lock`. (VERIFICADO, bitácora, Fases 1 y 2.)

## 3. ¿Cómo se evita que el modelo aprenda la mina en vez de la alteración?

Con una máscara de 1004 geometrías mineras de OpenStreetMap (rajos, botaderos y relaves) con 150 m de margen, que se excluye del entrenamiento y de la evaluación. Un sitio que cae bajo la máscara no se cuenta como acierto ni como fallo, y por eso solo 19 de 35 sitios entrenables son evaluables. Los 5 sitios de la prueba final son prospectos sin explotar, así que ahí no hay mina que reconocer. (VERIFICADO, bitácora y `outputs/regional/sitios.csv`.)

## 4. ¿Por qué esas redes y no otras?

Probamos dos arquitecturas que miran cosas distintas, porque la CNN 1D revisa la forma del espectro de cada píxel, mientras que la SmallUNet mira el contexto espacial en parches de 128 píxeles. Ninguna le ganó a XGBoost (1 de 19 contra 4 de 19) y en los 5 folds la pérdida de validación subió desde las primeras épocas, lo que con 23 grupos indica memorización. Prithvi, el modelo preentrenado de NASA e IBM, quedó pendiente, ya que necesita 12 GB de GPU y la corrida se hizo en una de 4 GB. (VERIFICADO, `outputs/regional/escalera_completa.csv` y bitácora.)

## 5. ¿Ese resultado de 1 de 5 es significativo?

No lo es, dado que con 5 sitios uno más o uno menos mueve la captura en 0,20, y en validación cada sitio vale 0,05. El AUC de píxeles es más estable y ordena XGBoost por sobre la logística y el índice simple, pero la diferencia en captura con el índice B11/B12 es de un solo yacimiento. El siguiente paso es ampliar la base con la versión 2022 del USGS para tener más sitios. (VERIFICADO e INFERIDO, `docs/es/resultados_regional.md`, sección Limitaciones.)

## 6. ¿Por qué tienen 21 ítems en revisión si el límite de WIP es 2?

El límite de 2 aplica a las tareas en curso y se respetó, dado que hoy hay 4 en curso entre los dos. Lo que se acumuló fue la revisión, porque una corrida nocturna del 26 al 27 de noviembre cerró la aceptación de 16 ítems técnicos de una vez sin subirlos. Lo registramos como riesgo activado y la acción es hacer el commit y la revisión cruzada el 28 y 29 de noviembre. Como aprendizaje, conviene cerrar en lotes chicos. (INFERIDO de `git status` y de la bitácora.)

## 7. ¿Por qué el avance real es tan bajo frente al estimado?

Porque solo contamos lo que cumple la definición de terminado, que exige commit y revisión. Al corte hay 6 de 33 UE terminadas contra 28 esperadas por la línea ideal, pero otras 13 UE del sprint y 28 UE adelantadas ya cumplen la aceptación. Si sumáramos eso estaríamos inflando el avance. (VERIFICADO `backlog_jira.csv` para las UE, SUPUESTO para la línea ideal.)

## 8. ¿Qué pasó en septiembre y octubre?

El git log no tiene commits entre el 2 de septiembre y el 10 de noviembre. Parte del trabajo se hizo en local y no se subió, y se perdió al formatear un computador, mientras que el resto del tiempo se fue en el documento de alcance del proyecto. Por eso esas fases aparecen como reconstruidas, con intervalos y sin fechas exactas, y desde el 16 de noviembre el avance se registra por sprint. (VERIFICADO el git log, DECLARADO la explicación.)
