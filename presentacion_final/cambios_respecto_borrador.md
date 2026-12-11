# Cambios respecto del borrador de Carlos

Borrador de referencia `salida/presentacion_sumativa.pptx` (15 láminas, 27-nov). Ningún archivo original se modificó.

## Formato

1. Se pasó todo a la plantilla del profesor, con su portada, tipografías (Roboto Slab y Lato), colores, logos, pie de lámina y reloj por lámina. El borrador usaba un formato propio.
2. Quedaron 13 láminas en 10:00 minutos. La plantilla trae 10, así que se agregaron las tres que pediste además (qué ve un satélite, organización del trabajo y WBS) y la lámina de riesgos se armó sobre la de "Validación y aprendizaje" de la plantilla, porque las métricas del modelo van solo en la de evidencia.
3. Las dos láminas ocultas de la plantilla (guía de uso y referencias) se sacaron, porque eran instrucciones del profesor.
4. El problema, los objetivos y el alcance quedaron en dos láminas, igual que en la plantilla ("Problema y usuario" y "Objetivos y alcance").

## Contenido

5. Se quitó toda mención a "Charter V4", tal como pediste, y el objetivo de gestión (OE4) dejó de ser objetivo porque la gestión ya se muestra en las láminas 5 a 11.
6. Los recuadros PENDIENTE de figuras y cifras se reemplazaron por los resultados reales de tu corrida del 26 y 27-nov (mapa de Maní, prueba final 1 de 5, escalera y comparación con EMIT).
7. La tarjeta de criterios de SM-39 citaba un "detector espía" que no existe como prueba. Se cambió por tres pruebas que sí están en `tests/` y pasan.
8. El tablero ya no dice "PENDIENTE: export de Jira". Se reconstruyó desde los archivos con 4 ítems en curso, 21 en revisión y 4 terminados, y lo dice en el subtítulo.
9. El estimado vs real ahora tiene cifras (6 de 33 UE terminadas contra 27,9 esperadas) en vez de PENDIENTE, y la brecha de septiembre y octubre se corrigió al git log (del 2-sep al 10-nov, no del 29-ago al 11-nov).
10. Los riesgos bajaron de 5 a 4, como pediste, y ahora tienen una columna de estado. R2 (cobertura hiperespectral) salió y entró el sobreajuste, que ya se activó.
11. En el backlog se reemplazaron ítems de gestión por la cadena técnica que lleva a la respuesta (SM-14 a SM-43 y SM-45), con dependencias y sprint planificado, más una línea de postergaciones con su razón.

## Inconsistencias que se ajustaron hacia el diseño y los archivos de resultados

12. Roles. El diseño del 22-nov dice que Carlos hace el código y Camila la gestión, mientras que tu indicación y los archivos de Carlos dicen lo contrario. Se usó tu versión.
13. Base de yacimientos. El diseño pide Hammarstrom 2022 y la corrida usó la base USGS 2016 (Dicken y otros) porque ScienceBase bloqueó la descarga. La presentación cita la de 2016.
14. Servidor. El diseño supone el servidor UCN y la corrida fue en un notebook con GPU de 4 GB. SM-13 queda "Por hacer" (no bloqueado) y Prithvi pendiente de correr en el servidor.
15. Brecha sin commits. El diseño y el borrador decían 29-ago a 11-nov y el git log muestra commits el 29-ago y el 1-sep, así que se usa del 2-sep al 10-nov.
16. Ítems del Sprint 4 y del backlog que tu corrida ya cubrió (SM-19 a SM-22, SM-23, SM-30, SM-33, SM-34, SM-36, SM-39, SM-40, SM-41 y SM-43) figuraban "Por hacer" en el CSV de Carlos. En la presentación quedan "En revisión" y el CSV no se tocó.
