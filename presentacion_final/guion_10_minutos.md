# Guion de la sumativa · Space Mineral

Corte del 27 de noviembre de 2026. Trece láminas en 10:00 minutos, unas 140 palabras por minuto. El reparto es una propuesta (Camila abre y cierra con lo técnico, Carlos lleva la gestión) y se ajusta en el ensayo cronometrado.

| N° | Lámina | Habla | Tiempo | Acumulado |
|---|---|---|---|---|
| 1 | Portada | Camila | 0:20 | 0:20 |
| 2 | Problema y usuario | Camila | 0:45 | 1:05 |
| 3 | Qué ve un satélite | Camila | 0:45 | 1:50 |
| 4 | Objetivos y alcance | Camila | 0:45 | 2:35 |
| 5 | Cómo organizamos el trabajo | Carlos | 0:45 | 3:20 |
| 6 | Estructura del trabajo (WBS) | Carlos | 0:40 | 4:00 |
| 7 | Ítems, priorización y backlog | Carlos | 1:00 | 5:00 |
| 8 | Un ítem verificable · SM-39 | Carlos | 0:50 | 5:50 |
| 9 | Riesgos principales | Carlos | 0:40 | 6:30 |
| 10 | Estado de avance del proyecto | Carlos | 0:50 | 7:20 |
| 11 | Avance estimado y avance real | Carlos | 0:50 | 8:10 |
| 12 | Evidencia y validación | Camila | 1:00 | 9:10 |
| 13 | Próximos pasos y decisiones | Camila | 0:50 | 10:00 |

## 1. Portada · Camila · 0:20

Buenos días, somos Camila Hernández y Carlos Peña y presentamos el avance de Space Mineral, con corte al 27 de noviembre, al cierre del Sprint 3. En diez minutos vamos a mostrar cómo planificamos el trabajo y qué evidencia tenemos hasta ahora.

## 2. Problema y usuario · Camila · 0:45

Nuestro usuario es el geólogo de exploración de una minera junior, que tiene que decidir qué zonas del norte de Chile visita primero. La pregunta que guía el proyecto es si se puede detectar dónde hay yacimientos de cobre usando imágenes satelitales e inteligencia artificial. Como el satélite no ve el cobre enterrado, buscamos la huella que el yacimiento deja en la roca de la superficie. Hasta mediados de noviembre trabajábamos con una sola imagen de Cerro Colorado, y el modelo terminó aprendiendo el tipo de roca en vez de la alteración, de modo que falló en la prueba final. Por eso el cambio fue pasar a toda la región y probarlo con yacimientos escondidos.

## 3. Qué ve un satélite · Camila · 0:45

Para entender los datos basta pensar en Sentinel-2 como una cámara en órbita que capta colores que el ojo no ve, como el infrarrojo. El gráfico compara cuánta luz devuelve una roca alterada, con caolinita, frente a una roca sin alterar, con cuarzo. En los colores visibles se parecen bastante, pero en el infrarrojo corto 2 la roca alterada cae de golpe, porque sus arcillas absorben esa luz. Esa caída es la huella que el modelo aprende a buscar en cada cuadro de 30 metros. EMIT, un sensor de la NASA, capta 285 colores, aunque solo cubre algunas franjas del norte.

## 4. Objetivos y alcance · Camila · 0:45

El objetivo general es medir si el modelo encuentra yacimientos escondidos y entregar ese resultado dentro de una app. El primer objetivo mide cuántos yacimientos escondidos caen en el 10 % del área que el modelo marca, el segundo entrega una app que recibe una zona y devuelve un mapa con un informe PDF, y el tercero compara modelos clásicos con redes neuronales, con y sin EMIT. Dentro del alcance está el norte de Chile entre los 18 y los 28 grados sur. Quedan fuera las leyes, las reservas, el trabajo en terreno y las entrevistas a geólogos. Aceptamos el resultado si le gana al azar en grupos escondidos que se abren una sola vez.

## 5. Cómo organizamos el trabajo · Carlos · 0:45

Desde el 16 de noviembre trabajamos con Scrum en sprints de dos semanas. Las fases anteriores las reconstruimos con el historial de commits y las marcamos así, dado que no teníamos un registro de tareas. Hubo 45 commits en la primera fase, 18 en la segunda y ninguno en octubre, cuando se perdió trabajo local al formatear un computador. El 22 de noviembre replanificamos y el Sprint 4 cierra con la demo del 3 de diciembre y las entregas del 9, 10 y 16. Camila lleva datos, código y modelos, mientras yo llevo la gestión, cada uno con 6 horas por semana y un máximo de 2 tareas en curso por persona.

## 6. Estructura del trabajo · Carlos · 0:40

La WBS tiene siete ramas y 56 paquetes de trabajo. Aquí se ven los niveles 2 y 3 con el responsable de cada rama, de gestión y datos hasta validación y entrega. Cada paquete del nivel 3 corresponde a uno o más ítems del backlog, así que lo que se ve en el tablero se puede rastrear hasta esta estructura. Tenemos además un diccionario con dos paquetes descritos en detalle, uno técnico con incertidumbre, que es la máscara de minas y las etiquetas, y otro de entrega, que es la demo sin internet.

## 7. Ítems, priorización y backlog · Carlos · 1:00

El backlog tiene 68 ítems, de los cuales 37 son Must, 11 Should, 7 Could y 5 Won't. Usamos MoSCoW para decidir qué entra en el semestre y WSJF para ordenar dentro de cada grupo, sumando valor, urgencia y reducción de riesgo y dividiendo por el tamaño en unidades de esfuerzo. Nuestra unidad de referencia es confirmar el internet del servidor, que vale 1. Cuando el puntaje y la dependencia chocan, gana la dependencia, y por eso la máscara minera, con WSJF 6, va antes que el dataset, con WSJF 12, ya que el dataset la necesita. Postergamos la app completa hasta tener el examen regional, EnMAP debido a que depende de un pedido externo y Prithvi, un modelo preentrenado, ya que necesita una GPU de 12 GB.

## 8. Un ítem verificable · Carlos · 0:50

Elegimos SM-39, el examen que deja afuera un grupo completo de yacimientos, pues de él depende la respuesta a la pregunta guía. Sus tres criterios salen de pruebas automáticas reales, por ejemplo que con un puntaje al azar la captura quede entre 0,06 y 0,14, o que ningún grupo escondido aparezca entre los de entrenamiento. A eso se suma la definición de listo para entrar al sprint y la definición de terminado, que es común a todos los ítems. Hoy SM-39 cumple su aceptación, pero sigue en revisión porque le falta el commit y mi revisión.

## 9. Riesgos principales · Carlos · 0:40

De los 13 riesgos que registramos mostramos los cuatro más importantes, cada uno con una señal que se puede medir. Que el modelo aprenda la mina está controlado con una máscara de rajos, botaderos y relaves. El sobreajuste sí se activó, igual que el trabajo técnico sin revisión, que hoy suma 21 ítems. El paro sigue abierto, puesto que todavía no sabemos la fecha oficial de esta presentación.

## 10. Estado de avance · Carlos · 0:50

No tenemos todavía el export de Jira, así que armamos el tablero a partir de los archivos del repositorio. Hay 4 ítems en curso, lo que respeta el límite de 2 por persona, pero hay 21 en revisión, por lo que el WIP total llega a 25. Esa acumulación viene de una corrida nocturna que avanzó muchos ítems técnicos de una vez sin subirlos. El throughput, contando solo lo terminado, fue de 3 ítems en la semana del 16 y de 1 en la del 23. Tenemos tres bloqueos, que son el paro, el servidor de la universidad aún sin entorno y la descarga bloqueada de la base de yacimientos de 2022.

## 11. Avance estimado y avance real · Carlos · 0:50

Sobre una base de 33 unidades de esfuerzo en el Sprint 3, al corte esperábamos tener cerca de 28 terminadas y tenemos 6, lo que equivale a un 18 % contra un 85 %. Sin embargo hay 13 unidades más que ya cumplen la aceptación y otras 28 adelantadas del Sprint 4 y del backlog, de manera que el atraso está en el cierre y no en la ejecución. En septiembre y octubre no hubo commits y tampoco registramos unidades, y lo decimos tal cual. Con el commit y la revisión del 28 y 29 de noviembre el sprint sube a 19 de 33. El Sprint 4 parte con 38 unidades contra una capacidad de 25, así que primero va la app y la demo.

## 12. Evidencia y validación · Camila · 1:00

En la prueba final escondimos, antes de entrenar, cinco grupos de prospectos sin explotar y los abrimos una sola vez, con un candado para que no se pueda repetir. A la izquierda se ve la imagen de Sentinel-2 sobre el prospecto Maní y a la derecha el puntaje del modelo, donde el contorno cian marca el 10 % del área con más puntaje. XGBoost encontró 1 de 5 yacimientos escondidos dentro del 10 % del área, contra 1 de cada 10 que se esperaría al azar. Las redes neuronales no le ganaron a XGBoost y agregar EMIT tampoco mejoró el resultado. Con solo cinco sitios no podemos afirmar todavía que el modelo detecte pórfidos, y eso es lo que vamos a reforzar.

## 13. Próximos pasos y decisiones · Camila · 0:50

Lo primero es cerrar la definición de terminado, con el commit y la revisión de los 21 ítems el 29 de noviembre. Luego Carlos importa el backlog a Jira para medir WIP y throughput reales, y yo avanzo con los mockups, el motor y la API para llegar a la demo del 3 de diciembre con una zona que funcione sin internet. Para las entregas finales quedan la presentación con demo y el informe técnico, cada uno con su evidencia. Le pedimos una decisión, que es saber si la demo puede mostrar la app en el navegador local en caso de que el instalador no quede listo. Muchas gracias.
