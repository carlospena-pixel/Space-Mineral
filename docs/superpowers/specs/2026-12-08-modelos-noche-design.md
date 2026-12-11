# Diseño · Prithvi y autoencoder por píxel en el servidor (cierre 11-dic)

Fecha 2026-12-08 · Aprobado por Camila en conversación.

## Intención
Sumar a la escalera regional dos modelos que esquivan el problema de tener solo 19 sitios evaluables, y ver si alguno supera a XGBoost (4/19). Los resultados entran al informe final del 11-dic.

- **Prithvi-EO-2.0** (NASA e IBM, pre-entrenado con imágenes HLS): ajuste fino con las ventanas Sentinel-2.
- **Autoencoder por píxel sobre el espectro completo de EMIT** (285 bandas, granulos L2A RFL, 73 ventanas con EMIT): aprende el píxel "normal" sin etiquetas y entrega un mapa 0 a 1 de anomalía (error de reconstrucción). Ese mapa funciona como máscara de zonas candidatas, que es como se interpretó la recomendación del profesor. Es la primera vez que el proyecto usa el espectro hiperespectral completo y no solo 11 indicadores. Respaldo si EMIT no queda listo: el mismo autoencoder con las 17 capas Sentinel-2 + DEM.

## Metas
- Una fila por modelo en la escalera, comparable con azar, logística y XGBoost.
- Correr de noche en el servidor UCN sin supervisión.

## No metas
- GAN, VAE y re-entrenar la U-Net (quedan en backlog como Could).
- Tocar la prueba final.

## Anti metas
- Un modelo que mejora solo porque vio los sitios ocultos.
- Perder la noche porque un script se cae.

## Restricciones
- Datos: `data/regional/ventanas/fNNN.npz` (cubo 17×672×672, nube, sin_dato, grupo, prueba_final) y `fNNN_lab.npz` (etiqueta, minero).
- Examen: los 5 pliegues de `outputs/regional/folds.json`, captura en el 10 % superior, mismo código de evaluación que `scripts/regional_dl.py` (`evaluar_ventanas`).
- Ventanas con `prueba_final=True` fuera de todo. No correr `scripts/regional_prueba_final.py`.
- Servidor compartido: una GPU por modelo (Prithvi GPU 1, autoencoder GPU 0), `tmux`, `nice -n 10`, revisar `nvidia-smi` antes.
- Si un modelo falla, el otro sigue y queda el error en su log.
- Claude Code no hace commit ni push; deja los comandos.

## Enfoques considerados
- A. Paquete con 4 modelos (AE, VAE, GAN, Prithvi) en una noche. Descartado por plazo y riesgo.
- B. Un modelo por noche. Descartado, no alcanzan las noches.
- **C. Prithvi + autoencoder en una noche (elegido)**: dos enfoques distintos frente a pocos datos (pre-entrenado y no supervisado), bajo riesgo.

## Reparto
- Carlos: código con su Claude Code, prueba local con 3 ventanas, descarga de EMIT en el servidor con su cuenta Earthdata, subida y lanzamiento.
- Camila: interfaz de la app y aprobación de resultados.

## Queda al constructor
Arquitectura exacta del autoencoder, recorte de las ventanas para Prithvi (tamaño de parche que pide el modelo), bandas equivalentes HLS, épocas y parada temprana.
