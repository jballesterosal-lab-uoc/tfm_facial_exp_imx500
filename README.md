# Cuantización para reconocimiento de emociones en IMX500

Código y resultados del Trabajo Final de Máster «Cuantización para reconocimiento de emociones en IMX500» (Máster Universitario en Ingeniería Informática, UOC). Se comparan dos clasificadores de expresiones faciales de ABAW 8th (MobileNetV2 y EfficientFace), su cuantización posterior al entrenamiento (PTQ) con MCT y su ejecución en el sensor Sony IMX500 de la Raspberry Pi AI Camera.

La estructura reproduce la carpeta de trabajo, así que las rutas relativas entre carpetas funcionan sin cambios.

| Carpeta | Contenido |
|---|---|
| [`tfm_facial_imx500/`](tfm_facial_imx500/README.md) | Inventario y particiones de ABAW 8th, línea base MobileNetV2, prueba de conversión y cadena de PTQ y de evaluación en el sensor (`cuantizacion/`) |
| [`efficientface_abaw8/`](efficientface_abaw8/README.md) | EfficientFace adaptado, réplicas con cinco semillas, comparación entre modelos, PTQ de los dos modelos y scripts del sensor (`pc_sensor.sh`, `pi_sensor.sh`) |
| `efficientface_abaw8/sensor_pi/` | Modelos compilados (`packerOut.zip`) y referencias del subconjunto de inyección; resultados obtenidos en el IMX500 |

## Datos

El repositorio no contiene imágenes de Aff-Wild2 ni de ABAW 8th, ni los tensores de inyección (recortes de caras). Solo contiene identificadores de vídeo y fotograma, etiquetas, métricas y salidas de los modelos. Para reproducir los experimentos hace falta obtener ABAW 8th por los cauces del reto.

## Código de terceros

`efficientface_abaw8/modelo_efficientface.py` deriva del código de EfficientFace de sus autores (licencia MIT). El aviso de copyright está en `efficientface_abaw8/LICENSE_EfficientFace.txt`.
