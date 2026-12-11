# Cuantización PTQ del clasificador EXPR (ABAW 8th) y evaluación en el IMX500

La guía paso a paso está en el documento «Guía: cuantización PTQ, despliegue en el IMX500 y prueba
en la cámara». Este README resume los archivos.

## Archivos

| Archivo | Dónde | Qué hace |
|---|---|---|
| `adaptador_datos.py` | PC | Llama a `load_data()` de `entrenar_fp32.py`, `temporal_subset()`/`video_group()` de `abaw.py` y `build_model()`/`eval_transform()`/`load_rgb()` de `modelo_facial.py` |
| `metricas_ptq.py` | PC | F1, concordancia y bootstrap por vídeo. **No** sustituye a `metricas.py` del proyecto |
| `cuantizar_variantes.py` | PC | 7 rutas de PTQ (o `mp_w<porcentaje>[_gptq]`) × semillas de calibración; exporta ONNX; evalúa |
| `comparar_variantes.py` | PC | Tablas, ΔF1 con IC 95 % y figura; elige la variante para el sensor con la validación |
| `preparar_subconjunto_sensor.py` | PC | Paquete de inyección (`test.json` + tensores) para `evaluar_test_sensor.py` |
| `comparar_sensor.py` | PC | Sensor frente a FP32, PTQ PyTorch y ONNX; repetibilidad |
| `evaluar_test_sensor.py` | Pi | Evaluador del piloto generalizado; `inject_and_wait` sin cambios (diff en `evaluar_test_sensor.diff`) |
| `prueba_en_vivo.py` | Pi | `dnn_ms` y salidas por segundo sin guardar imágenes |

## Rutas

| Variante | Método | Pesos |
|---|---|---|
| `ptq_mse` | PTQ, umbrales MSE (por defecto de MCT, z_threshold = 16 como en el piloto) | 8 bits |
| `ptq_minmax` | PTQ, umbrales min/max | 8 bits |
| `ptq_kl` | PTQ, activaciones por KL | 8 bits |
| `gptq` | GPTQ (incluido el 28/11) | 8 bits |
| `mp_w75`, `mp_w50` | Precisión mixta de pesos | 75 % / 50 % de la memoria a 8 bits |
| `mp_w50_gptq` | Precisión mixta + GPTQ | 50 % |

## Protocolo

- Datos, submuestreos y preprocesado: los de `entrenar_fp32.py`, por llamada directa.
- Antes de cuantizar se comprueba que el FP32 reproduce `predicciones_test.npz` fotograma a fotograma.
- Calibración: 1.024 fotogramas de entrenamiento repartidos entre vídeos; semillas 42, 43 y 44.
- La variante que acompaña a `ptq_mse` en el sensor se elige con la validación propia.
- Sensor: subconjunto fijo del test (unos 2.730 fotogramas), dos ejecuciones por modelo.
