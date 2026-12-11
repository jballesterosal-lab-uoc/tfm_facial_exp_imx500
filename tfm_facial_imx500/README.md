# Clasificador de expresiones de ABAW 8th para IMX500

MobileNetV2 de TorchVision con IMAGENET1K_V1, ocho salidas y entrada RGB de 160 × 160. La métrica principal es el F1 macro de las ocho clases.

## 1. Datos y particiones

El [inventario](datos_abaw_v2/resumen.md) contiene el soporte por clase, los recuentos por partición y las exclusiones. El [manifiesto](datos_abaw_v2/particiones.json) guarda la semilla, las huellas SHA-256 de las anotaciones y los listados de recortes, y la lista completa de vídeos. Los recortes alineados proceden de los dos ZIP de Aff-Wild2 facilitados con el reto. El reto usa F1 macro de ocho clases y tiene su propio test. En este TFM, el test es la validación oficial etiquetada. [Web del reto EXPR](https://affective-behavior-analysis-in-the-wild.github.io/8th/index.html#expression-expr-recognition-challenge)

Cada fila de anotación conserva su posición. La primera fila tras la cabecera corresponde a `00001.jpg`. La etiqueta −1 se omite, igual que los valores fuera de rango y los fotogramas cuyo recorte falta. El inventario registra las tres causas y mantiene la clase Other (7) como categoría válida. En dos ficheros de entrenamiento, la cabecera termina en Surprise y todos sus códigos válidos corresponden a las siete clases declaradas.

Se agrupan las variantes izquierda/derecha y los clips numerados de cada vídeo de origen. Ante un cruce con el test, todo el grupo se excluye del Train_Set. La validación propia se selecciona solo a partir del Train_Set elegible con StratifiedGroupKFold, siete pliegues y semilla 42. Se utiliza el primer pliegue admisible, empezando por el 0. El pliegue debe incluir entre el 10 % y el 20 % de los grupos de origen y preservar las ocho clases a ambos lados. La [lista de validación](datos_abaw_v2/validacion_propia.txt) queda congelada para la línea base.

La validación propia contiene 31 de 233 vídeos de origen elegibles (13,3 %). Fear y Sadness aportan un solo vídeo cada una en ese pliegue. El test cubre 279.749 de 284.230 fotogramas con etiqueta válida (98,42 %). Las comparaciones entre precisiones deben usar los mismos identificadores de vídeo y fotograma.

## 2. Muestreo y desbalance

- **Entrenamiento.** Uno de cada diez fotogramas por vídeo y época. Las diez fases se recorren sin repetición en un orden fijado por vídeo y semilla. Esto espacia las observaciones contiguas y, al cabo de diez épocas, usa una vez cada fotograma útil.
- **Validación propia.** Uno de cada cinco con la misma fase en todas las épocas para seleccionar el checkpoint sobre las mismas observaciones. **Test.** Todos los fotogramas con etiqueta válida y recorte disponible.
- **Pérdida.** Entropía cruzada con pesos proporcionales a la inversa de la raíz del soporte por clase en entrenamiento. El peso medio por fotograma es 1. Así se reduce el efecto del desbalance sin multiplicar por el cociente completo de frecuencias el peso de clases de pocos vídeos. El muestreo no duplica fotogramas minoritarios.

## 3. Conversión temprana

Con MCT 2.5.1, perfil IMX500 TPC 4.0 y conversor 3.18.2, la red de 160 × 160 ocupó **3,11 MB de 8,00 MB (39 %)** con entrada persistente. El conversor terminó con código 0 y generó `packerOut.zip` con ocho salidas. El XML declara entrada de tres canales uint8, escala 1/256 y desplazamiento 0. El formato RGB lo establece `input_format.json` al empaquetar, siguiendo el piloto.

MCT registró el aviso `OperatorSetNames.DEPTHWISE_CONV is not in model`. El ONNX exportado contiene convoluciones agrupadas y el conversor completó la compilación. ONNX Runtime devolvió ocho logits finitos. La prueba se realizó con la cabeza sin entrenar y 30 tensores sintéticos de calibración. [Informe](resultados/prueba_conversion_s160/resumen_conversion.md) · [Registro del conversor](resultados/prueba_conversion_s160/s160/conversion.log) · [Informe de memoria](resultados/prueba_conversion_s160/s160/conversion/imx500_MemoryReport.json)

## 4. Reproducción

La ejecución usó Ubuntu 24.04 en WSL2, Python 3.12.3, Java 17, RTX 3060, CUDA 12.4, PyTorch 2.6.0+cu124 y TorchVision 0.21.0+cu124. `requirements.txt` fija las dependencias directas. La ejecución registra las dependencias transitivas en `entorno_pip.txt`, la configuración en `config.json` y las versiones y huellas del código en `entorno.json`.

Los pesos iniciales `mobilenet_v2-b0353104.pth` de TorchVision tienen SHA-256 `b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889`.

Desde Bash en WSL y con el entorno Python activado. Cada ejecución de inventario y conversión requiere un nombre de salida nuevo.

~~~bash
cd '/mnt/e/Estudios/Master UOC/TFM/tfm_facial_imx500'
export TORCH_HOME=/tmp/tfm-abaw8-torch
abaw=../datasets/ABAW_8th
expr="$abaw/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge"
recortes=/tmp/tfm-abaw8-recortes

python preparar_abaw.py --expr-root "$expr" \
  --images "$abaw/cropped_aligned/batch1.zip" "$abaw/cropped_aligned/batch2.zip" \
  --output datos_abaw_reproduccion

python prueba_conversion.py --labels datos_abaw_reproduccion/labels.txt \
  --sizes 160 --calib-count 30 --output resultados/prueba_conversion_reproduccion

mkdir -p "$recortes"
unzip -qn "$abaw/cropped_aligned/batch1.zip" '*.jpg' -x '__MACOSX/*' -d "$recortes"
unzip -qn "$abaw/cropped_aligned/batch2.zip" '*.jpg' -x '__MACOSX/*' -d "$recortes"

run=resultados/fp32_reproduccion_s42
mkdir -p "$run"
python -m pip freeze > "$run/entorno_pip.txt"
set -o pipefail
python -u entrenar_fp32.py \
  --partitions datos_abaw_v2/particiones.json --expr-root "$expr" \
  --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
  --run "$run" --seed 42 --input-size 160 --epochs 10 --patience 0 \
  --class-weights sqrt --device cuda --workers 6 --threads 2 2>&1 | tee "$run/ejecucion.log"
~~~

El entrenamiento usa AdamW, tasa inicial de 10⁻³ en la cabeza y 2 × 10⁻⁴ en el tronco, calentamiento durante una época, decaimiento coseno, lote de 128 y una primera época con el tronco congelado. El aumento aplica recorte aleatorio, volteo horizontal y variaciones de brillo, contraste y saturación. La precisión mixta se usa en el entrenamiento. Validación y test usan float32 con TF32 desactivado. Se fijan las semillas por época y por trabajador. PyTorch emite un aviso si alguna operación carece de implementación determinista.

El mayor F1 macro de validación selecciona `fp32.pt`, con prioridad para la primera época en caso de empate. El script comprueba las huellas de las anotaciones y los listados de recortes y verifica la separación por grupos. El test produce `fp32_test.json` (F1 macro, exactitud, precisión, exhaustividad, F1 y soporte por clase), `confusion_test.png` (matriz con recuentos y proporciones) y `predicciones_test.npz` (vídeo, fotograma, etiqueta, predicción y logits).

### Resultado FP32

La época 7 de 10 obtuvo el mayor F1 macro de validación propia (0,2758 en 18.262 fotogramas muestreados). El checkpoint logró **F1 macro 0,2412** y **42,33 % de exactitud** en los 279.749 fotogramas útiles del test del TFM.

| Clase | Precisión | Exhaustividad | F1 | Soporte |
| --- | ---: | ---: | ---: | ---: |
| Neutral | 0,4825 | 0,6735 | 0,5622 | 82.219 |
| Anger | 0,2901 | 0,1877 | 0,2279 | 6.126 |
| Disgust | 0,0128 | 0,0045 | 0,0066 | 4.899 |
| Fear | 0,0346 | 0,0109 | 0,0166 | 8.408 |
| Happiness | 0,3205 | 0,4456 | 0,3728 | 34.348 |
| Sadness | 0,2016 | 0,1395 | 0,1649 | 25.091 |
| Surprise | 0,1309 | 0,1345 | 0,1327 | 12.214 |
| Other | 0,5234 | 0,3883 | 0,4458 | 106.444 |

Se verificaron las métricas y la matriz con scikit-learn y se cotejaron las etiquetas de las predicciones con las anotaciones por vídeo y fotograma. [Checkpoint](resultados/fp32_abaw8_s42/fp32.pt) · [Métricas completas](resultados/fp32_abaw8_s42/fp32_test.json) · [Matriz de confusión](resultados/fp32_abaw8_s42/confusion_test.png) · [Predicciones y logits](resultados/fp32_abaw8_s42/predicciones_test.npz) · [Historial](resultados/fp32_abaw8_s42/historial.csv)

## Reutilización del piloto

Código revisado en el commit `cf1506ecb22c88030731e615b979d557299a9109`. [Repositorio del piloto](https://github.com/jballesterosal-lab-uoc/piloto_coco_imx500)

| Etapa | Reutilización y adaptación para EXPR |
| --- | --- |
| Entrenamiento | Se reutiliza la construcción de MobileNetV2 y la selección por F1 macro. EXPR tiene ocho clases, anotaciones por fotograma, particiones por vídeo y pérdida ponderada. |
| Entrada | Se conservan 160 × 160 y RGB. EXPR aplica u/256 en entrenamiento e inferencia para compartir la rejilla de entrada del sensor. La adaptación ImageNet se absorbe en la convolución y BatchNorm iniciales. Por el relleno, el plegado es aproximado en los bordes. |
| PTQ y exportación | La prueba reutiliza la llamada a MCT, TPC 4.0, z_threshold = 16 y exportación de logits a ONNX. La PTQ del checkpoint facial usará una lista congelada de recortes de entrenamiento para calibrar. |
| Empaquetado | El conversor genera packerOut.zip. En la Pi se reutiliza `imx500-package -i packerOut.zip -o camara -f input_format.json` para generar network.rpk. |
| Evaluación | Se reutiliza el cálculo de métricas del evaluador. En la fase de sensor, los scripts del piloto requieren parametrizar clases, resolución, tamaño de muestra e identificador de fotograma. FP32, PTQ e IMX500 se deberán comparar sobre los mismos fotogramas y bytes de entrada. |

