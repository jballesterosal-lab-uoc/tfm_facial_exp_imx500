# EfficientFace para EXPR de ABAW 8th: entrenamiento FP32

> Carpeta generada con Claude (modo ASISTENTE) el 04/12/2026 y pendiente de revisión. El código **no se ha ejecutado todavía**: el espacio de trabajo de Claude no tenía PyTorch. Antes de entrenar hay que pasar los pasos 1 a 3.

Segunda arquitectura sobre la misma cadena que la línea base MobileNetV2 de `../tfm_facial_imx500`. Se mantienen los datos, las particiones, el preprocesado (RGB 160 × 160, `u/256`), el muestreo, la pérdida ponderada, el optimizador, el programa de la tasa, la selección por F1 macro y las salidas. Solo cambia el modelo. El modelo es EfficientFace [Zhao, Liu y Zhou, AAAI 2021], tomado de [zengqunzhao/EfficientFace](https://github.com/zengqunzhao/EfficientFace) en el commit `8d195375fb6a`, con licencia MIT.

## Archivos

| Archivo | Origen | Qué hace |
| --- | --- | --- |
| `modelo_efficientface.py` | Derivado de `models/EfficientFace.py` y `models/modulator.py` | Modelo adaptado, carga de pesos iniciales y plegado de la normalización |
| `entrenar_fp32_efficientface.py` | Derivado de `entrenar_fp32.py` | Entrenamiento y test FP32 |
| `comprobar_efficientface.py` | Nuevo | Comprobaciones en CPU, sin datos |
| `prueba_conversion_efficientface.py` | Derivado de `prueba_conversion.py` | PTQ con MCT, conversión e informe de memoria con pesos sin entrenar |
| `lanzar_semillas_efficientface.sh` | Derivado de `lanzar_semillas.sh` | Varias semillas con el mismo protocolo |
| `resumir_semillas.py` | Derivado de `resumir_semillas.py` de la línea base | Media ± desviación por semillas; admite los valores que dependen de la semilla (pasos por época) |
| `lanzar_semillas_mobilenetv2.sh` | Nuevo | Réplicas de la línea base MobileNetV2 con los argumentos de su ejecución de referencia; comprueba que su código no ha cambiado (no necesita git) |
| `evaluar_epoca_final.py` | Nuevo | Evalúa en el test la última época (`ultimo.pt`) de EfficientFace y MobileNetV2: regla de selección fija, alternativa al mejor F1 de validación |
| `comparar_modelos.py` | Nuevo | Diferencia de F1 macro entre dos modelos emparejada por semilla, prueba t e intervalos de confianza por bootstrap de vídeos |
| `exportar_epoca_final.py` | Nuevo | Saca la época 10 de `ultimo.pt` al formato de `fp32.pt` (regla de época fija del 08/12) |
| `cuantizar_modelo.py` | Nuevo | Ejecuta la PTQ del 28/11 (`../tfm_facial_imx500/cuantizacion`) sin modificarla, con la arquitectura del checkpoint (MobileNetV2 o EfficientFace). Opción `--gptq-sin-sla` (09/12): GPTQ sin Sample-Layer Attention |
| `lanzar_ptq.sh` | Nuevo | PTQ por fases: `prueba`, `fase1` (ptq_mse en las 5 semillas de los dos modelos), `prueba2 [variantes]` y `fase2` (otras 6 variantes en la semilla 42, cada una en un proceso aparte y con su marcador `fase2_<variante>.ok`; exige `GPTQ_SLA`). Registra la memoria cada 30 s en `memoria_<fecha>.log` |
| `resumir_ptq.py` | Nuevo | Degradación FP32 → PTQ por modelo entre semillas y comparación de modelos tras la PTQ, con IC por bootstrap de vídeos |
| `comparar_variantes_pareado.py` | Nuevo | Variantes de la fase 2 frente a `ptq_mse` con los mismos fotogramas: ΔF1 con IC 95 % por bootstrap de vídeos, p corregido por Holm y detección de salidas constantes |
| `pc_sensor.sh` | Nuevo | Sensor, lado del PC: `preparar` (paquetes de inyección de `ptq_mse_s42` de los dos modelos, salidas del conversor y manifiesto en `sensor_pi/`), `repositorio` (copia el código, los resultados ligeros y `sensor_pi/` sin tensores al clon de `tfm_facial_exp_imx500` y hace commit local), `publicar` (git push tras revisar), `empaquetar` (tensores en un `.tar` para el USB) y `recoger` (git pull y copia de los resultados de la Pi) |
| `pi_sensor.sh` | Nuevo | Sensor, lado de la Raspberry Pi (se lanza desde esta carpeta y trabaja sobre `sensor_pi/`, con los scripts de `../tfm_facial_imx500/cuantizacion`): `comprobar`, `instalar` (`imx500-package` con `input_format.json`), `humo`, `inyeccion` (reanudable), `vivo`, `demo`, `analizar`, `subir` (git push de los resultados) y `estado` |
| `resumir_sensor.py` | Nuevo | Tabla de los dos modelos en el IMX500 (fidelidad frente al PC, repetibilidad, `dnn_ms`, en vivo, memoria) y diferencia entre modelos en el sensor |
| `abaw.py`, `metricas.py`, `modelo_facial.py` | Copias sin cambios de `tfm_facial_imx500` | Mismos SHA-256 que en el `entorno.json` de la ejecución `fp32_propio_s42_20261126_002117` |
| `requirements.txt` | Copia de `tfm_facial_imx500` con una línea más | `pulp==3.3.2` (09/12): PuLP 4.x rompe la precisión mixta de MCT 2.5.1 |
| `referencia_original/models/` | Copia sin cambios del repositorio de EfficientFace | Referencia para la comprobación 1 (se añade solo un `__init__.py` vacío) |
| `LICENSE_EfficientFace.txt` | Repositorio de EfficientFace | Licencia MIT del código derivado |
| `cambios_respecto_a_la_linea_base.diff` | Generado | Diferencias de los dos scripts derivados con sus originales |

## Adaptaciones del modelo

Ninguna adaptación cambia los parámetros ni la función calculada, salvo la cabeza. La comprobación 1 lo verifica a 224 × 224 con los mismos pesos.

1. **Resolución.** El original corta el mapa de 56 × 56 (entrada de 224) con índices fijos `0:28` y `28:56`. Aquí el mapa se parte por la mitad con `torch.chunk`. Así la red funciona a 160 × 160, la resolución de la línea base y de la conversión ya probada. La entrada debe ser múltiplo de 16.
2. **Atención de canal.** El original usa `avg_pool2d` con núcleo igual al tamaño del tensor, `view`, `Linear + BatchNorm1d` y `expand_as`. Aquí se usan convoluciones 1 × 1 y `BatchNorm2d` sobre `[N, C, 1, 1]`. La operación, los parámetros y los nombres son los mismos. Así no hay formas que dependan del tensor, que estorban al trazado de MCT con `torch.fx`.
3. **Sin `expand_as`.** El producto de las atenciones `[N, C, 1, 1] × [N, 1, H, W]` se difunde.
4. **Pooling final** con `adaptive_avg_pool2d` y `flatten`, como MobileNetV2 de TorchVision.
5. **Cabeza de 8 clases**, siempre nueva. Los checkpoints de los autores tienen otras clases u otro orden (AffectNet-8 incluye Contempt y no Other).

## Lo que no se toma del repositorio, y por qué

- **Preentrenamiento.** Por defecto (`--init imagenet`), el tronco parte de ShuffleNetV2 1.0× IMAGENET1K_V1 de TorchVision, igual que la línea base parte de ImageNet. Así la comparación aísla la arquitectura. EfficientFace usa 29 canales en `conv1` en lugar de 24, así que en las seis capas que dependen de ellos (12 tensores: cuatro convoluciones y dos BatchNorm) se copian los 24 canales de ImageNet. Los pesos que leen los 5 canales nuevos en el primer bloque empiezan a cero, de modo que `stage2` arranca con la función de ImageNet. La rama local, el modulador y la cabeza empiezan sin pesos previos.
  Los pesos de los autores (`Pretrained_EfficientFace.tar`, MS-Celeb-1M) están disponibles con `--init efficientface` (paso 6). No son la opción por defecto por dos motivos: el preentrenamiento sería un segundo factor en la comparación y MS-Celeb-1M es un conjunto retirado (riesgo CCEG ya anotado en `estado_tfm.md`).
- **LDG (distribución de etiquetas).** El artículo entrena con etiquetas blandas de una ResNet-50 preentrenada en MS-Celeb-1M y ajustada a cada conjunto. Para ABAW no existe y habría que entrenarla antes. Además, es un método de entrenamiento, no parte de la arquitectura: confundiría la comparación con MobileNetV2. Queda como posible añadido.
- **Receta del artículo** (SGD con tasa 0,1, 224 × 224, normalización de RAF-DB). Se usa la receta de la línea base para que la única diferencia sea el modelo. Los valores por defecto del script son los argumentos de la ejecución de referencia: 10 épocas, pesos `sqrt` y sin parada temprana.

Hay un único cambio en el bucle de entrenamiento. La `BatchNorm` de la atención de canal falla con una sola muestra por lote, así que el último lote de una época se descarta solo si tiene una muestra. `config.json` registra en qué épocas ha ocurrido.

Tasas de aprendizaje con `--init imagenet`: `--lr-head` (10⁻³) para la rama local, el modulador y la cabeza, y `--lr-backbone` (2 × 10⁻⁴) para el tronco ShuffleNetV2. En la primera época el tronco está congelado.

## Pasos

Desde Bash en WSL, con el entorno de la línea base activado:

~~~bash
cd '/mnt/e/Estudios/Master UOC/TFM/efficientface_abaw8'
source ~/venvs/imx/bin/activate
export TORCH_HOME=/tmp/tfm-abaw8-torch
~~~

**1. Comprobaciones (CPU, segundos).** Deben salir todas `OK`. Con `--imagenet` se descargan unos 9 MB de TorchVision.

~~~bash
python comprobar_efficientface.py --imagenet
~~~

**2. Prueba de extremo a extremo con datos sintéticos** (unos minutos en CPU). Usa el generador y el inventario de la línea base.

~~~bash
python ../tfm_facial_imx500/pruebas/crear_mock_abaw.py /tmp/mock_ef
python ../tfm_facial_imx500/preparar_abaw.py --expr-root /tmp/mock_ef/Annotations \
  --images /tmp/mock_ef/cropped_aligned --output /tmp/datos_mock_ef
python entrenar_fp32_efficientface.py --partitions /tmp/datos_mock_ef/particiones.json \
  --expr-root /tmp/mock_ef/Annotations --images /tmp/mock_ef/cropped_aligned \
  --run /tmp/ef_mock_run --epochs 2 --train-stride 4 --val-stride 1 --batch-size 16 \
  --device cpu --workers 0
~~~

**3. Prueba de conversión.** Este paso indica si MCT y el conversor aceptan la rama local, el modulador (con convoluciones dilatadas) y `channel_shuffle`, y cuánta memoria ocupa la red. Hay que ejecutarlo antes de dedicar GPU al entrenamiento.

~~~bash
python prueba_conversion_efficientface.py --labels ../tfm_facial_imx500/datos_abaw_v2/labels.txt \
  --sizes 160 --calib-count 30 --output resultados/prueba_conversion_ef_s160
~~~

**4. Entrenamiento FP32 (semilla 42).** Usa los mismos argumentos que la línea base.

~~~bash
annotations=../datasets/ABAW_8th/8th_ABAW_Annotations/8th_ABAW_Annotations
expr="$annotations/EXPR_Recognition_Challenge"
recortes="$HOME/datasets/abaw8_alineados"
run="resultados/fp32_efficientface_s42_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
python -m pip freeze > "$run/entorno_pip.txt"
set -o pipefail
python -u entrenar_fp32_efficientface.py \
  --partitions ../tfm_facial_imx500/datos_abaw_v2/particiones.json --expr-root "$expr" \
  --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
  --run "$run" --seed 42 --input-size 160 --epochs 10 --patience 0 \
  --class-weights sqrt --init imagenet --device cuda --workers 6 --threads 2 \
  2>&1 | tee "$run/ejecucion.log"
~~~

Antes de comparar, `partitions_sha256` en `config.json` debe ser `78707d5d…`, el mismo que en la línea base.

**5. Varias semillas** (media ± desviación). Se lanzan con `bash lanzar_semillas_efficientface.sh 43 44 45 46` y se resumen con `python resumir_semillas.py resultados/fp32_efficientface_s42_* resultados/fp32_efficientface_s4[3-6] --inventory ../tfm_facial_imx500/datos_abaw_v2/inventario.json --output resultados/resumen_semillas_efficientface --title "EfficientFace FP32"`. El script comprueba que todas las ejecuciones comparten protocolo. El original de la línea base rechaza las semillas porque los pasos por época cambian con la semilla; esta copia lo corrige.

**5b. Réplicas de MobileNetV2 y época fija.** `bash lanzar_semillas_mobilenetv2.sh 43 44 45 46` entrena las réplicas de la línea base en `../tfm_facial_imx500/resultados/fp32_abaw8_s<semilla>`. Después, `evaluar_epoca_final.py` evalúa la última época de todas las ejecuciones sobre los mismos fotogramas (comando completo en su cabecera y en la guía de ejecución). Motivo: la validación propia tiene un solo vídeo de Sadness, que aporta el 24,8 % de sus fotogramas y decidió la época elegida en la semilla 42 de los dos modelos.

**6. Opcional: pesos de los autores.** Primero se descarga el checkpoint desde los enlaces del README original (Google Drive). Después se entrena con `--init efficientface --init-weights <ruta>/Pretrained_EfficientFace.tar`. Por defecto se pliega la normalización de RAF-DB (la de su `main.py`); se puede cambiar con `--normalization`. El fichero se lee con `weights_only=True`. Si no se puede leer así, el script se detiene y no recurre a la deserialización insegura.

**7. PTQ (MCT 2.5.1, época 10).** `bash lanzar_ptq.sh prueba`, `fase1`, `prueba2 [variantes]` y `fase2`; comandos, tiempos y resumen con `resumir_ptq.py` en el paso 7 de la guía de ejecución. Dos problemas encontrados:

- PuLP 4.x hace fallar las variantes `mp_*` (`LpVariable() got an unexpected keyword argument 'lowBound'`). Se instala `pulp<4` (3.3.2).
- El 09/12/2026, con la configuración por defecto de MCT, el sistema mató `gptq` de EfficientFace durante el cálculo del hessiano, tras unos 53 min (`dmesg`: «Out of memory», 6,6 GB de memoria anónima con 7,7 GiB en WSL). Con SLA, MCT calcula el hessiano de las 1.024 imágenes (`hessians_num_samples=None`); sin SLA, de 32. `GPTQ_SLA=0` pasa `--gptq-sin-sla` a `cuantizar_modelo.py` (GPTQ ponderado por el hessiano, sin Sample-Layer Attention). Si se usa, hay que declararlo y usarlo igual en los dos modelos.

**8. Sensor (IMX500).** Va `ptq_mse_s42` de los dos modelos (decisión del 10/12/2026). El material viaja por el repositorio público [`tfm_facial_exp_imx500`](https://github.com/jballesterosal-lab-uoc/tfm_facial_exp_imx500), con la misma estructura que la carpeta TFM (`tfm_facial_imx500/` y `efficientface_abaw8/` al lado). Los tensores, que son caras de Aff-Wild2, nunca entran en él: van en un USB. En el PC, con el repositorio clonado en `~/tfm_facial_exp_imx500`: `bash pc_sensor.sh preparar`, `repositorio`, `publicar` y `empaquetar`. En la Pi, `git clone`, extraer el `.tar` en `efficientface_abaw8/sensor_pi` y, desde `efficientface_abaw8`, `bash pi_sensor.sh comprobar`, `instalar`, `humo`, `inyeccion`, `vivo`, `analizar` y `subir`. En el PC, `bash pc_sensor.sh recoger`. La guía completa es el documento «Guía: ptq_mse en el IMX500 de la Raspberry Pi (instalación y pruebas)».

## Salidas

Son las mismas que en la línea base: `config.json`, `entorno.json`, `historial.csv`, `entrenamiento.json`, `fp32.pt`, `ultimo.pt`, `fp32_val.json`, `fp32_test.json`, `confusion_test.png` y `predicciones_test.npz`. Las predicciones conservan el vídeo, el fotograma y los logits para compararlas con MobileNetV2, PTQ y el sensor. `fp32.pt` incluye además `architecture`, `init` y `normalization`.

Para cuantizar después con `../tfm_facial_imx500/cuantizacion/`, hay que cambiar en `adaptador_datos.py` la construcción del modelo, `build_model(n, pretrained=False)`, por `build_efficientface(n, ck["input_size"])` y cargar `ck["weights"]` igual que ahora. La normalización ya va plegada en el checkpoint.

## Licencias y CCEG

- El código de EfficientFace tiene licencia MIT. Los ficheros derivados conservan el aviso de copyright y remiten a `LICENSE_EfficientFace.txt`.
- Los pesos de ImageNet de TorchVision se usan igual que en la línea base.
- Si se usa `--init efficientface`, el preentrenamiento procede de MS-Celeb-1M. Hay que declararlo en el apartado 1.3 de la memoria junto con el resto de los riesgos ya anotados en `estado_tfm.md`.
