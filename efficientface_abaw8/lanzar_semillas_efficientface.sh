#!/usr/bin/env bash
# Lanza EfficientFace FP32 con varias semillas de entrenamiento y el mismo protocolo que la línea base.
# Adaptado de lanzar_semillas.sh (tfm_facial_imx500): solo cambian --seed y --run; la partición
# (particiones.json, semilla 42) no cambia.
#
# Uso (WSL, desde esta carpeta y con el entorno Python activado):
#   bash lanzar_semillas_efficientface.sh 42 43 44
#
# Rutas por defecto: las de la ejecución fp32_propio_s42_20261126_002117 de la línea base. Se pueden
# cambiar con variables de entorno, p. ej.: RECORTES=/tmp/tfm-abaw8-recortes bash lanzar_semillas_efficientface.sh 43
# Esta carpeta no está en git: en lugar de exigir un commit limpio, se guardan las huellas SHA-256 del
# código al empezar y se aborta si cambian entre semillas.
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Indica las semillas, p. ej.: bash lanzar_semillas_efficientface.sh 42 43 44" >&2
  exit 1
fi

ABAW="${ABAW:-../datasets/ABAW_8th}"
EXPR="${EXPR:-$ABAW/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
RECORTES="${RECORTES:-/home/jorgeba/datasets/abaw8_alineados}"
PARTICIONES="${PARTICIONES:-../tfm_facial_imx500/datos_abaw_v2/particiones.json}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"

CODIGO="entrenar_fp32_efficientface.py abaw.py modelo_facial.py modelo_efficientface.py metricas.py"
HUELLAS="$(sha256sum $CODIGO)"

for seed in "$@"; do
  run="resultados/fp32_efficientface_s${seed}"
  if [ -e "$run" ]; then
    echo "Ya existe $run: no se sobrescribe. Bórralo o renómbralo si quieres repetirlo." >&2
    exit 1
  fi
  if [ "$(sha256sum $CODIGO)" != "$HUELLAS" ]; then
    echo "El código ha cambiado desde la primera semilla: las réplicas ya no serían comparables." >&2
    exit 1
  fi
  mkdir -p "$run"
  python -m pip freeze > "$run/entorno_pip.txt"
  echo "$HUELLAS" > "$run/codigo_sha256.txt"
  echo "=== Semilla $seed -> $run ($(date -Is))"
  # Mismos argumentos que la ejecución de la semilla 42 de la línea base (ver README).
  { time python -u entrenar_fp32_efficientface.py \
      --partitions "$PARTICIONES" --expr-root "$EXPR" \
      --images "$RECORTES/cropped_aligned" "$RECORTES/cropped_aligned_new_50_vids" \
      --run "$run" --seed "$seed" --input-size 160 --epochs 10 --patience 0 \
      --class-weights sqrt --init imagenet --device cuda --workers 6 --threads 2 ; } 2>&1 | tee "$run/ejecucion.log"
done
echo "Terminado: $*"
