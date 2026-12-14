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
#
# Pesos iniciales (14/12/2026). Sin variables, todo es como antes (--init imagenet, carpeta
# resultados/fp32_efficientface_s<semilla>). Para la versión con el modelo de los autores entrenado en AffectNet-8:
#   INIT=efficientface INIT_WEIGHTS="../pesos_terceros/EfficientFace_Trained_on_AffectNet8.pth.tar" \
#   NORMALIZACION=affectnet SUFIJO=_affectnet8 bash lanzar_semillas_efficientface.sh 42 43 44 45 46
# Con INIT=efficientface hay que indicar NORMALIZACION (la de RAF-DB, por defecto en el script, no sirve aquí).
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

INIT="${INIT:-imagenet}"
INIT_WEIGHTS="${INIT_WEIGHTS:-}"
NORMALIZACION="${NORMALIZACION:-auto}"
SUFIJO="${SUFIJO:-}"
if [ "$INIT" = efficientface ] && { [ -z "$INIT_WEIGHTS" ] || [ "$NORMALIZACION" = auto ]; }; then
  echo "Con INIT=efficientface indica INIT_WEIGHTS y NORMALIZACION (p. ej., affectnet)." >&2
  exit 1
fi
if [ "$INIT" != imagenet ] && [ -z "$SUFIJO" ]; then
  echo "Indica SUFIJO (p. ej., _affectnet8) para no mezclar estas ejecuciones con las de ImageNet." >&2
  exit 1
fi
PESOS=()
if [ -n "$INIT_WEIGHTS" ]; then PESOS=(--init-weights "$INIT_WEIGHTS"); fi

CODIGO="entrenar_fp32_efficientface.py abaw.py modelo_facial.py modelo_efficientface.py metricas.py"
HUELLAS="$(sha256sum $CODIGO)"

for seed in "$@"; do
  run="resultados/fp32_efficientface${SUFIJO}_s${seed}"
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
      --class-weights sqrt --init "$INIT" "${PESOS[@]}" --normalization "$NORMALIZACION" \
      --device cuda --workers 6 --threads 2 ; } 2>&1 | tee "$run/ejecucion.log"
done
echo "Terminado: $*"
