#!/usr/bin/env bash
# Lanza DDAMFN FP32 con varias semillas de entrenamiento y la receta común (la de MobileNetV2 y EfficientFace).
# Adaptado de lanzar_semillas_efficientface.sh: mismos argumentos salvo el modelo, la entrada (112) y los pesos
# iniciales. La partición (particiones.json, semilla 42) no cambia.
#
# Uso (WSL, desde esta carpeta y con el entorno Python activado):
#   bash lanzar_semillas_ddamfn.sh 42 43 44 45 46                 # pesos publicados de AffectNet-8 (principal)
#   INIT=scratch bash lanzar_semillas_ddamfn.sh 42 43 44 45 46    # desde cero (control)
#
# Variables de entorno: INIT (affectnet8 o scratch), DDAMFN_REPO (clon de github.com/simon20010923/DDAMFN,
# por defecto ~/DDAMFN), INIT_WEIGHTS (checkpoint de AffectNet-8) y las rutas de datos de siempre (ABAW, EXPR,
# RECORTES, PARTICIONES). Las ejecuciones quedan en resultados/fp32_ddamfn_<INIT>_s<semilla>.
# Esta carpeta no está en git: se guardan las huellas SHA-256 del código (incluido el de DDAMFN que se importa)
# al empezar y se aborta si cambian entre semillas.
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Indica las semillas, p. ej.: bash lanzar_semillas_ddamfn.sh 42 43 44" >&2
  exit 1
fi

ABAW="${ABAW:-../datasets/ABAW_8th}"
EXPR="${EXPR:-$ABAW/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
RECORTES="${RECORTES:-/home/jorgeba/datasets/abaw8_alineados}"
PARTICIONES="${PARTICIONES:-../tfm_facial_imx500/datos_abaw_v2/particiones.json}"
DDAMFN_REPO="${DDAMFN_REPO:-$HOME/DDAMFN}"
INIT="${INIT:-affectnet8}"
INIT_WEIGHTS="${INIT_WEIGHTS:-$DDAMFN_REPO/DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"

case "$INIT" in
  affectnet8) PESOS=(--init affectnet8 --init-weights "$INIT_WEIGHTS" --freeze-epochs 1) ;;
  scratch)    PESOS=(--init scratch --freeze-epochs 0) ;;  # sin pesos previos no hay nada que congelar
  *) echo "INIT debe ser affectnet8 o scratch" >&2; exit 1 ;;
esac

CODIGO="entrenar_fp32_ddamfn.py abaw.py modelo_facial.py modelo_ddamfn.py metricas.py \
$DDAMFN_REPO/DDAMFN++/networks/DDAM.py $DDAMFN_REPO/DDAMFN++/networks/MixedFeatureNet.py"
HUELLAS="$(sha256sum $CODIGO)"

for seed in "$@"; do
  run="resultados/fp32_ddamfn_${INIT}_s${seed}"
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
  # Mismos argumentos que EfficientFace y MobileNetV2, salvo --input-size y los pesos iniciales.
  { time python -u entrenar_fp32_ddamfn.py \
      --partitions "$PARTICIONES" --expr-root "$EXPR" \
      --images "$RECORTES/cropped_aligned" "$RECORTES/cropped_aligned_new_50_vids" \
      --run "$run" --seed "$seed" --input-size 112 --epochs 10 --patience 0 \
      --class-weights sqrt --ddamfn-repo "$DDAMFN_REPO" "${PESOS[@]}" \
      --device cuda --workers 6 --threads 2 ; } 2>&1 | tee "$run/ejecucion.log"
done
echo "Terminado: $*"
