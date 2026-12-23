#!/usr/bin/env bash
# Contrastes principales A–D del protocolo del 14/12/2026 (F1 macro de test en FP32, época 10 fija).
# Ejecuta comparar_modelos.py para cada contraste y resume con Holm (resumir_contrastes.py).
#
# Uso (WSL, desde esta carpeta y con el entorno activado; necesita la época final de las cinco versiones):
#   bash lanzar_contrastes.sh
set -euo pipefail
cd "$(dirname "$0")"

LABELS="${LABELS:-../tfm_facial_imx500/datos_abaw_v2/labels.txt}"
SALIDA="${SALIDA:-../ddamfn_abaw8/resultados/contrastes_A_D}"
EV=resultados/evaluacion_epoca_final
DV=../ddamfn_abaw8/resultados/evaluacion_epoca_final
N=predicciones_test_epoca_final.npz

MN=("$EV"/fp32_propio_s42_20261126_002117/$N "$EV"/fp32_abaw8_s4[3-6]/$N)
EF=("$EV"/fp32_efficientface_s42_20261207_173155/$N "$EV"/fp32_efficientface_s4[3-6]/$N)
EFA=("$EV"/fp32_efficientface_affectnet8_s4[2-6]/$N)
DDA=("$DV"/fp32_ddamfn_affectnet8_s4[2-6]/$N)
DDS=("$DV"/fp32_ddamfn_scratch_s4[2-6]/$N)
for grupo in MN EF EFA DDA DDS; do
  declare -n lista=$grupo
  if [ "${#lista[@]}" -ne 5 ]; then echo "$grupo: se esperaban 5 predicciones y hay ${#lista[@]}" >&2; exit 1; fi
done

mkdir -p "$SALIDA"
comparar() {  # comparar <nombre A> <nombre B> <salida> -- <predicciones A…> -- <predicciones B…>
  local nombre_a=$1 nombre_b=$2 salida=$3; shift 3
  local a=() b=() destino=a
  shift  # primer --
  for x in "$@"; do
    if [ "$x" = -- ]; then destino=b; continue; fi
    if [ $destino = a ]; then a+=("$x"); else b+=("$x"); fi
  done
  python comparar_modelos.py --labels "$LABELS" --rule "época 10 (fija)" --bootstrap 10000 --seed 42 \
    --name-a "$nombre_a" --a "${a[@]}" --name-b "$nombre_b" --b "${b[@]}" --output "$SALIDA/$salida"
}

comparar "EfficientFace" "MobileNetV2" A_mobilenetv2_vs_efficientface -- "${EF[@]}" -- "${MN[@]}"
comparar "EfficientFace (AffectNet-8)" "DDAMFN (AffectNet-8)" B_ddamfn_vs_efficientface_affectnet8 -- "${EFA[@]}" -- "${DDA[@]}"
comparar "EfficientFace (ImageNet)" "EfficientFace (AffectNet-8)" C_efficientface_affectnet8_vs_imagenet -- "${EF[@]}" -- "${EFA[@]}"
comparar "DDAMFN (desde cero)" "DDAMFN (AffectNet-8)" D_ddamfn_affectnet8_vs_scratch -- "${DDS[@]}" -- "${DDA[@]}"
python resumir_contrastes.py --carpeta "$SALIDA"
