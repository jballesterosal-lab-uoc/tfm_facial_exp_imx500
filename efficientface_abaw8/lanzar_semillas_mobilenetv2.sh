#!/usr/bin/env bash
# Réplicas de la línea base MobileNetV2 (tfm_facial_imx500/entrenar_fp32.py) con las semillas indicadas y
# los mismos argumentos que la ejecución de referencia fp32_propio_s42_20261126_002117. Solo cambian
# --seed y --run; la partición (particiones.json, semilla 42) no cambia.
#
# Sustituye a lanzar_semillas.sh de la línea base, que exige un repositorio git (tfm_facial_imx500 no lo es).
# En su lugar, antes de empezar comprueba que el código de la línea base tiene las mismas huellas SHA-256
# que registró la ejecución de referencia en su entorno.json, y se detiene si cambia entre semillas.
# Los resultados quedan en tfm_facial_imx500/resultados/fp32_abaw8_s<semilla>, junto a la referencia.
#
# Uso (WSL, con el entorno Python activado; se puede lanzar desde cualquier carpeta):
#   bash lanzar_semillas_mobilenetv2.sh 43 44 45 46
# Rutas por defecto: las de la ejecución de referencia. Se pueden cambiar con variables de entorno,
# p. ej.: RECORTES=/tmp/tfm-abaw8-recortes bash lanzar_semillas_mobilenetv2.sh 43
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Indica las semillas, p. ej.: bash lanzar_semillas_mobilenetv2.sh 43 44 45 46" >&2
  exit 1
fi

BASE="$(cd "$(dirname "$0")/../tfm_facial_imx500" && pwd)"
cd "$BASE"
REFERENCIA="${REFERENCIA:-resultados/fp32_propio_s42_20261126_002117}"
# Mismas cadenas que en config.json de la referencia (el resumen de semillas compara expr_root y partitions).
EXPR="${EXPR:-../datasets/ABAW_8th/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
PARTICIONES="datos_abaw_v2/particiones.json"
RECORTES="${RECORTES:-$HOME/datasets/abaw8_alineados}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"

CODIGO="entrenar_fp32.py abaw.py modelo_facial.py metricas.py"
python - "$REFERENCIA/entorno.json" $CODIGO <<'EOF'
import hashlib, json, sys
reference = json.load(open(sys.argv[1], encoding="utf-8"))["code_sha256"]
changed = [name for name in sys.argv[2:]
           if hashlib.sha256(open(name, "rb").read()).hexdigest() != reference.get(name)]
if changed:
    sys.exit(f"El código de la línea base no coincide con el de {sys.argv[1]}: {changed}")
print("Código de la línea base idéntico al de la ejecución de referencia.")
EOF
HUELLAS="$(sha256sum $CODIGO)"

for seed in "$@"; do
  run="resultados/fp32_abaw8_s${seed}"
  if [ -e "$run" ]; then
    echo "Ya existe $BASE/$run: no se sobrescribe. Bórralo o renómbralo si quieres repetirlo." >&2
    exit 1
  fi
  if [ "$(sha256sum $CODIGO)" != "$HUELLAS" ]; then
    echo "El código ha cambiado desde la primera semilla: las réplicas ya no serían comparables." >&2
    exit 1
  fi
  mkdir -p "$run"
  python -m pip freeze > "$run/entorno_pip.txt"
  echo "$HUELLAS" > "$run/codigo_sha256.txt"
  echo "=== MobileNetV2, semilla $seed -> $BASE/$run ($(date -Is))"
  # Mismos argumentos que la ejecución de referencia (README de tfm_facial_imx500, sección 4).
  { time python -u entrenar_fp32.py \
      --partitions "$PARTICIONES" --expr-root "$EXPR" \
      --images "$RECORTES/cropped_aligned" "$RECORTES/cropped_aligned_new_50_vids" \
      --run "$run" --seed "$seed" --input-size 160 --epochs 10 --patience 0 \
      --class-weights sqrt --device cuda --workers 6 --threads 2 ; } 2>&1 | tee "$run/ejecucion.log"
done
echo "Terminado: $*"
