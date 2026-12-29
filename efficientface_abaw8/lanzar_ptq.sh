#!/usr/bin/env bash
# PTQ de los modelos FP32 de MobileNetV2 y EfficientFace (época 10, regla fija del 08/12/2026) con la cadena
# del 28/11 (tfm_facial_imx500/cuantizacion), a través de cuantizar_modelo.py.
#
# Uso (WSL, con el entorno activado). Las rutas por defecto son las del bloque de Preparación de la guía; se
# pueden cambiar con variables de entorno (particiones, expr, recortes). Antes de una ejecución larga,
# desactiva la suspensión de Windows.
#   bash lanzar_ptq.sh prueba            # prueba de humo: semilla 42 de cada modelo, 2.000 fotogramas, ptq_mse y mp_w50_gptq
#   bash lanzar_ptq.sh fase1             # ptq_mse con las calibraciones 42, 43 y 44 en las 5 semillas de los dos modelos
#   bash lanzar_ptq.sh prueba2 [variantes…]  # prueba de humo de las variantes indicadas (por defecto, gptq mp_w50),
#                                         # 2.000 fotogramas, en resultados/ptq/prueba2_<variantes>_<modelo>
#   GPTQ_SLA=0 bash lanzar_ptq.sh fase2  # las otras 6 variantes en la semilla 42 de cada modelo (en la carpeta de la
#                                         # fase 1), cada variante en un proceso aparte; GPTQ_SLA es obligatorio aquí
#   CALIB_FASE2=42 GPTQ_SLA=0 bash lanzar_ptq.sh fase2   # ídem con una sola semilla de calibración (por defecto, 42 43 44)
#   GPTQ_SLA=0 …                         # GPTQ sin Sample-Layer Attention (--gptq-sin-sla de cuantizar_modelo.py);
#                                         # GPTQ_SLA=1 o sin definir: la configuración por defecto de MCT
#   bash lanzar_ptq.sh prueba_nuevas     # prueba de humo de las versiones nuevas (14/12/2026): semilla 42 de cada
#                                         # una, 2.000 fotogramas, ptq_mse con la calibración 42
#   bash lanzar_ptq.sh fase1_nuevas      # ptq_mse × calibraciones 42–44 en las versiones nuevas: EfficientFace con
#                                         # AffectNet-8, DDAMFN con AffectNet-8 y DDAMFN desde cero. Se omiten las
#                                         # ejecuciones FP32 que aún no existan. Sin fase 2 (decisión del 14/12/2026)
#   bash lanzar_ptq.sh medir_ddamfn      # mide la velocidad y la memoria de GPU al evaluar el DDAMFN cuantizado con
#                                         # los lotes de LOTES_MEDIDA (por defecto, 16 32 64 96). No es un resultado
#   bash lanzar_ptq.sh prueba_bits [variantes…]  # prueba corta del perfil propio de precisión única (23/12/2026):
#                                         # semilla 42, calibración 42, 2.000 fotogramas; por defecto, ptq_mse (control)
#                                         # y ptq_w8 ptq_w6 ptq_w4 ptq_w3 en EfficientFace (SOLO=mobilenetv2_s42 para el
#                                         # otro modelo). Termina con comprobar_bits.py. No es un resultado
#   bash lanzar_ptq.sh prueba_barrido     # prueba corta de memoria y tiempo de la precisión mixta en DDAMFN
#                                         # (AffectNet-8) s42: mp_w50, 2.000 fotogramas, con conversor. No es un resultado
#   bash lanzar_ptq.sh barrido [variantes…]  # barrido de bits (petición del tutor, 17/12/2026): semilla 42, calibración
#                                         # 42, validación y test completos. Curvas de precisión única (ptq_w<N>) y mixta
#                                         # (mp_w<fracción>) en EfficientFace, MobileNetV2 y DDAMFN (AffectNet-8), en la
#                                         # carpeta <modelo>_s42_e10. Orden: puntos de 6, 4 y 3 bits de los modelos
#                                         # pequeños, los de DDAMFN y, al final, los de 7 y 5 bits (los primeros en
#                                         # recortarse), con ptq_w2 (mínimo que admite el IMX500; con 2 bits
#                                         # de media, la precisión mixta coincide con la única). El punto de 8 bits es ptq_mse; en los modelos pequeños, mp_w75
#                                         # (6) y mp_w50 (4) son los de la fase 2. Un proceso por variante, con marcador
#                                         # barrido_<variante>.ok: si se corta, se relanza y sigue. SOLO=<regex> limita
#                                         # los modelos; con argumentos, solo esas variantes. El conversor se omite en
#                                         # ptq_w3, w5, w6 y w7: rechaza esos anchos (prueba del 23/12/2026)
#
# DDAMFN (17/12/2026): el modelo cuantizado de MCT guarda en memoria la salida de cada uno de sus ~1.000 nodos
# durante la inferencia, así que con el lote de evaluación de 256 se queda sin memoria de GPU (CUDA out of memory
# en predecir()). Para DDAMFN, el modelo cuantizado se evalúa con --lote-eval-cuantizado LOTE_EVAL_DDAMFN (32 por
# defecto; el FP32 sigue con 256). No cambia los resultados, solo la memoria y el tiempo. Medido el 19/12/2026
# (medir_ddamfn; predicciones idénticas con todos los lotes): 16 → 49 fotogramas/s y 3,3 GB de pico en la GPU;
# 32 → 91 fotogramas/s y 6,6 GB; 64 → 13,1 GB, desborda los 12 GB de la RTX 3060 y baja a 33–39 fotogramas/s;
# 96 → sin memoria. Unos 204 MiB por imagen del lote. Cada calibración va en
# un proceso aparte (marcadores fase1_s<c>.ok), como la fase 2. Como en el resto de modelos, el conversor solo se
# ejecuta en la calibración 42; en DDAMFN, la comprobación ONNX frente a PyTorch también (unos 14 min por
# calibración en CPU), porque resumir_ptq.py solo usa la de la primera calibración.
# Orden de fase1_nuevas, por prioridad: EfficientFace (AffectNet-8), DDAMFN (AffectNet-8) y DDAMFN desde cero.
# SOLO=<expresión regular> limita las versiones (p. ej., SOLO=ddamfn_affectnet8_s42).
#
# Versiones nuevas: la PTQ y la época final se guardan en la carpeta de resultados de cada modelo
# (resultados/ para EfficientFace, ../ddamfn_abaw8/resultados/ para DDAMFN): <resultados>/ptq/<nombre>_e10 y
# <resultados>/evaluacion_epoca_final. Antes hay que ejecutar evaluar_epoca_final.py con esa carpeta de salida.
#
# Resultados en resultados/ptq/<modelo>_s<semilla>_e10. Cada ejecución terminada deja un archivo fase1.ok o
# fase2_<variante>.ok (este, solo si todas sus calibraciones tienen "estado": "ok"): si se corta (p. ej., por la
# suspensión o por falta de memoria), basta con volver a lanzar la fase y solo se repiten las que no terminaron.
# En la fase 2, una variante cortada no detiene las demás; al final se listan las que faltan. El conversor se
# ejecuta para la primera semilla de calibración (42) de cada variante. Cada ejecución deja memoria_<fecha>.log
# con la RAM, la swap y la memoria de la GPU cada 30 s.
set -euo pipefail
cd "$(dirname "$0")"
particiones="${particiones:-../tfm_facial_imx500/datos_abaw_v2/particiones.json}"
expr="${expr:-../datasets/ABAW_8th/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
recortes="${recortes:-$HOME/datasets/abaw8_alineados}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"

# nombre|carpeta de la ejecución FP32
EJECUCIONES=(
  "efficientface_s42|resultados/fp32_efficientface_s42_20261207_173155"
  "efficientface_s43|resultados/fp32_efficientface_s43"
  "efficientface_s44|resultados/fp32_efficientface_s44"
  "efficientface_s45|resultados/fp32_efficientface_s45"
  "efficientface_s46|resultados/fp32_efficientface_s46"
  "mobilenetv2_s42|../tfm_facial_imx500/resultados/fp32_propio_s42_20261126_002117"
  "mobilenetv2_s43|../tfm_facial_imx500/resultados/fp32_abaw8_s43"
  "mobilenetv2_s44|../tfm_facial_imx500/resultados/fp32_abaw8_s44"
  "mobilenetv2_s45|../tfm_facial_imx500/resultados/fp32_abaw8_s45"
  "mobilenetv2_s46|../tfm_facial_imx500/resultados/fp32_abaw8_s46"
)
# Versiones nuevas (14/12/2026): nombre|carpeta de la ejecución FP32
EJECUCIONES_NUEVAS=()
for semilla in 42 43 44 45 46; do
  EJECUCIONES_NUEVAS+=("efficientface_affectnet8_s$semilla|resultados/fp32_efficientface_affectnet8_s$semilla")
done
for semilla in 42 43 44 45 46; do
  EJECUCIONES_NUEVAS+=("ddamfn_affectnet8_s$semilla|../ddamfn_abaw8/resultados/fp32_ddamfn_affectnet8_s$semilla")
done
for semilla in 42 43 44 45 46; do
  EJECUCIONES_NUEVAS+=("ddamfn_scratch_s$semilla|../ddamfn_abaw8/resultados/fp32_ddamfn_scratch_s$semilla")
done
LOTE_EVAL_DDAMFN="${LOTE_EVAL_DDAMFN:-32}"
SOLO="${SOLO:-}"
CALIB_F1=(42 43 44)
VARIANTES_F2=(ptq_minmax ptq_kl mp_w75 mp_w50 gptq mp_w50_gptq)  # de menos a más memoria y tiempo
read -r -a CALIB_F2 <<< "${CALIB_FASE2:-42 43 44}"
COMUNES=(--regla final --partitions "$particiones" --expr-root "$expr"
         --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids"
         --convertir-cmd "imxconv-pt -i {onnx} -o {salida}")
if [ "${GPTQ_SLA:-1}" = 0 ]; then
  COMUNES+=(--gptq-sin-sla)
fi

vigia=""  # proceso que registra la memoria; se detiene al salir, también si una ejecución falla
trap 'if [ -n "$vigia" ]; then kill "$vigia" 2>/dev/null || true; fi' EXIT

vigilar_memoria() {  # vigilar_memoria <archivo>: cada 30 s, RAM usada y disponible y swap usada (MiB, free -m) y GPU (MiB)
  echo "hora ram_usada ram_disponible swap_usada gpu_usada" > "$1"
  while true; do
    echo "$(date +%T) $(free -m | awk '/^Mem:/{printf "%s %s", $3, $7} /^Swap:/{printf " %s", $3}') $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)" >> "$1"
    sleep 30
  done
}

exportar() {
  local carpetas=()
  for e in "${EJECUCIONES[@]}"; do carpetas+=("${e#*|}"); done
  python exportar_epoca_final.py "${carpetas[@]}" --destino resultados/evaluacion_epoca_final
}

exportar_nueva() {  # exportar_nueva <carpeta FP32>: época final en <resultados del modelo>/evaluacion_epoca_final
  python exportar_epoca_final.py "$1" --destino "${1%/*}/evaluacion_epoca_final"
}

variante_ok() {  # variante_ok <carpeta> <variante> <semillas…>: todas sus calibraciones con "estado": "ok"
  python - "$@" <<'PY'
import json, sys
from pathlib import Path
run, variante, *semillas = sys.argv[1:]
try:
    estados = [json.loads((Path(run) / f"{variante}_s{s}" / "info_cuantizacion.json").read_text(encoding="utf-8"))
               .get("estado") for s in semillas]
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if all(e == "ok" for e in estados) else 1)
PY
}

lanzar() {  # lanzar <nombre> <carpeta FP32> <carpeta de salida> <argumentos de cuantizar_variantes…>
  local nombre=$1 ejecucion=$2 run=$3 fecha nuevo ultimo estado
  shift 3
  fecha=$(date +%Y%m%d_%H%M%S)
  mkdir -p "$run"
  # pip freeze: entorno_pip.txt la primera vez; después, entorno_pip_<fecha>.txt solo si el entorno ha cambiado
  # (así no se pisa el registro de una fase anterior en la misma carpeta)
  nuevo=$(mktemp)
  python -m pip freeze > "$nuevo"
  ultimo=$(ls -t "$run"/entorno_pip*.txt 2>/dev/null | head -n 1 || true)
  if [ -z "$ultimo" ]; then
    mv "$nuevo" "$run/entorno_pip.txt"
  elif cmp -s "$nuevo" "$ultimo"; then
    rm -f "$nuevo"
  else
    mv "$nuevo" "$run/entorno_pip_$fecha.txt"
  fi
  echo "=== $nombre -> $run ($(date -Is)) · GPTQ_SLA=${GPTQ_SLA:-1}" | tee -a "$run/ejecucion.log"
  vigilar_memoria "$run/memoria_$fecha.log" > /dev/null 2>&1 &
  vigia=$!
  # Fuera de un if, un fallo detiene el script (set -e). Dentro de un if (fase 2), devuelve el código de salida.
  { time python -u cuantizar_modelo.py --ejecucion "$ejecucion" "${COMUNES[@]}" --run "$run" "$@" ; } \
    2>&1 | tee -a "$run/ejecucion.log"
  estado=${PIPESTATUS[0]}
  kill "$vigia" 2>/dev/null || true
  vigia=""
  return "$estado"
}

fase=${1:-}
case "$fase" in
  prueba)
    exportar
    for e in "${EJECUCIONES[@]}"; do
      nombre=${e%%|*}
      [[ "$nombre" == *_s42 ]] || continue
      run="resultados/ptq/prueba_${nombre}"
      if [ -e "$run" ]; then echo "Ya existe $run: bórralo o renómbralo para repetir la prueba." >&2; exit 1; fi
      lanzar "$nombre" "${e#*|}" "$run" --variantes ptq_mse mp_w50_gptq --semillas-calib 42 --limite-fotogramas 2000
    done
    ;;
  prueba2)
    shift
    variantes=("$@")
    if [ ${#variantes[@]} -eq 0 ]; then variantes=(gptq mp_w50); fi
    etiqueta=$(IFS=_; echo "${variantes[*]}")
    if [ "${GPTQ_SLA:-1}" = 0 ]; then etiqueta+="_sinsla"; fi
    for e in "${EJECUCIONES[@]}"; do
      nombre=${e%%|*}
      [[ "$nombre" == *_s42 ]] || continue
      run="resultados/ptq/prueba2_${etiqueta}_${nombre}"
      if [ -e "$run" ]; then echo "Ya existe $run: bórralo o renómbralo para repetir la prueba." >&2; exit 1; fi
      lanzar "$nombre" "${e#*|}" "$run" --variantes "${variantes[@]}" --semillas-calib 42 --limite-fotogramas 2000
    done
    ;;
  fase1)
    exportar
    for e in "${EJECUCIONES[@]}"; do
      nombre=${e%%|*}
      run="resultados/ptq/${nombre}_e10"
      if [ -e "$run/fase1.ok" ]; then echo "$nombre: fase 1 ya terminada, se omite"; continue; fi
      lanzar "$nombre" "${e#*|}" "$run" --variantes ptq_mse --semillas-calib 42 43 44
      touch "$run/fase1.ok"
    done
    ;;
  fase2)
    if [ -z "${GPTQ_SLA:-}" ]; then
      echo "Indica la configuración de GPTQ: GPTQ_SLA=0 (sin Sample-Layer Attention) o GPTQ_SLA=1 (la de MCT por defecto)." >&2
      exit 1
    fi
    echo "Semillas de calibración de la fase 2: ${CALIB_F2[*]} · GPTQ_SLA=$GPTQ_SLA"
    # Cada variante en un proceso aparte: la memoria se libera entre variantes y, si el sistema mata una, las
    # demás siguen y no se repiten.
    fallos=()
    for v in "${VARIANTES_F2[@]}"; do
      for e in "${EJECUCIONES[@]}"; do
        nombre=${e%%|*}
        [[ "$nombre" == *_s42 ]] || continue
        run="resultados/ptq/${nombre}_e10"
        if [ ! -e "$run/fase1.ok" ]; then echo "$nombre: falta la fase 1" >&2; exit 1; fi
        if [ -e "$run/fase2_$v.ok" ]; then echo "$nombre: $v ya terminada, se omite"; continue; fi
        if lanzar "$nombre" "${e#*|}" "$run" --variantes "$v" --semillas-calib "${CALIB_F2[@]}" \
           && variante_ok "$run" "$v" "${CALIB_F2[@]}"; then
          touch "$run/fase2_$v.ok"
        else
          fallos+=("$nombre $v")
        fi
      done
    done
    if [ ${#fallos[@]} -gt 0 ]; then
      printf 'Sin terminar (ERROR o proceso cortado; ver ejecucion.log y memoria_*.log): %s\n' "${fallos[@]}" >&2
      exit 1
    fi
    ;;
  prueba_nuevas|fase1_nuevas)
    fallos=()
    for e in "${EJECUCIONES_NUEVAS[@]}"; do
      nombre=${e%%|*}
      ejecucion=${e#*|}
      if [ "$fase" = prueba_nuevas ] && [[ "$nombre" != *_s42 ]]; then continue; fi
      if [ -n "$SOLO" ] && ! [[ "$nombre" =~ $SOLO ]]; then continue; fi
      if [ ! -d "$ejecucion" ]; then echo "$nombre: no existe $ejecucion, se omite"; continue; fi
      exportar_nueva "$ejecucion"
      resultados=${ejecucion%/*}
      extra=(--epoca-final "$resultados/evaluacion_epoca_final")
      if [[ "$nombre" == ddamfn_* ]]; then extra+=(--lote-eval-cuantizado "$LOTE_EVAL_DDAMFN"); fi
      if [ "$fase" = prueba_nuevas ]; then
        run="$resultados/ptq/prueba_${nombre}"
        if [ -e "$run" ]; then echo "Ya existe $run: bórralo o renómbralo para repetir la prueba." >&2; exit 1; fi
        lanzar "$nombre" "$ejecucion" "$run" "${extra[@]}" --variantes ptq_mse --semillas-calib 42 --limite-fotogramas 2000
      else
        run="$resultados/ptq/${nombre}_e10"
        if [ -e "$run/fase1.ok" ]; then echo "$nombre: fase 1 ya terminada, se omite"; continue; fi
        if [[ "$nombre" == ddamfn_* ]]; then
          # Una calibración por proceso: la memoria se libera entre calibraciones y, si el sistema mata una,
          # las demás siguen y no se repiten.
          for c in "${CALIB_F1[@]}"; do
            if [ -e "$run/fase1_s$c.ok" ]; then echo "$nombre: calibración $c ya terminada, se omite"; continue; fi
            resto=()
            if [ "$c" != "${CALIB_F1[0]}" ]; then resto=(--verificar-onnx 0 --convertir-cmd ""); fi
            if lanzar "$nombre" "$ejecucion" "$run" "${extra[@]}" "${resto[@]}" --variantes ptq_mse --semillas-calib "$c" \
               && variante_ok "$run" ptq_mse "$c"; then
              touch "$run/fase1_s$c.ok"
            else
              fallos+=("$nombre calibración $c")
            fi
          done
          if variante_ok "$run" ptq_mse "${CALIB_F1[@]}"; then touch "$run/fase1.ok"; fi
        else
          lanzar "$nombre" "$ejecucion" "$run" "${extra[@]}" --variantes ptq_mse --semillas-calib "${CALIB_F1[@]}"
          touch "$run/fase1.ok"
        fi
      fi
    done
    if [ ${#fallos[@]} -gt 0 ]; then
      printf 'Sin terminar (ERROR o proceso cortado; ver ejecucion.log y memoria_*.log): %s\n' "${fallos[@]}" >&2
      exit 1
    fi
    ;;
  prueba_bits)
    shift
    variantes=("$@")
    if [ ${#variantes[@]} -eq 0 ]; then variantes=(ptq_mse ptq_w8 ptq_w6 ptq_w4 ptq_w3); fi
    hechas=0
    for e in "${EJECUCIONES[@]}"; do
      nombre=${e%%|*}
      [[ "$nombre" =~ ${SOLO:-^efficientface_s42$} ]] || continue
      run="resultados/ptq/prueba_bits_${nombre}"
      if [ -e "$run" ]; then echo "Ya existe $run: bórralo o renómbralo para repetir la prueba." >&2; exit 1; fi
      lanzar "$nombre" "${e#*|}" "$run" --variantes "${variantes[@]}" --semillas-calib 42 --limite-fotogramas 2000
      python comprobar_bits.py "$run" | tee -a "$run/ejecucion.log"
      hechas=$((hechas + 1))
    done
    if [ "$hechas" -eq 0 ]; then echo "Ninguna ejecución coincide con SOLO=$SOLO" >&2; exit 1; fi
    ;;
  prueba_barrido)
    ejecucion=../ddamfn_abaw8/resultados/fp32_ddamfn_affectnet8_s42
    resultados=${ejecucion%/*}
    run="$resultados/ptq/prueba_barrido_ddamfn_affectnet8_s42"
    if [ -e "$run" ]; then echo "Ya existe $run: bórralo o renómbralo para repetir la prueba." >&2; exit 1; fi
    exportar_nueva "$ejecucion"
    lanzar ddamfn_affectnet8_s42 "$ejecucion" "$run" --epoca-final "$resultados/evaluacion_epoca_final" \
      --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0 --variantes mp_w50 --semillas-calib 42 \
      --limite-fotogramas 2000
    echo "Memoria (MiB): RAM disponible mínima $(awk 'NR>1{print $3}' "$run"/memoria_*.log | sort -n | head -n 1)," \
         "swap máxima $(awk 'NR>1{print $4}' "$run"/memoria_*.log | sort -n | tail -n 1)," \
         "GPU máxima $(awk 'NR>1{print $5}' "$run"/memoria_*.log | sort -n | tail -n 1)" | tee -a "$run/ejecucion.log"
    if ! variante_ok "$run" mp_w50 42; then echo "mp_w50 no ha terminado bien: ver $run/mp_w50_s42/error.txt" >&2; exit 1; fi
    ;;
  barrido)
    shift
    pedidas=("$@")
    # modelo|variantes, en orden de prioridad
    BLOQUES=(
      "efficientface_s42|ptq_w6 ptq_w4 ptq_w3 mp_w375"
      "mobilenetv2_s42|ptq_w6 ptq_w4 ptq_w3 mp_w375"
      "ddamfn_affectnet8_s42|ptq_w6 ptq_w4 ptq_w3 mp_w75 mp_w50 mp_w375"
      "efficientface_s42|ptq_w7 ptq_w5 mp_w875 mp_w625 ptq_w2"
      "mobilenetv2_s42|ptq_w7 ptq_w5 mp_w875 mp_w625 ptq_w2"
      "ddamfn_affectnet8_s42|ptq_w7 ptq_w5 mp_w875 mp_w625 ptq_w2"
    )
    fallos=()
    carpetas=()
    for b in "${BLOQUES[@]}"; do
      nombre=${b%%|*}
      if [ -n "$SOLO" ] && ! [[ "$nombre" =~ $SOLO ]]; then continue; fi
      ejecucion=""
      for e in "${EJECUCIONES[@]}" "${EJECUCIONES_NUEVAS[@]}"; do
        if [ "${e%%|*}" = "$nombre" ]; then ejecucion=${e#*|}; fi
      done
      base=(--semillas-calib 42)
      if [[ "$nombre" == ddamfn_* ]]; then
        run="${ejecucion%/*}/ptq/${nombre}_e10"
        base+=(--epoca-final "${ejecucion%/*}/evaluacion_epoca_final" --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0)
      else
        run="resultados/ptq/${nombre}_e10"
      fi
      if [ ! -e "$run/fase1.ok" ]; then echo "$nombre: falta la fase 1" >&2; exit 1; fi
      if [[ " ${carpetas[*]} " != *" $run "* ]]; then carpetas+=("$run"); fi
      read -r -a variantes <<< "${b#*|}"
      for v in "${variantes[@]}"; do
        if [ ${#pedidas[@]} -gt 0 ] && [[ " ${pedidas[*]} " != *" $v "* ]]; then continue; fi
        if [ -e "$run/barrido_$v.ok" ]; then echo "$nombre: $v ya terminada, se omite"; continue; fi
        extra=()
        case "$v" in ptq_w3|ptq_w5|ptq_w6|ptq_w7) extra=(--convertir-cmd "") ;; esac
        if lanzar "$nombre" "$ejecucion" "$run" "${base[@]}" "${extra[@]}" --variantes "$v" && variante_ok "$run" "$v" 42; then
          touch "$run/barrido_$v.ok"
        else
          fallos+=("$nombre $v")
        fi
      done
    done
    for run in "${carpetas[@]}"; do
      if compgen -G "$run/ptq_w[2-8]_s42/info_cuantizacion.json" > /dev/null; then
        python comprobar_bits.py "$run" | tee "$run/comprobar_bits.txt" || fallos+=("comprobar_bits en $run")
      fi
    done
    if [ ${#fallos[@]} -gt 0 ]; then
      printf 'Sin terminar o con comprobaciones sin pasar (ver ejecucion.log y memoria_*.log): %s\n' "${fallos[@]}" >&2
      exit 1
    fi
    ;;
  medir_ddamfn)
    # Velocidad y pico de memoria de GPU de la evaluación del DDAMFN (AffectNet-8, s42) cuantizado, por lote.
    # Para que sea corta: 64 fotogramas de calibración, 4.000 de validación y de test, sin ONNX Runtime ni conversor.
    read -r -a lotes <<< "${LOTES_MEDIDA:-16 32 64 96}"
    ejecucion=../ddamfn_abaw8/resultados/fp32_ddamfn_affectnet8_s42
    resultados=${ejecucion%/*}
    exportar_nueva "$ejecucion"
    for l in "${lotes[@]}"; do
      run="$resultados/ptq/medida_lote$l"
      if [ -e "$run" ]; then echo "Ya existe $run, se omite"; continue; fi
      lanzar "medida_lote$l" "$ejecucion" "$run" --epoca-final "$resultados/evaluacion_epoca_final" \
        --lote-eval-cuantizado "$l" --variantes ptq_mse --semillas-calib 42 --n-calib 64 \
        --limite-fotogramas 4000 --verificar-onnx 0 --convertir-cmd "" || echo "medida_lote$l: código de salida $?"
    done
    python - "$resultados"/ptq/medida_lote* <<'PY'
import json, sys
from pathlib import Path
import numpy as np
filas, ref = [], None
for c in sorted(map(Path, sys.argv[1:]), key=lambda p: int(p.name.removeprefix("medida_lote"))):
    try:
        r = json.loads((c / "resumen_ejecucion.json").read_text(encoding="utf-8"))["ejecuciones"]["ptq_mse_s42"]
        n = json.loads((c / "datos_resumen.json").read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError) as e:
        print(f"{c.name}: sin resultados ({type(e).__name__})"); continue
    if r.get("estado") != "ok":
        print(f"{c.name}: {r.get('estado')} · {r.get('error', '')[:150]}"); continue
    pred = np.load(c / "ptq_mse_s42" / "pred_test.npz")["logits"]
    if ref is None:
        ref = (c.name, pred)
    fps = [n[k]["fotogramas"] / r[f"segundos_eval_{s}"] for k, s in (("validacion", "val"), ("test", "test"))]
    print(f"{c.name}: lote {r['lote_eval_cuantizado']} · val {fps[0]:.1f} fps · test {fps[1]:.1f} fps · "
          f"pico GPU {r.get('gpu_pico_mib_eval_val')}/{r.get('gpu_pico_mib_eval_test')} MiB · F1 test {r['f1_test']:.4f} · "
          f"máx. dif. logits frente a {ref[0]} {np.abs(pred - ref[1]).max():.3g} · "
          f"predicciones iguales {np.mean(pred.argmax(1) == ref[1].argmax(1)):.4f}")
PY
    ;;
  *)
    echo "Uso: bash lanzar_ptq.sh prueba|fase1|prueba2 [variantes…]|fase2|prueba_nuevas|fase1_nuevas|medir_ddamfn|prueba_bits [variantes…]|prueba_barrido|barrido [variantes…]" >&2
    exit 1
    ;;
esac
echo "Terminado: $fase"
