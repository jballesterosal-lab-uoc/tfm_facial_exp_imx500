#!/usr/bin/env bash
# Precisión mixta de DDAMFN (AffectNet-8) s42 con la sensibilidad guardada en disco (cuantizar_mixta_cache.py).
# Usa las mismas carpetas, marcadores y argumentos que «lanzar_ptq.sh barrido». Va en un archivo aparte porque se
# escribió mientras corría ese barrido (28/12/2026). Uso (WSL, venv activado, desde efficientface_abaw8):
#
#   bash lanzar_mixta.sh prueba   # control, unos 20 min: mp_w50 de EfficientFace s42 con 2.000 fotogramas, dos veces
#                                 # (la 1.ª llena la caché y la 2.ª la usa). Las dos deben dar los mismos logits que la
#                                 # prueba del 09/12 hecha sin caché (prueba2_mp_w50_efficientface_s42)
#   bash lanzar_mixta.sh ddamfn [variantes…]   # por defecto, mp_w75 mp_w50 mp_w375 mp_w875 mp_w625. La primera calcula la
#                                 # sensibilidad (unas 26 h con 64 imágenes); las demás la reutilizan
#   bash lanzar_mixta.sh estado   # cuántas evaluaciones hay guardadas y a qué ritmo van
#
# GPTQ en DDAMFN (AffectNet-8) s42, sin Sample-Layer Attention y con 10 épocas, como en los otros modelos (29/12/2026):
#   bash lanzar_mixta.sh prueba_gptq   # prueba de memoria y tiempo: gptq (8 bits) con 1 época y 2.000 fotogramas. Prueba
#                                 # el lote de 32 (el de los otros modelos) y, si no cabe en la GPU, 16 y 8. Guarda el
#                                 # lote elegido y una estimación del tiempo total. No es un resultado
#   bash lanzar_mixta.sh gptq [variantes…]   # por defecto, gptq mp_w50_gptq mp_w75_gptq mp_w375_gptq (8, 4, 6 y 3 bits,
#                                 # por prioridad). Las mixtas reutilizan la sensibilidad guardada: en MCT 2.5.1, planear
#                                 # GPTQ solo afecta a la opción HMSE, que no se usa. Pasadas HORAS_MAX (48) desde el primer
#                                 # lanzamiento, no empieza ninguna variante más
#   bash lanzar_mixta.sh gptq_calibraciones [variantes…]   # repite variantes GPTQ mixtas de DDAMFN (por defecto,
#                                 # mp_w50_gptq) con las calibraciones 43 y 44 (30/12/2026), para medir cuánto cambian con
#                                 # la muestra de calibración. Cada calibración calcula su propia sensibilidad (unas 3 h,
#                                 # guardada aparte); otra variante de la misma calibración la reutiliza. Sin conversor,
#                                 # como en la fase 1. CALIBRACIONES="43" limita las calibraciones
#   bash lanzar_mixta.sh gptq_pequenos   # mp_w75_gptq y mp_w375_gptq (6 y 3 bits) en EfficientFace y MobileNetV2 s42,
#                                 # para completar la curva (8 y 4 bits son de la fase 2)
#
# Se puede parar con Ctrl+C y relanzar en cualquier momento: lo calculado queda guardado (se pierden unos 20 min de
# preparación). MP_IMAGENES=16 reduciría el cálculo, pero los otros modelos usan 64: habría que declararlo.
set -euo pipefail
cd "$(dirname "$0")"
particiones="${particiones:-../tfm_facial_imx500/datos_abaw_v2/particiones.json}"
expr="${expr:-../datasets/ABAW_8th/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
recortes="${recortes:-$HOME/datasets/abaw8_alineados}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"
LOTE_EVAL_DDAMFN="${LOTE_EVAL_DDAMFN:-32}"
MP_IMAGENES="${MP_IMAGENES:-64}"
COMUNES=(--regla final --partitions "$particiones" --expr-root "$expr"
         --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids"
         --semillas-calib 42 --mp-imagenes "$MP_IMAGENES")
DDAMFN=../ddamfn_abaw8/resultados
PRUEBA_GPTQ="$DDAMFN/ptq/prueba_gptq_ddamfn_affectnet8_s42"
HORAS_MAX="${HORAS_MAX:-48}"
GPU_MAX_MIB="${GPU_MAX_MIB:-10500}"   # pico admisible: con más, la RTX 3060 (12 GB) desborda a la RAM y va mucho más lenta
SCRIPT=cuantizar_mixta_cache.py
CACHE_DDAMFN="$DDAMFN/ptq/cache_sensibilidad/ddamfn_affectnet8_s42_c42_img$MP_IMAGENES.jsonl"

vigia=""
trap 'if [ -n "$vigia" ]; then kill "$vigia" 2>/dev/null || true; fi' EXIT

vigilar_memoria() {
  echo "hora ram_usada ram_disponible swap_usada gpu_usada" > "$1"
  while true; do
    echo "$(date +%T) $(free -m | awk '/^Mem:/{printf "%s %s", $3, $7} /^Swap:/{printf " %s", $3}') $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1)" >> "$1"
    sleep 30
  done
}

variante_ok() {  # variante_ok <carpeta> <variante> [calibración, por defecto 42]: con "estado": "ok"
  python -c 'import json, sys
try: sys.exit(json.load(open(sys.argv[1], encoding="utf-8")).get("estado") != "ok")
except (OSError, ValueError): sys.exit(1)' "$1/$2_s${3:-42}/info_cuantizacion.json"
}

lanzar() {  # lanzar <nombre> <carpeta FP32> <carpeta de salida> <argumentos…>
  local nombre=$1 ejecucion=$2 run=$3 fecha estado
  shift 3
  fecha=$(date +%Y%m%d_%H%M%S)
  mkdir -p "$run"
  python -m pip freeze > "$run/entorno_pip_$fecha.txt"
  echo "=== $nombre -> $run ($(date -Is)) · $SCRIPT" | tee -a "$run/ejecucion.log"
  vigilar_memoria "$run/memoria_$fecha.log" > /dev/null 2>&1 &
  vigia=$!
  { time python -u "$SCRIPT" --ejecucion "$ejecucion" "${COMUNES[@]}" --run "$run" "$@" ; } \
    2>&1 | tee -a "$run/ejecucion.log"
  estado=${PIPESTATUS[0]}
  kill "$vigia" 2>/dev/null || true
  vigia=""
  return "$estado"
}

libre() {  # no lanzar dos PTQ a la vez: comparten la GPU, la RAM y las carpetas de resultados
  if pgrep -f 'cuantizar_(modelo|mixta_cache)\.py' > /dev/null; then
    echo "Ya hay una cuantización en marcha: espera a que termine." >&2; exit 1
  fi
}

fase=${1:-}
case "$fase" in
  prueba)
    libre
    ref=resultados/ptq/prueba2_mp_w50_efficientface_s42/mp_w50_s42
    base=resultados/ptq/prueba_cache_efficientface_s42
    if [ ! -e "$ref/pred_test.npz" ]; then echo "Falta la referencia sin caché: $ref" >&2; exit 1; fi
    if [ -e "$base" ]; then echo "Ya existe $base: renómbralo para repetir la prueba." >&2; exit 1; fi
    for i in 1 2; do
      lanzar "prueba $i de 2" resultados/fp32_efficientface_s42_20261207_173155 "$base/ejecucion_$i" \
        --cache "$base/sensibilidad.jsonl" --variantes mp_w50 --limite-fotogramas 2000 --verificar-onnx 0 --convertir-cmd ""
    done
    python - "$ref" "$base/ejecucion_1/mp_w50_s42" "$base/ejecucion_2/mp_w50_s42" <<'PY' | tee "$base/comprobacion.txt"
import json, sys
from pathlib import Path
import numpy as np
def leer(c):
    c = Path(c)
    info = json.loads((c / "info_cuantizacion.json").read_text(encoding="utf-8"))
    return info, {p: np.load(c / f"pred_{p}.npz") for p in ("val", "test")}
ref, r = leer(sys.argv[1])
ok = True
for nombre, ruta in (("1.ª, llena la caché", sys.argv[2]), ("2.ª, usa la caché", sys.argv[3])):
    info, d = leer(ruta)
    mismos = all(np.array_equal(d[p]["frame"], r[p]["frame"]) and np.array_equal(d[p]["video"], r[p]["video"]) for p in d)
    dif = max(float(np.abs(d[p]["logits"] - r[p]["logits"]).max()) for p in d) if mismos else float("nan")
    bits = info["bits"]["parametros_por_bits"] == ref["bits"]["parametros_por_bits"]
    bien = mismos and bits and dif == 0
    ok &= bien
    print(f"[{'OK' if bien else 'FALLO'}] {nombre}: mismos fotogramas {mismos}; mismo reparto de bits {bits}; "
          f"diferencia máxima de logits con la prueba sin caché {dif:.3g}; MCT {info['segundos_cuantizacion']:.0f} s")
print("CACHÉ VALIDADA" if ok else "LA CACHÉ NO REPRODUCE LA PRUEBA SIN CACHÉ: no lances ddamfn")
PY
    if ! grep -q '^CACHÉ VALIDADA' "$base/comprobacion.txt"; then exit 1; fi
    ;;
  ddamfn)
    shift
    libre
    variantes=("$@")
    if [ ${#variantes[@]} -eq 0 ]; then variantes=(mp_w75 mp_w50 mp_w375 mp_w875 mp_w625); fi
    if ! grep -qs '^CACHÉ VALIDADA' resultados/ptq/prueba_cache_efficientface_s42/comprobacion.txt; then
      echo "Falta validar la caché: bash lanzar_mixta.sh prueba" >&2; exit 1
    fi
    ejecucion="$DDAMFN/fp32_ddamfn_affectnet8_s42"
    run="$DDAMFN/ptq/ddamfn_affectnet8_s42_e10"
    if [ "$MP_IMAGENES" != 64 ]; then run="${run}_img$MP_IMAGENES"; fi   # no se mezcla con lo calculado con 64
    fallos=()
    for v in "${variantes[@]}"; do
      if [ -e "$run/barrido_$v.ok" ]; then echo "$v ya terminada, se omite"; continue; fi
      if lanzar ddamfn_affectnet8_s42 "$ejecucion" "$run" --cache "$CACHE_DDAMFN" --evaluaciones 1011 \
           --epoca-final "$DDAMFN/evaluacion_epoca_final" --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0 \
           --convertir-cmd "imxconv-pt -i {onnx} -o {salida}" --variantes "$v" && variante_ok "$run" "$v"; then
        touch "$run/barrido_$v.ok"
      else
        fallos+=("$v")
      fi
    done
    if [ ${#fallos[@]} -gt 0 ]; then
      echo "Sin terminar: ${fallos[*]} (ver $run/ejecucion.log). Relanza el mismo comando: la sensibilidad está guardada." >&2
      exit 1
    fi
    ;;
  prueba_gptq)
    libre
    if [ -e "$PRUEBA_GPTQ/lote_gptq.txt" ]; then
      echo "Prueba ya terminada: lote $(cat "$PRUEBA_GPTQ/lote_gptq.txt")"; cat "$PRUEBA_GPTQ/estimacion.txt"; exit 0
    fi
    SCRIPT=cuantizar_modelo.py
    elegido=""
    for l in 32 16 8; do
      run="$PRUEBA_GPTQ/lote$l"
      if [ -e "$run/no_cabe.txt" ]; then echo "Lote $l: no cabe (prueba anterior)"; continue; fi
      if [ -e "$run" ]; then mv "$run" "${run}_cortada_$(date +%Y%m%d_%H%M%S)"; fi
      lanzar "prueba de GPTQ, lote $l" "$DDAMFN/fp32_ddamfn_affectnet8_s42" "$run" \
        --epoca-final "$DDAMFN/evaluacion_epoca_final" --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0 \
        --convertir-cmd "" --gptq-sin-sla --gptq-lote "$l" --gptq-epocas 1 --limite-fotogramas 2000 --variantes gptq || true
      codigo=0
      python revisar_prueba_gptq.py "$run" "$DDAMFN/ptq/ddamfn_affectnet8_s42_e10" --gpu-max "$GPU_MAX_MIB" \
        --horas-max "$HORAS_MAX" --salida "$PRUEBA_GPTQ/estimacion.txt" || codigo=$?
      if [ "$codigo" -eq 0 ]; then elegido=$l; break; fi
      if [ "$codigo" -ne 10 ]; then
        echo "La prueba ha fallado por algo distinto de la memoria de la GPU: no se prueban más lotes." >&2; exit 1
      fi
      date -Is > "$run/no_cabe.txt"
    done
    if [ -z "$elegido" ]; then echo "GPTQ no cabe en la GPU ni con el lote de 8." >&2; exit 1; fi
    echo "$elegido" > "$PRUEBA_GPTQ/lote_gptq.txt"
    ;;
  gptq)
    shift
    libre
    variantes=("$@")
    if [ ${#variantes[@]} -eq 0 ]; then variantes=(gptq mp_w50_gptq mp_w75_gptq mp_w375_gptq); fi
    for v in "${variantes[@]}"; do
      if ! [[ "$v" =~ ^(gptq|mp_w[0-9]+_gptq)$ ]]; then echo "$v no es una variante de GPTQ" >&2; exit 1; fi
    done
    if [ "$MP_IMAGENES" != 64 ]; then echo "La fase gptq usa la sensibilidad de 64 imágenes" >&2; exit 1; fi
    if [ ! -s "$PRUEBA_GPTQ/lote_gptq.txt" ]; then echo "Falta la prueba: bash lanzar_mixta.sh prueba_gptq" >&2; exit 1; fi
    lote=$(cat "$PRUEBA_GPTQ/lote_gptq.txt")
    run="$DDAMFN/ptq/ddamfn_affectnet8_s42_e10"
    if [ ! -s "$run/gptq_inicio.txt" ]; then date +%s > "$run/gptq_inicio.txt"; fi
    inicio=$(cat "$run/gptq_inicio.txt")
    fallos=()
    for v in "${variantes[@]}"; do
      if [ -e "$run/barrido_$v.ok" ]; then echo "$v ya terminada, se omite"; continue; fi
      if [ $(( $(date +%s) - inicio )) -ge $(( HORAS_MAX * 3600 )) ]; then
        echo "Tope de $HORAS_MAX h alcanzado: no se empieza $v (ni las siguientes)." >&2; fallos+=("$v (tope de tiempo)"); break
      fi
      extra=()
      if [ "$v" = gptq ]; then
        SCRIPT=cuantizar_modelo.py
      else
        SCRIPT=cuantizar_mixta_cache.py
        extra=(--cache "$CACHE_DDAMFN" --evaluaciones 1011)
      fi
      if lanzar ddamfn_affectnet8_s42 "$DDAMFN/fp32_ddamfn_affectnet8_s42" "$run" "${extra[@]}" \
           --epoca-final "$DDAMFN/evaluacion_epoca_final" --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0 \
           --convertir-cmd "imxconv-pt -i {onnx} -o {salida}" --gptq-sin-sla --gptq-lote "$lote" --variantes "$v" \
         && variante_ok "$run" "$v"; then
        touch "$run/barrido_$v.ok"
      else
        fallos+=("$v")
      fi
    done
    if [ ${#fallos[@]} -gt 0 ]; then echo "Sin terminar: ${fallos[*]} (ver $run/ejecucion.log)" >&2; exit 1; fi
    ;;
  gptq_calibraciones)
    shift
    libre
    variantes=("$@")
    if [ ${#variantes[@]} -eq 0 ]; then variantes=(mp_w50_gptq); fi
    for v in "${variantes[@]}"; do
      if ! [[ "$v" =~ ^mp_w[0-9]+_gptq$ ]]; then echo "$v no es una variante mixta con GPTQ" >&2; exit 1; fi
    done
    if [ "$MP_IMAGENES" != 64 ]; then echo "Esta fase usa la sensibilidad de 64 imágenes, como la calibración 42" >&2; exit 1; fi
    if [ ! -s "$PRUEBA_GPTQ/lote_gptq.txt" ]; then echo "Falta la prueba: bash lanzar_mixta.sh prueba_gptq" >&2; exit 1; fi
    lote=$(cat "$PRUEBA_GPTQ/lote_gptq.txt")
    run="$DDAMFN/ptq/ddamfn_affectnet8_s42_e10"
    read -r -a calibraciones <<< "${CALIBRACIONES:-43 44}"
    fallos=()
    for v in "${variantes[@]}"; do
      for c in "${calibraciones[@]}"; do
        if [ -e "$run/calibracion_${v}_s$c.ok" ]; then echo "$v, calibración $c: ya terminada, se omite"; continue; fi
        # --semillas-calib va después de COMUNES: argparse se queda con el último valor
        if lanzar "ddamfn_affectnet8_s42, calibración $c" "$DDAMFN/fp32_ddamfn_affectnet8_s42" "$run" \
             --cache "$DDAMFN/ptq/cache_sensibilidad/ddamfn_affectnet8_s42_c${c}_img64.jsonl" --evaluaciones 1011 \
             --semillas-calib "$c" --epoca-final "$DDAMFN/evaluacion_epoca_final" \
             --lote-eval-cuantizado "$LOTE_EVAL_DDAMFN" --verificar-onnx 0 --convertir-cmd "" \
             --gptq-sin-sla --gptq-lote "$lote" --variantes "$v" && variante_ok "$run" "$v" "$c"; then
          touch "$run/calibracion_${v}_s$c.ok"
        else
          fallos+=("$v calibración $c")
        fi
      done
    done
    if [ ${#fallos[@]} -gt 0 ]; then
      printf 'Sin terminar: %s\n' "${fallos[@]}" >&2
      echo "Relanza el mismo comando: la sensibilidad calculada está guardada." >&2; exit 1
    fi
    ;;
  gptq_pequenos)
    libre
    SCRIPT=cuantizar_modelo.py
    fallos=()
    for e in "efficientface_s42|resultados/fp32_efficientface_s42_20261207_173155" \
             "mobilenetv2_s42|../tfm_facial_imx500/resultados/fp32_propio_s42_20261126_002117"; do
      nombre=${e%%|*}
      run="resultados/ptq/${nombre}_e10"
      for v in mp_w375_gptq mp_w75_gptq; do
        if [ -e "$run/barrido_$v.ok" ]; then echo "$nombre: $v ya terminada, se omite"; continue; fi
        if lanzar "$nombre" "${e#*|}" "$run" --convertir-cmd "imxconv-pt -i {onnx} -o {salida}" --gptq-sin-sla \
             --variantes "$v" && variante_ok "$run" "$v"; then
          touch "$run/barrido_$v.ok"
        else
          fallos+=("$nombre $v")
        fi
      done
    done
    if [ ${#fallos[@]} -gt 0 ]; then printf 'Sin terminar: %s\n' "${fallos[@]}" >&2; exit 1; fi
    ;;
  estado)
    python - "${2:-$(ls -t "$DDAMFN"/ptq/cache_sensibilidad/*.jsonl 2>/dev/null | head -n 1)}" <<'PY'
import json, sys
from pathlib import Path
f = Path(sys.argv[1])
if not f.exists():
    raise SystemExit(f"Todavía no hay evaluaciones guardadas en {f}")
filas = []
for l in f.read_bytes().split(b"\n"):
    try: d = json.loads(l)
    except ValueError: continue
    if "k" in d: filas.append(d)
if not filas: raise SystemExit("Todavía no hay evaluaciones guardadas")
ult = [d["s"] for d in filas[-20:]]
media = sum(ult) / len(ult)
print(f"{len(filas)} de unas 1.011 evaluaciones; última, {filas[-1]['t']}; {media:.1f} s cada una (media de las últimas "
      f"{len(ult)}); faltan unas {max(1011 - len(filas), 0) * media / 3600:.1f} h de cálculo")
PY
    exit 0
    ;;
  *) echo "Uso: bash lanzar_mixta.sh prueba|ddamfn [variantes…]|prueba_gptq|gptq [variantes…]|gptq_calibraciones [variantes…]|gptq_pequenos|estado" >&2; exit 1 ;;
esac
echo "Terminado: $fase"
