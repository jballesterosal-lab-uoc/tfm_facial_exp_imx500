#!/usr/bin/env bash
# Evaluación de ptq_mse en el IMX500, lado de la Raspberry Pi (Pi 5 + AI Camera). Se ejecuta en la Pi, desde
# efficientface_abaw8 en el clon del repositorio (~/tfm_facial_exp_imx500), con el python3 del sistema
# (python3-picamera2 de apt). Trabaja sobre sensor_pi/ y usa los scripts de ../tfm_facial_imx500/cuantizacion y
# resumir_sensor.py del propio repositorio. Los tensores llegan aparte, en un USB:
#   tar -xf <USB>/sensor_pi_tensores.tar -C ~/tfm_facial_exp_imx500/efficientface_abaw8/sensor_pi
# El de DDAMFN (sensor_pi_tensores_ddamfn_affectnet8.tar) trae también su packerOut.zip, que no se publica.
#
# Modelos: los que haya en sensor_pi/modelos/. SOLO=<expresión regular> limita la orden a algunos:
#   SOLO=ddamfn bash pi_sensor.sh inyeccion
# SOLO no afecta a analizar cuando resume: comparar_sensor.py solo se repite para esos modelos, pero el resumen incluye
# todos los que ya estén analizados.
#
#   bash pi_sensor.sh comprobar   # kernel y módulos, bypass-cache, Picamera2 con inyección, cámara, archivos íntegros
#   bash pi_sensor.sh instalar    # packerOut.zip -> network.rpk con imx500-package (como en el piloto) y huellas
#   bash pi_sensor.sh humo        # 10 s en vivo por modelo: la red carga y responde
#   bash pi_sensor.sh inyeccion   # 2 ejecuciones del subconjunto por modelo (unos 50 min cada una); reanudable
#   bash pi_sensor.sh vivo        # 3 ejecuciones de 60 s en vivo por modelo, con la misma escena fija (a 12 fps, en
#                                 # resultados/vivo; con FPS=30, en resultados/vivo_30fps)
#   bash pi_sensor.sh demo        # 30 s con vista previa y recorte centrado, para una cara (solo cualitativo)
#   bash pi_sensor.sh analizar    # comparar_sensor.py por modelo y resumen de los dos (analisis/resumen_sensor.md)
#   bash pi_sensor.sh subir       # git add/commit/push de resultados/ y analisis/ (en el PC: pc_sensor.sh recoger)
#   bash pi_sensor.sh estado      # qué está hecho
#
# Variables opcionales: MODULOS (modulos.sh del kit imx500_patch; por defecto ~/imx500_patch/modulos.sh),
# KERNEL_ESPERADO (6.18.60+rpt-rpi-2712), EJECUCIONES ("01 02"), FPS (12), REANUDACIONES (30; el 11/12, con 3,
# la primera ejecución se detuvo 4 veces por fotogramas perdidos tras 20 reintentos; reanudar, que reinicia la
# cámara, permitió seguir avanzando).
# Cada orden se puede repetir: lo terminado se omite y una inyección cortada se reanuda donde se quedó.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d sensor_pi ]; then echo "No encuentro sensor_pi/ junto a pi_sensor.sh: ¿git pull?" >&2; exit 1; fi
cd sensor_pi
CUANT=../../tfm_facial_imx500/cuantizacion   # scripts de la cadena del 28/11 (mismos SHA-256 que en el manifiesto)
SOLO=${SOLO:-}
MODELOS=()
for d in modelos/*/; do
  d=$(basename "$d")
  if [ -z "$SOLO" ] || [[ "$d" =~ $SOLO ]]; then MODELOS+=("$d"); fi
done
if [ ${#MODELOS[@]} -eq 0 ]; then echo "Ningún modelo de sensor_pi/modelos/ coincide con SOLO=$SOLO" >&2; exit 1; fi
KERNEL_ESPERADO=${KERNEL_ESPERADO:-6.18.60+rpt-rpi-2712}
MODULOS=${MODULOS:-$HOME/imx500_patch/modulos.sh}
read -r -a EJECUCIONES <<< "${EJECUCIONES:-01 02}"
FPS=${FPS:-12}
REANUDACIONES=${REANUDACIONES:-30}
R=resultados
VIVO="$R/vivo"
if [ "$FPS" != 12 ]; then VIVO="$R/vivo_${FPS}fps"; fi

registrar_entorno() {
  mkdir -p "$R"
  local f="$R/entorno_$(date +%Y%m%d_%H%M%S).txt"
  {
    date -Is
    uname -a
    if [ -r /proc/device-tree/model ]; then tr -d '\0' < /proc/device-tree/model; echo; fi
    grep -n -E 'imx500|camera_auto_detect' /boot/firmware/config.txt 2>/dev/null || true
    dpkg-query -W -f='${Package} ${Version}\n' python3-picamera2 python3-libcamera 'imx500-*' 'libcamera0*' \
      'rpicam-apps*' 2>/dev/null || true
    python3 -c "import numpy; print('numpy', numpy.__version__)" || true
  } > "$f"
  echo "Entorno guardado en $f"
}

comprobar() {
  local fallos=0 k
  k=$(uname -r)
  if [ "$k" = "$KERNEL_ESPERADO" ]; then echo "OK    kernel $k"
  else echo "AVISO kernel $k (se esperaba $KERNEL_ESPERADO): los módulos parcheados pueden no estar cargados"; fallos=1; fi
  if [ -f "$MODULOS" ]; then
    echo "----- $MODULOS comprobar"
    (cd "$(dirname "$MODULOS")" && bash "$(basename "$MODULOS")" comprobar) || fallos=1
    echo "-----"
  else
    echo "AVISO no encuentro $MODULOS: define MODULOS=<ruta de modulos.sh> o comprueba los módulos a mano"; fallos=1
  fi
  if grep -Eq '^[[:space:]]*dtoverlay=imx500.*bypass-cache' /boot/firmware/config.txt 2>/dev/null; then echo "OK    dtoverlay=imx500 con bypass-cache"
  else echo "FALLO falta bypass-cache en la línea dtoverlay=imx500 de /boot/firmware/config.txt"; fallos=1; fi
  if python3 - <<'PY'
import inspect
try:
    from picamera2.devices.imx500 import IMX500
except ImportError as e:
    print(f"FALLO no se puede importar Picamera2 ({e}): instala python3-picamera2 e imx500-all")
    raise SystemExit(1)
apis = ("_IMX500__set_input_tensor", "_IMX500__get_output_tensor_info", "get_injection_cmp_frm")
ok = "tensor_injection" in str(inspect.signature(IMX500)) and all(hasattr(IMX500, a) for a in apis)
print("OK    Picamera2 con las APIs de inyección" if ok else "FALLO esta Picamera2 no tiene las APIs de inyección")
raise SystemExit(0 if ok else 1)
PY
  then :; else fallos=1; fi
  if command -v imx500-package > /dev/null; then echo "OK    imx500-package"
  else echo "FALLO falta imx500-package (paquete imx500-tools)"; fallos=1; fi
  if command -v rpicam-hello > /dev/null; then
    local camaras; camaras=$(rpicam-hello --list-cameras 2>&1 || true)   # sin tubería: con pipefail, grep -q daba falsos FALLO
    if grep -qi imx500 <<< "$camaras"; then echo "OK    cámara IMX500 detectada"
    else echo "FALLO rpicam-hello no lista la cámara IMX500 (conector, cable, config.txt)"; fallos=1; fi
  fi
  local m patron
  for m in "${MODELOS[@]}"; do
    if ! compgen -G "paquetes/$m/tensores/*.bin" > /dev/null || [ ! -e "modelos/$m/packerOut.zip" ]; then
      echo "FALLO $m: faltan los tensores o packerOut.zip: tar -xf <USB>/<archivo .tar> -C $PWD"; fallos=1
    fi
  done
  # Del manifiesto se comprueban los scripts y los modelos elegidos (con SOLO, no hacen falta los tensores del resto)
  patron=$(printf '|%s' "${MODELOS[@]}")
  if grep -E "  (\.\./|(modelos|paquetes)/(${patron:1})/)" MANIFIESTO.sha256 | sha256sum -c --quiet -; then
    echo "OK    archivos idénticos a los del PC (MANIFIESTO.sha256; modelos: ${MODELOS[*]})"
  else echo "FALLO hay archivos distintos de los del PC o que faltan: git pull y vuelve a extraer el tar del USB"; fallos=1; fi
  echo "Espacio libre: $(df -h . | awk 'NR==2{print $4}')"
  registrar_entorno
  if [ "$fallos" -eq 0 ]; then echo "Todo correcto"; else echo "Revisa los avisos antes de seguir"; fi
  return "$fallos"
}

instalar() {
  for m in "${MODELOS[@]}"; do
    local d="modelos/$m"
    if [ -e "$d/network.rpk" ]; then
      echo "$m: network.rpk ya existe"
    else
      echo "=== $m: imx500-package"
      imx500-package -i "$d/packerOut.zip" -o "$d" -f "$d/input_format.json" 2>&1 | tee "$d/imx500-package.log"
    fi
    (cd "$d" && sha256sum packerOut.zip network.rpk | tee huellas.sha256)
  done
}

vivo_una() {  # vivo_una <modelo> <segundos> <salida> [opciones de prueba_en_vivo.py]
  local m=$1 s=$2 out=$3
  shift 3
  python3 "$CUANT/prueba_en_vivo.py" --model "modelos/$m/network.rpk" --etiquetas "modelos/$m/etiquetas.txt" \
    --segundos "$s" --fps "$FPS" --salida "$out" "$@"
}

humo() {
  mkdir -p "$VIVO"
  for m in "${MODELOS[@]}"; do
    echo "=== $m: prueba de humo (10 s)"
    vivo_una "$m" 10 "$VIVO/${m}_humo_$(date +%Y%m%d_%H%M%S).json"
  done
}

estado_json() {
  python3 -c "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8')).get('status', 'sin estado'))" \
    "$1" 2>/dev/null || echo "ilegible"
}

inyeccion() {
  for m in "${MODELOS[@]}"; do
    mkdir -p "$R/$m"
    for i in "${EJECUCIONES[@]}"; do
      local out="$R/$m/resultado_sensor_$i.json" intento
      for ((intento = 0; intento <= REANUDACIONES; intento++)); do
        local extra=()
        if [ -e "$out" ]; then
          local st
          st=$(estado_json "$out")
          if [ "$st" = complete ]; then echo "$m $i: completa"; break; fi
          if [ "$st" = ilegible ]; then
            echo "$m $i: $out no se puede leer; renómbralo y vuelve a lanzar" >&2; return 1
          fi
          echo "$m $i: estado «$st», se reanuda"
          extra=(--continuar)
        fi
        echo "=== $m, ejecución $i ($(date -Is))"
        if { time python3 "$CUANT/evaluar_test_sensor.py" --model "modelos/$m/network.rpk" --test "paquetes/$m" \
               --output "$out" "${extra[@]}" ; } 2>&1 | tee -a "$R/$m/evaluacion_$i.log"; then
          continue  # la siguiente vuelta ve el estado complete y sale
        fi
        echo "$m $i: el evaluador se detuvo (intento $((intento + 1)) de $((REANUDACIONES + 1)))" >&2
        sleep 10
      done
      if [ "$(estado_json "$out")" != complete ]; then
        echo "$m $i: sin terminar tras $((REANUDACIONES + 1)) intentos; mira $R/$m/evaluacion_$i.log" >&2
        return 1
      fi
    done
  done
}

vivo() {
  mkdir -p "$VIVO"
  for m in "${MODELOS[@]}"; do
    for i in 1 2 3; do
      local out="$VIVO/${m}_escena_$i.json"
      if [ -e "$out" ]; then echo "$out ya existe, se omite"; continue; fi
      echo "=== $m: en vivo $i de 3 (60 s, FrameRate $FPS)"
      vivo_una "$m" 60 "$out"
    done
  done
}

demo() {
  mkdir -p "$R/vivo"
  local m=${1:-${MODELOS[0]}}
  vivo_una "$m" 30 "$R/vivo/${m}_demo_$(date +%Y%m%d_%H%M%S).json" --roi-centro 0.4 --preview
}

analizar() {
  mkdir -p analisis
  for m in "${MODELOS[@]}"; do
    local res=("$R/$m"/resultado_sensor_*.json)
    if [ ! -e "${res[0]}" ]; then echo "$m: no hay resultados del sensor" >&2; return 1; fi
    echo "=== $m"
    PYTHONPATH="$CUANT" python3 "$CUANT/comparar_sensor.py" --paquete "paquetes/$m" --sensor "${res[@]}" \
      --n-boot 10000 --salida "analisis/${m}_comparacion_sensor.json"
  done
  PYTHONPATH="$CUANT" python3 ../resumir_sensor.py --sensor-pi . --output analisis/resumen_sensor
}

subir() {
  if ! git rev-parse --is-inside-work-tree > /dev/null 2>&1; then echo "Esta carpeta no es un repositorio git" >&2; return 1; fi
  if [ -z "$(git config user.email)" ] && [ -z "${GIT_AUTHOR_EMAIL:-}" ]; then
    echo "Configura git antes: git config --global user.name \"Tu nombre\"; git config --global user.email <correo>" >&2
    return 1
  fi
  if grep -q '/tensores/' <<< "$(git ls-files --others --exclude-standard)"; then
    echo "Hay tensores sin ignorar: revisa .gitignore antes de subir" >&2; return 1
  fi
  local rutas=(resultados)
  [ -d analisis ] && rutas+=(analisis)
  compgen -G "modelos/*/huellas.sha256" > /dev/null && rutas+=(modelos/*/huellas.sha256)
  git add "${rutas[@]}"
  # el repositorio es público
  if grep -qE '(^|/)tensores/|\.(bin|tar|rpk)$|packerOut\.zip$' <<< "$(git diff --cached --name-only)"; then
    git reset -q; echo "ERROR: había tensores, modelos o archivos .bin/.tar preparados para subir; no se sube nada" >&2; return 1
  fi
  if git diff --cached --quiet; then echo "Sin cambios que subir"
  else git commit -q -m "Resultados del sensor ($(hostname), $(date -Is))" && git log --oneline -1; fi
  git pull -q --rebase --autostash   # por si el PC ha publicado algo después de clonar
  git push
}

estado() {
  for m in "${MODELOS[@]}"; do
    printf '%s: network.rpk %s\n' "$m" "$([ -e "modelos/$m/network.rpk" ] && echo sí || echo no)"
    for i in "${EJECUCIONES[@]}"; do
      local out="$R/$m/resultado_sensor_$i.json"
      if [ -e "$out" ]; then
        python3 - "$out" "paquetes/$m/test.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"  {sys.argv[1]}: {r.get('status')} · {len(r.get('samples', []))}/{r.get('expected_sample_count')} muestras"
      + (f" · F1 {r['metrics']['f1_macro']:.4f}" if "metrics" in r else ""))
if r.get("samples"):   # control rápido durante la inyección: ¿el sensor predice lo mismo que el ONNX?
    ref = {s["image_id"]: s for s in json.load(open(sys.argv[2], encoding="utf-8"))["samples"]}
    n = len(r["samples"])
    igual = sum(s["predicted_index"] == ref[s["image_id"]]["ptq_onnx"]["predicted_index"] for s in r["samples"])
    print(f"    misma predicción que ptq_onnx: {igual}/{n} ({100 * igual / n:.1f} %)")
PY
      else echo "  $out: sin empezar"; fi
    done
    printf '  en vivo a 12 fps: %s de 3; a 30 fps: %s de 3\n' "$(find "$R/vivo" -name "${m}_escena_*.json" 2>/dev/null | wc -l)" \
      "$(find "$R/vivo_30fps" -name "${m}_escena_*.json" 2>/dev/null | wc -l)"
  done
}

case "${1:-}" in
  comprobar) comprobar ;;
  instalar) instalar ;;
  humo) humo ;;
  inyeccion) inyeccion ;;
  vivo) vivo ;;
  demo) shift; demo "$@" ;;
  analizar) analizar ;;
  subir) subir ;;
  estado) estado ;;
  *) echo "Uso: bash pi_sensor.sh comprobar|instalar|humo|inyeccion|vivo|demo [modelo]|analizar|subir|estado" >&2
     exit 1 ;;
esac
