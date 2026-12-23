#!/usr/bin/env bash
# Copia al clon del repositorio público (tfm_facial_exp_imx500) el código y los resultados ligeros de la carpeta del
# TFM y hace un commit local. No publica nada hasta que se pida con «publicar».
#
# Uso (WSL, con la carpeta efficientface_abaw8 como carpeta actual):
#   bash sincronizar_repositorio.sh            # copia, comprueba y hace un commit local
#   bash sincronizar_repositorio.sh publicar   # vuelve a comprobar los commits pendientes y hace git push
#
# Qué copia, con la misma estructura que la carpeta del TFM:
#   - efficientface_abaw8/ y ddamfn_abaw8/: el código y los textos de la carpeta (.py .sh .md .txt .diff .log .json
#     .csv, sin subcarpetas; en efficientface_abaw8, también referencia_original/) y los resultados ligeros de
#     resultados/ (.json .md .csv .log .txt .png .pdf .xml .pbtxt).
#   - tfm_facial_imx500/: solo los archivos que el repositorio ya tiene y que han cambiado en la carpeta del TFM.
# Qué no copia nunca: pesos (.pt .pth), predicciones (.npz), modelos (.onnx, packerOut.zip, network.rpk), .tar, .bin,
# tensores ni recortes de caras (Aff-Wild2, uso académico), datasets/, pesos_terceros/ ni el código de DDAMFN de sus
# autores (no está en ddamfn_abaw8/). Esos archivos se guardan aparte, en una copia privada.
# sensor_pi/ lo gestiona pc_sensor.sh (repositorio/publicar), que comprueba su manifiesto: aquí no se toca.
set -euo pipefail

REPO=${REPO:-$HOME/tfm_facial_exp_imx500}
TFM=$(cd .. && pwd)
CARPETAS=(efficientface_abaw8 ddamfn_abaw8)
COMUNES=(abaw.py metricas.py modelo_facial.py)    # deben ser idénticos en las tres carpetas (cuantizar_modelo.py)
EXT_CODIGO='py|sh|md|txt|diff|log|json|csv'
EXT_LIGERAS='json|md|csv|log|txt|png|pdf|xml|pbtxt'
PROHIBIDAS='\.(pt|pth|ckpt|npz|npy|onnx|zip|rpk|tar|bin|h5)$'
LIMITE=52428800                                    # 50 MB: GitHub avisa por encima y rechaza a partir de 100 MB

comprobar_clon() {
  if ! git -C "$REPO" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "ERROR: no hay un clon de git en $REPO (o usa REPO=<ruta> bash sincronizar_repositorio.sh)" >&2
    exit 1
  fi
}

# Comprueba una lista de rutas del clon (una por línea): nada que no deba publicarse
revisar() {
  local malas f grandes=""
  malas=$(printf '%s\n' "$1" | grep -E "(^|/)(tensores|datasets|pesos_terceros|__pycache__)/|$PROHIBIDAS" || true)
  malas+=$'\n'$(printf '%s\n' "$1" | grep -iE '\.(png|jpe?g|bmp|webp|gif)$' \
                | grep -vE '^(efficientface_abaw8|ddamfn_abaw8|tfm_facial_imx500)/resultados/' || true)
  malas=$(printf '%s\n' "$malas" | sed '/^$/d')
  if [ -n "$malas" ]; then
    echo "ERROR: estos archivos no deben publicarse (pesos, predicciones, modelos, tensores o imágenes fuera de resultados/):" >&2
    printf '%s\n' "$malas" >&2
    return 1
  fi
  while IFS= read -r f; do
    [ -n "$f" ] && [ -f "$REPO/$f" ] && [ "$(stat -c %s "$REPO/$f")" -gt "$LIMITE" ] && grandes+="$f"$'\n'
  done <<< "$1"
  if [ -n "$grandes" ]; then echo "ERROR: archivos de más de 50 MB:" >&2; printf '%s' "$grandes" >&2; return 1; fi
}

# Deja el clon como estaba (antes de copiar estaba limpio, así que solo se pierde lo copiado)
deshacer() {
  git -C "$REPO" reset -q --hard
  git -C "$REPO" clean -qfd
  echo "Copia deshecha: el clon queda como estaba." >&2
  exit 1
}

# copiar <carpeta del TFM> <ruta relativa…>: copia conservando la ruta, sin borrar nada en el clon
copiar() {
  local carpeta=$1 f
  shift
  for f in "$@"; do
    mkdir -p "$REPO/$carpeta/$(dirname "$f")"
    cp -p "$TFM/$carpeta/$f" "$REPO/$carpeta/$f"
    case "$f" in *.sh) chmod 755 "$REPO/$carpeta/$f" ;; *) chmod 644 "$REPO/$carpeta/$f" ;; esac
  done
}

sincronizar() {
  comprobar_clon
  if [ -z "$(git -C "$REPO" config user.email)" ] && [ -z "${GIT_AUTHOR_EMAIL:-}" ]; then
    echo "ERROR: configura git antes: git config --global user.name \"Tu nombre\"; git config --global user.email <correo>" >&2
    exit 1
  fi
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "ERROR: el clon tiene cambios sin guardar; revísalos (git -C $REPO status) antes de seguir." >&2
    exit 1
  fi
  echo "Trayendo lo último de GitHub (git pull --ff-only)…"
  git -C "$REPO" pull -q --ff-only
  local c f lista=()
  # 1 y 2. Código y resultados ligeros de cada carpeta de modelo
  for c in "${CARPETAS[@]}"; do
    [ -d "$TFM/$c" ] || { echo "AVISO: no existe $TFM/$c; se omite"; continue; }
    lista=()
    mapfile -d '' -t lista < <(cd "$TFM/$c" && {
      find . -maxdepth 1 -type f -regextype posix-extended -regex ".*\.($EXT_CODIGO)$" -printf '%P\0'
      [ -d referencia_original ] && find referencia_original -type f -not -path '*/__pycache__/*' -print0
      [ -d resultados ] && find resultados -type f -regextype posix-extended -regex ".*\.($EXT_LIGERAS)$" -print0
    })
    copiar "$c" "${lista[@]}"
    echo "$c: ${#lista[@]} archivos de código y resultados ligeros revisados"
  done
  # 3. tfm_facial_imx500: solo lo que el repositorio ya tiene y ha cambiado en la carpeta del TFM
  local n=0
  while IFS= read -r -d '' f; do
    [ -f "$TFM/$f" ] || continue
    if ! cmp -s "$TFM/$f" "$REPO/$f"; then cp -p "$TFM/$f" "$REPO/$f"; n=$((n + 1)); fi
  done < <(git -C "$REPO" ls-files -z -- tfm_facial_imx500)
  echo "tfm_facial_imx500: $n archivos ya publicados han cambiado"
  # 4. Módulos comunes idénticos en las tres carpetas
  for f in "${COMUNES[@]}"; do
    for c in "${CARPETAS[@]}"; do
      if [ -f "$REPO/$c/$f" ] && ! cmp -s "$REPO/$c/$f" "$REPO/tfm_facial_imx500/$f"; then
        echo "ERROR: $f difiere entre $c/ y tfm_facial_imx500/ en el clon" >&2
        deshacer
      fi
    done
  done
  # 5. Commit local, solo si todo lo añadido o cambiado puede publicarse
  git -C "$REPO" add -A
  revisar "$(git -C "$REPO" diff --cached --name-only --diff-filter=AM)" || deshacer
  if git -C "$REPO" diff --cached --quiet; then
    echo "Sin cambios: el repositorio ya tiene todo lo que hay en la carpeta del TFM."
    return 0
  fi
  echo "Cambios por carpeta (A = nuevo, M = modificado):"
  git -C "$REPO" diff --cached --name-status | awk '{split($2, p, "/"); n[$1 " " p[1]]++} END {for (k in n) print "  " k ": " n[k]}' | sort
  git -C "$REPO" commit -q -m "Código y resultados ligeros: época final, contrastes A–D y PTQ de las versiones nuevas ($(date -I))"
  git -C "$REPO" log --oneline -1
  echo "Revisa la lista completa con: git -C $REPO show --stat HEAD | less"
  echo "Para publicarlo: bash sincronizar_repositorio.sh publicar"
}

publicar() {
  comprobar_clon
  git -C "$REPO" fetch -q origin
  if [ -z "$(git -C "$REPO" log --oneline '@{u}..HEAD')" ]; then echo "No hay commits pendientes de publicar"; return 0; fi
  revisar "$(git -C "$REPO" diff -M --name-only --diff-filter=AM '@{u}..HEAD')"
  git -C "$REPO" log --oneline '@{u}..HEAD'
  git -C "$REPO" push
}

case "${1:-sincronizar}" in
  sincronizar) sincronizar ;;
  publicar) publicar ;;
  *) echo "Uso: bash sincronizar_repositorio.sh [sincronizar|publicar]" >&2; exit 1 ;;
esac
