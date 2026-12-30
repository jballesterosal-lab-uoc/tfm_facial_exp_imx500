#!/usr/bin/env bash
# Evaluación de ptq_mse en el IMX500, lado del PC (WSL, con el entorno activado, desde efficientface_abaw8).
# Va al sensor ptq_mse con la calibración 42 de la semilla 42 de cada modelo (decisión del 10/12/2026).
# El PC prepara y publica; la instalación, las pruebas y el análisis se hacen en la Raspberry Pi (pi_sensor.sh).
#
#   bash pc_sensor.sh preparar [modelo…]    # crea o completa sensor_pi/ (paquetes de inyección, modelos, manifiesto)
#                                   # por defecto, efficientface y mobilenetv2; también ddamfn_affectnet8 y
#                                   # efficientface_affectnet8 (comparación ampliada, 26/12/2026)
#   bash pc_sensor.sh repositorio   # copia el código de efficientface_abaw8 y sensor_pi/ al clon y hace commit local
#   bash pc_sensor.sh publicar      # comprueba los commits pendientes y hace git push
#   bash pc_sensor.sh empaquetar [modelo…]  # .tar para el USB: tensores y modelos que no se publican. Sin modelos,
#                                   # todo (sensor_pi_tensores.tar); con ellos, solo esos
#   bash pc_sensor.sh recoger       # git pull y copia de los resultados de la Pi a sensor_pi/ (carpeta local)
#
# Repositorio: el público tfm_facial_exp_imx500, clonado en $REPO (por defecto ~/tfm_facial_exp_imx500). Su
# estructura es la de la carpeta TFM: tfm_facial_imx500/ (línea base) y efficientface_abaw8/ al lado, con
# sensor_pi/ dentro. Así las rutas relativas (../tfm_facial_imx500/...) valen igual en el PC, en el clon y en
# la Pi. La primera vez, repositorio mueve el contenido de la raíz a tfm_facial_imx500/ (commit aparte).
#
# Los tensores (paquetes/*/tensores/) son recortes de caras de Aff-Wild2: no entran nunca en el repositorio y
# van a la Pi en un USB. repositorio y publicar se detienen si encuentran tensores, archivos .bin o .tar,
# imágenes fuera de efficientface_abaw8/resultados/ o archivos de más de 50 MB.
#
# Las rutas de los datos son las de lanzar_ptq.sh (variables particiones, expr y recortes). preparar usa
# preparar_subconjunto_sensor.py (cadena del 28/11) sin cambios: 2.400 fotogramas del test en proporción a cada
# clase con un mínimo de 150, semilla 42, bytes en orden CHW (el del paquete del piloto) y referencias fp32,
# ptq_torch y ptq_onnx. Todos los modelos comparten fotogramas, y los que tienen la misma resolución de entrada,
# también bytes (160 × 160 en MobileNetV2 y EfficientFace; 112 × 112 en DDAMFN); preparar lo comprueba.
#
# Segunda variante de DDAMFN en el sensor (decisión del 29/12/2026, antes de inyectarla): VARIANTE=mp_w50_gptq_s42, precisión
# mixta de 4 bits de media con GPTQ. Se eligió por tener el mayor F1 macro en la validación propia entre las variantes
# desplegables de DDAMFN (AffectNet-8) s42, no por el test. La principal sigue siendo ptq_mse_s42.
#   VARIANTE=mp_w50_gptq_s42 bash pc_sensor.sh preparar ddamfn_affectnet8     # unas 2 h; no a la vez que la PTQ
#   VARIANTE=mp_w50_gptq_s42 bash pc_sensor.sh empaquetar ddamfn_affectnet8   # .tar solo con esa variante
# En la Pi, SOLO=mp_w50_gptq limita las órdenes a esa variante (SOLO=ddamfn cogería las dos).
#
# DDAMFN (AffectNet-8): VARIANTE=mp_w75_s42 si ptq_mse no cabe en la cámara. Su referencia ONNX tarda unos 3,3 s por
# fotograma de uno en uno (unas 2,5 h); se intenta en lotes de LOTE_ONNX_DDAMFN (32), que solo se usan si dan
# exactamente lo mismo. No lo prepares mientras corre la PTQ: la RAM va al límite y la PTQ reescribe pred_test.npz.
#
# Los modelos que parten de pesos de terceros derivados de MS-Celeb-1M (DDAMFN y EfficientFace con AffectNet-8) no se
# publican: su packerOut.zip va a la Pi en el .tar, con los tensores, y repositorio y publicar lo bloquean.
set -euo pipefail
cd "$(dirname "$0")"
particiones="${particiones:-../tfm_facial_imx500/datos_abaw_v2/particiones.json}"
expr="${expr:-../datasets/ABAW_8th/8th_ABAW_Annotations/8th_ABAW_Annotations/EXPR_Recognition_Challenge}"
recortes="${recortes:-$HOME/datasets/abaw8_alineados}"
export TORCH_HOME="${TORCH_HOME:-/tmp/tfm-abaw8-torch}"
VARIANTE_PEDIDA=${VARIANTE:-}      # vacía si no se indica: empaquetar incluye entonces todas las variantes
VARIANTE=${VARIANTE:-ptq_mse_s42}
DESTINO=sensor_pi
TAR=${TAR:-}
LOTE_ONNX_DDAMFN=${LOTE_ONNX_DDAMFN:-32}
REPO=${REPO:-$HOME/tfm_facial_exp_imx500}
CUANT=../tfm_facial_imx500/cuantizacion
export PYTHONPATH="$CUANT:../tfm_facial_imx500${PYTHONPATH:+:$PYTHONPATH}"
MODELOS=(efficientface mobilenetv2)      # los de preparar sin argumentos
CONOCIDOS=(efficientface mobilenetv2 efficientface_affectnet8 ddamfn_affectnet8)
PRIVADOS='(^|/)modelos/(ddamfn|efficientface_affectnet8)_[^/]*/packerOut\.zip$'   # rutas que no se publican
# Scripts que usa la Pi, con su ruta relativa a sensor_pi/ (la misma en el PC, en el clon y en la Pi)
SCRIPTS_PI=(../pi_sensor.sh ../resumir_sensor.py
            ../../tfm_facial_imx500/cuantizacion/evaluar_test_sensor.py
            ../../tfm_facial_imx500/cuantizacion/prueba_en_vivo.py
            ../../tfm_facial_imx500/cuantizacion/comparar_sensor.py
            ../../tfm_facial_imx500/cuantizacion/metricas_ptq.py)
# Módulos que cuantizar_modelo.py exige idénticos en las dos carpetas
COMUNES=(abaw.py metricas.py modelo_facial.py)
# Resultados ligeros de efficientface_abaw8 que se publican (sin pesos, ONNX, predicciones ni paquetes)
EXT_LIGERAS='json|md|csv|log|txt|png|pdf|xml|pbtxt'
PRIVADOS_MANIFIESTO='  modelos/(ddamfn|efficientface_affectnet8)_[^/]*/packerOut\.zip$'   # los mismos, en el manifiesto

comprobar_nombres() {  # comprobar_nombres <modelo…>: todos conocidos
  local m
  for m in "$@"; do
    if [[ " ${CONOCIDOS[*]} " != *" $m "* ]]; then echo "Modelo desconocido: $m (usa ${CONOCIDOS[*]})" >&2; exit 1; fi
  done
}

carpeta_ptq() {  # carpeta_ptq <modelo>: PTQ de la semilla 42, época 10
  case "$1" in
    ddamfn_*) echo "../ddamfn_abaw8/resultados/ptq/${1}_s42_e10" ;;
    *) echo "resultados/ptq/${1}_s42_e10" ;;
  esac
}

preparar() {
  if [ "$#" -gt 0 ]; then comprobar_nombres "$@"; MODELOS=("$@"); fi
  mkdir -p "$DESTINO"/{modelos,paquetes}
  for m in "${MODELOS[@]}"; do
    local run nombre="${m}_${VARIANTE}" lote_onnx=1
    run=$(carpeta_ptq "$m")
    if [[ "$m" == ddamfn_* ]]; then lote_onnx=$LOTE_ONNX_DDAMFN; fi
    local paquete="$DESTINO/paquetes/$nombre" modelo="$DESTINO/modelos/$nombre"
    if [ ! -e "$run/$VARIANTE/conversor/packerOut.zip" ]; then
      echo "Falta $run/$VARIANTE/conversor/packerOut.zip" >&2; exit 1
    fi
    if [ -e "$paquete/test.json" ]; then
      echo "$nombre: el paquete ya existe, se conserva"
    else
      echo "=== $nombre: paquete de inyección ($(date -Is))"
      python -u "$CUANT/preparar_subconjunto_sensor.py" --run "$run" --variante "$VARIANTE" \
        --partitions "$particiones" --expr-root "$expr" \
        --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
        --salida "$paquete" --disposicion chw --n 2400 --min-por-clase 150 --semilla 42 --onnx \
        --lote-onnx "$lote_onnx" \
        2>&1 | tee "$DESTINO/preparar_${nombre}.log"
    fi
    mkdir -p "$modelo"
    cp "$run/$VARIANTE/conversor/packerOut.zip" "$modelo/"
    # input_format.json idéntico al del piloto (imx500-package -f): entrada RGB
    printf '[\n  {"ordinal": 0, "format": "RGB"}\n]\n' > "$modelo/input_format.json"
    python - "$run" "$VARIANTE" "$paquete" "$modelo" <<'PY'
import hashlib, json, sys
from pathlib import Path
run, variante, paquete, modelo = (Path(a) for a in sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
etiquetas = json.loads((paquete / "test.json").read_text(encoding="utf-8"))["labels"]
(modelo / "etiquetas.txt").write_text("\n".join(etiquetas) + "\n", encoding="utf-8")
origen = json.loads((run / "origen_ptq.json").read_text(encoding="utf-8"))
info = json.loads((run / variante.name / "info_cuantizacion.json").read_text(encoding="utf-8"))
informe = next((run / variante.name / "conversor").glob("*MemoryReport.json"))
memoria = json.loads(informe.read_text(encoding="utf-8"))
memoria = memoria.get("Memory Report", memoria)
datos = {"ejecucion_ptq": str(run), "variante": variante.name, "ejecucion_fp32": origen["ejecucion_fp32"],
         "checkpoint_sha256": origen["checkpoint_sha256"],
         "packerOut_sha256": sha(modelo / "packerOut.zip"), "onnx_sha256": sha(run / variante.name / "modelo.onnx"),
         "conversor": info.get("conversor", {}).get("codigo_salida"),
         "bits": {k: info.get("bits", {}).get(k) for k in ("parametros_por_bits", "activaciones_por_bits",
                                                           "parametros_no_cuantizados", "bytes_pesos_teoricos")},
         "memoria": {k: memoria.get(k) for k in ("Memory Usage", "Total Memory Available On Chip", "Fit In Chip",
                                                 "Runtime Memory Physical Size")},
         "f1_test_completo_pc": info.get("f1_test"), "etiquetas": etiquetas}
if datos["packerOut_sha256"] != sha(run / variante.name / "conversor" / "packerOut.zip"):
    raise SystemExit("La copia de packerOut.zip no coincide con la del conversor")
(modelo / "origen.json").write_text(json.dumps(datos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"{modelo.name}: packerOut {datos['packerOut_sha256'][:12]}…, memoria {datos['memoria']['Memory Usage']}")
PY
  done
  python - "$DESTINO/paquetes" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])   # todos los paquetes de sensor_pi/, no solo los preparados ahora
paquetes = {f.parent.name: json.loads(f.read_text(encoding="utf-8")) for f in sorted(base.glob("*/test.json"))}
nombres = list(paquetes)
claves = ("image_id", "expected_index", "video", "frame", "grupo")
filas = {n: [tuple(s[k] for k in claves) for s in p["samples"]] for n, p in paquetes.items()}
huellas = {n: [s["tensor_sha256"] for s in p["samples"]] for n, p in paquetes.items()}
por_tam = {}   # tamaño de entrada -> primer paquete con ese tamaño
for n in nombres:
    if filas[n] != filas[nombres[0]]:
        raise SystemExit(f"{n}: los fotogramas no coinciden con {nombres[0]}")
    ref = por_tam.setdefault(tuple(paquetes[n]["input_shape_chw"]), n)
    if huellas[n] != huellas[ref]:
        raise SystemExit(f"{n}: los bytes no coinciden con {ref}, que tiene la misma resolución de entrada")
for n, p in paquetes.items():
    r = p["reference_metrics"]
    print(f"{n}: {len(p['samples'])} fotogramas; F1 macro en el subconjunto (PC): "
          + ", ".join(f"{k} {v['f1_macro']:.4f}" for k, v in r.items()))
print(f"Los {len(nombres)} paquetes tienen los mismos fotogramas y, con la misma resolución de entrada, los mismos bytes ("
      + ", ".join(f"{t[1]} × {t[2]}: {sum(tuple(p['input_shape_chw']) == t for p in paquetes.values())}" for t in por_tam) + ")")
PY
  for s in scripts pi_sensor.sh; do  # restos de la versión anterior (copias): ya no se usan
    [ -e "$DESTINO/$s" ] && echo "AVISO $DESTINO/$s es de la versión anterior y ya no se usa: bórralo" >&2
  done
  # Manifiesto: modelos y paquetes (tensores incluidos) y los scripts de la Pi, con rutas relativas a sensor_pi/
  (cd "$DESTINO" && { find modelos paquetes -type f -print; printf '%s\n' "${SCRIPTS_PI[@]}"; } | LC_ALL=C sort \
     | tr '\n' '\0' | xargs -0 sha256sum > MANIFIESTO.sha256)
  echo "Manifiesto: $(wc -l < "$DESTINO/MANIFIESTO.sha256") archivos · tamaño: $(du -sh "$DESTINO" | cut -f1)"
}

comprobar_clon() {
  if ! git -C "$REPO" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
    echo "No hay un clon del repositorio en $REPO. Clónalo una vez:" >&2
    echo "  git clone https://github.com/jballesterosal-lab-uoc/tfm_facial_exp_imx500.git $REPO" >&2
    exit 1
  fi
  echo "Clon: $REPO ($(git -C "$REPO" remote get-url origin 2>/dev/null || echo 'sin remoto'))"
}

# Revisa una lista de rutas (relativas a la raíz del clon) y falla si alguna no debe publicarse
revisar_rutas() {
  local malas tens imgs
  tens=$(printf '%s\n' "$1" | grep -E "(^|/)tensores/|\.(bin|tar)\$|$PRIVADOS" || true)
  imgs=$(printf '%s\n' "$1" | grep -iE '\.(png|jpe?g|bmp|webp)$' \
         | grep -vE '^(efficientface_abaw8|tfm_facial_imx500)/resultados/' || true)
  malas=$(printf '%s\n%s\n' "$tens" "$imgs" | sed '/^$/d')
  if [ -n "$malas" ]; then
    echo "ERROR: estos archivos no deben publicarse (tensores, .bin, .tar, modelos con pesos de terceros o imágenes fuera de resultados/):" >&2
    echo "$malas" >&2
    return 1
  fi
  local f grandes=""
  while IFS= read -r f; do
    [ -n "$f" ] && [ -f "$REPO/$f" ] && [ "$(stat -c %s "$REPO/$f")" -gt 52428800 ] && grandes+="$f"$'\n'
  done <<< "$1"
  if [ -n "$grandes" ]; then echo "ERROR: archivos de más de 50 MB:" >&2; echo "$grandes" >&2; return 1; fi
}

# Copia (sin borrar nada en el destino) y deja permisos 644, y 755 en los .sh
copiar_a() {  # copiar_a <destino> <rutas…> (relativas a la carpeta actual)
  local dest=$1
  shift
  mkdir -p "$dest"
  [ "$#" -eq 0 ] && return 0
  printf '%s\0' "$@" | tar --null -T - -cf - | tar -xf - --no-same-owner -C "$dest"
  printf '%s\0' "$@" | (cd "$dest" && xargs -0 chmod 0644)
  printf '%s\0' "$@" | { grep -z '\.sh$' || true; } | (cd "$dest" && xargs -0 -r chmod 0755)
}

escribir_readme_raiz() {
  cat > "$REPO/README.md" <<'MD'
# Cuantización para reconocimiento de emociones en IMX500

Código y resultados del Trabajo Final de Máster «Cuantización para reconocimiento de emociones en IMX500» (Máster Universitario en Ingeniería Informática, UOC). Se comparan dos clasificadores de expresiones faciales de ABAW 8th (MobileNetV2 y EfficientFace), su cuantización posterior al entrenamiento (PTQ) con MCT y su ejecución en el sensor Sony IMX500 de la Raspberry Pi AI Camera.

La estructura reproduce la carpeta de trabajo, así que las rutas relativas entre carpetas funcionan sin cambios.

| Carpeta | Contenido |
|---|---|
| [`tfm_facial_imx500/`](tfm_facial_imx500/README.md) | Inventario y particiones de ABAW 8th, línea base MobileNetV2, prueba de conversión y cadena de PTQ y de evaluación en el sensor (`cuantizacion/`) |
| [`efficientface_abaw8/`](efficientface_abaw8/README.md) | EfficientFace adaptado, réplicas con cinco semillas, comparación entre modelos, PTQ de los dos modelos y scripts del sensor (`pc_sensor.sh`, `pi_sensor.sh`) |
| `efficientface_abaw8/sensor_pi/` | Modelos compilados (`packerOut.zip`) y referencias del subconjunto de inyección; resultados obtenidos en el IMX500 |

## Datos

El repositorio no contiene imágenes de Aff-Wild2 ni de ABAW 8th, ni los tensores de inyección (recortes de caras). Solo contiene identificadores de vídeo y fotograma, etiquetas, métricas y salidas de los modelos. Para reproducir los experimentos hace falta obtener ABAW 8th por los cauces del reto.

## Código de terceros

`efficientface_abaw8/modelo_efficientface.py` deriva del código de EfficientFace de sus autores (licencia MIT). El aviso de copyright está en `efficientface_abaw8/LICENSE_EfficientFace.txt`.
MD
}

deshacer_copia() {  # deja el clon como estaba antes de copiar (repositorio exige empezar con el clon limpio)
  git -C "$REPO" reset -q --hard
  git -C "$REPO" clean -fdq
  echo "El clon se ha dejado como estaba; corrige el problema y repite bash pc_sensor.sh repositorio" >&2
  exit 1
}

reestructurar() {  # primera vez: la raíz actual (línea base) pasa a tfm_facial_imx500/
  if [ -d "$REPO/tfm_facial_imx500/cuantizacion" ]; then return 0; fi
  if [ ! -d "$REPO/cuantizacion" ]; then
    echo "ERROR: el clon no tiene ni tfm_facial_imx500/ ni cuantizacion/ en la raíz: revísalo a mano" >&2; exit 1
  fi
  echo "=== Reorganización: el contenido de la raíz pasa a tfm_facial_imx500/"
  local e
  mkdir -p "$REPO/tfm_facial_imx500"
  while IFS= read -r e; do
    case "$e" in .*) continue ;; esac
    git -C "$REPO" mv -- "$e" "tfm_facial_imx500/$e"
  done < <(git -C "$REPO" ls-tree --name-only HEAD)
  escribir_readme_raiz
  git -C "$REPO" add README.md
  git -C "$REPO" commit -q -m "Reorganiza el repositorio como la carpeta del TFM: la línea base pasa a tfm_facial_imx500/"
  git -C "$REPO" log --oneline -1
}

repositorio() {
  if [ ! -e "$DESTINO/MANIFIESTO.sha256" ]; then echo "Primero: bash pc_sensor.sh preparar" >&2; exit 1; fi
  comprobar_clon
  if [ -z "$(git -C "$REPO" config user.email)" ] && [ -z "${GIT_AUTHOR_EMAIL:-}" ]; then
    echo "ERROR: configura git antes: git config --global user.name \"Tu nombre\"; git config --global user.email <correo>" >&2
    exit 1
  fi
  if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
    echo "ERROR: el clon tiene cambios sin guardar; revísalos (git -C $REPO status) antes de seguir." >&2
    echo "Para descartarlos y volver al estado de GitHub: git -C $REPO reset --hard && git -C $REPO clean -fd" >&2
    exit 1
  fi
  git -C "$REPO" pull -q --ff-only
  reestructurar
  local ef="$REPO/efficientface_abaw8"
  # 1. Código de efficientface_abaw8 (archivos de la carpeta y referencia_original/), sin cachés
  local codigo=()
  mapfile -t codigo < <(find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '*.txt' \
                          -o -name '*.diff' \) -printf '%P\n'; find referencia_original -type f -not -path '*/__pycache__/*')
  copiar_a "$ef" "${codigo[@]}"
  # 2. Resultados ligeros (informes, JSON, registros y figuras)
  local ligeros=()
  mapfile -t ligeros < <(find resultados -type f -regextype posix-extended -regex ".*\.($EXT_LIGERAS)$")
  copiar_a "$ef" "${ligeros[@]}"
  # 3. sensor_pi/: modelos, paquetes sin tensores y manifiesto (los resultados vienen de la Pi, no del PC)
  local sensor=()
  mapfile -t sensor < <(find "$DESTINO/modelos" "$DESTINO/paquetes" -type f -not -path '*/tensores/*' \
                          | grep -vE "$PRIVADOS"; \
                        echo "$DESTINO/MANIFIESTO.sha256")
  copiar_a "$ef" "${sensor[@]}"
  printf '%s\n' '# Recortes de caras de Aff-Wild2: no se suben; van a la Pi en un USB (pc_sensor.sh empaquetar)' \
    'paquetes/*/tensores/' '*.tar' 'preparar_*.log' '# Generado en la Pi por imx500-package' 'modelos/*/network.rpk' \
    '# Modelos con pesos de terceros derivados de MS-Celeb-1M: no se suben; van a la Pi en el USB' \
    'modelos/ddamfn_*/packerOut.zip' 'modelos/efficientface_affectnet8_*/packerOut.zip' \
    > "$ef/$DESTINO/.gitignore"
  [ -e "$REPO/.gitignore" ] || printf '%s\n' '# Recortes de caras de Aff-Wild2: nunca en el repositorio' \
    '**/tensores/' '*.tar' '__pycache__/' > "$REPO/.gitignore"
  # Sin conversión de fin de línea: los archivos deben llegar a la Pi idénticos a los del manifiesto
  [ -e "$REPO/.gitattributes" ] || printf '* -text\n' > "$REPO/.gitattributes"
  # 4. Comprobaciones en el clon: lo que usará la Pi es idéntico a lo del PC
  (cd "$ef/$DESTINO" && grep -v '/tensores/' MANIFIESTO.sha256 | grep -vE "$PRIVADOS_MANIFIESTO" | sha256sum -c --quiet -) \
    || { echo "ERROR: el clon no coincide con el manifiesto (¿cuantizacion/ distinta en tfm_facial_imx500/?)" >&2
         deshacer_copia; }
  local c
  for c in "${COMUNES[@]}"; do
    cmp -s "$ef/$c" "$REPO/tfm_facial_imx500/$c" \
      || { echo "ERROR: $c difiere entre efficientface_abaw8/ y tfm_facial_imx500/ en el clon" >&2; deshacer_copia; }
  done
  echo "OK    el clon coincide con el manifiesto y con los módulos comunes"
  # 5. Commit local, solo si todo lo añadido puede publicarse
  git -C "$REPO" add -A
  revisar_rutas "$(git -C "$REPO" diff --cached --name-only --diff-filter=AM)" || deshacer_copia
  if git -C "$REPO" diff --cached --quiet; then echo "Sin cambios que guardar"
  else
    git -C "$REPO" commit -q -m "EfficientFace, PTQ de los dos modelos y evaluación en el IMX500 ($(date -I))"
    git -C "$REPO" show --stat --format='%h %s' HEAD | tail -n 3
  fi
  echo "Revisa lo que se va a publicar (git -C $REPO log --stat @{u}..) y luego: bash pc_sensor.sh publicar"
}

publicar() {
  comprobar_clon
  git -C "$REPO" fetch -q origin
  if [ -z "$(git -C "$REPO" log --oneline '@{u}..HEAD')" ]; then echo "No hay commits pendientes de publicar"; return 0; fi
  # -M: los archivos movidos por la reorganización cuentan como renombrados, no como nuevos
  revisar_rutas "$(git -C "$REPO" diff -M --name-only --diff-filter=AM '@{u}..HEAD')"
  git -C "$REPO" log --oneline '@{u}..HEAD'
  git -C "$REPO" push
}

empaquetar() {
  if [ ! -e "$DESTINO/MANIFIESTO.sha256" ]; then echo "Primero: bash pc_sensor.sh preparar" >&2; exit 1; fi
  local m filtro='.*'
  if [ "$#" -gt 0 ]; then
    comprobar_nombres "$@"
    filtro=$(printf '|%s' "$@")
    # modelos/<modelo>_<variante>/… y paquetes/<modelo>_<variante>/…; la variante empieza por ptq, mp o gptq
    filtro="^(modelos|paquetes)/(${filtro:1})_${VARIANTE_PEDIDA:-(ptq|mp|gptq)[^/]*}/"
    TAR=${TAR:-sensor_pi_tensores_$(IFS=_; echo "$*")${VARIANTE_PEDIDA:+_$VARIANTE_PEDIDA}.tar}
  fi
  TAR=${TAR:-sensor_pi_tensores.tar}
  local lista
  lista=$(cd "$DESTINO" && find modelos paquetes -type f | grep -E "/tensores/|$PRIVADOS" | { grep -E "$filtro" || true; } | LC_ALL=C sort)
  if [ -z "$lista" ]; then echo "No hay nada que empaquetar: bash pc_sensor.sh preparar $*" >&2; exit 1; fi
  printf '%s\n' "$lista" | (cd "$DESTINO" && tar -T - -cf "../$TAR")
  echo "$TAR: $(du -h "$TAR" | cut -f1), $(grep -c /tensores/ <<< "$lista" || true) tensores y" \
       "$(grep -cE "$PRIVADOS" <<< "$lista" || true) modelos que no se publican"
  sha256sum "$TAR" | tee "$TAR.sha256"
  echo "Copia $TAR al USB. En la Pi: tar -xf <USB>/$TAR -C ~/tfm_facial_exp_imx500/efficientface_abaw8/$DESTINO"
}

recoger() {
  comprobar_clon
  git -C "$REPO" pull -q --ff-only
  local origen="$REPO/efficientface_abaw8/$DESTINO" d f n=0
  for d in resultados analisis; do
    if [ -d "$origen/$d" ]; then mkdir -p "$DESTINO/$d"; cp -r "$origen/$d/." "$DESTINO/$d/"; n=1; fi
  done
  for f in "$origen"/modelos/*/huellas.sha256; do
    [ -e "$f" ] && cp "$f" "$DESTINO/modelos/$(basename "$(dirname "$f")")/"
  done
  if [ "$n" -eq 0 ]; then echo "Todavía no hay resultados de la Pi en el repositorio"
  else echo "Resultados copiados a $DESTINO/ (resumen: $DESTINO/analisis/resumen_sensor.md)"; fi
}

case "${1:-}" in
  preparar) shift; preparar "$@" ;;
  repositorio) repositorio ;;
  publicar) publicar ;;
  empaquetar) shift; empaquetar "$@" ;;
  recoger) recoger ;;
  *) echo "Uso: bash pc_sensor.sh preparar [modelo…]|repositorio|publicar|empaquetar [modelo…]|recoger" >&2; exit 1 ;;
esac
