"""Prueba de viabilidad: DDAMFN (pesos AffectNet-8) -> adaptación -> PTQ (MCT, ptq_mse) -> ONNX -> imxconv-pt.

Derivado de prueba_conversion_efficientface.py. Responde, antes de invertir horas en entrenar, a:
  1. ¿Se puede trazar DDAMFN con torch.fx (lo necesita MCT) tras las reescrituras de modelo_ddamfn.py?
     ¿Son exactas? Se comparan los logits con el código original en las mismas entradas.
  2. ¿Acepta el conversor todos sus operadores y cabe el modelo en el IMX500 a 112 × 112?
No mide exactitud en ABAW: la cabeza de AffectNet-8 tiene otras clases. La memoria y los operadores
dependen de la arquitectura y de la resolución, no del valor de los pesos.

Se prueban dos variantes del grafo, ambas exactas (ver modelo_ddamfn.py):
  nativa    PReLU, máximo entre cabezas (torch.maximum), h_swish propia y producto con difusión en las cabezas.
  estandar  PReLU descompuesta (relu + conv. 1 × 1 en profundidad), máximo como a + relu(b − a),
            nn.Hardswish y Upsample (vecino más próximo) en las cabezas.
Si la nativa convierte y cabe, es la preferida (menos operadores). Si falla, la estándar indica si
el problema era alguno de esos operadores.

MCT como en ptq_mse (cuantizar_variantes.py): W8A8, umbrales MSE en pesos y activaciones,
z_threshold = 16, TPC 4.0. Requiere el entorno del piloto (~/venvs/imx: MCT 2.5.1, edge-mdt-tpc,
imx500-converter 3.18.2), Java 17 y un clon de https://github.com/simon20010923/DDAMFN fuera del
repositorio del TFM. Ejemplo:
    python prueba_conversion_ddamfn.py --ddamfn-repo ~/DDAMFN \
        --checkpoint ~/DDAMFN/DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth \
        --labels ../tfm_facial_imx500/datos_abaw_v2/labels.txt --output resultados/prueba_conversion_ddamfn
"""

import argparse
import copy
import faulthandler
import json
import platform
import re
import shutil
import subprocess
import threading
import time
import traceback
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch
import torch.fx
from torch import nn

from metricas import utf8_console, write_report
from modelo_ddamfn import (IMAGENET_MEAN, IMAGENET_STD, INPUT_SCALE, TAMANO_ENTRADA, ClasificadorDDAMFN, adaptar,
                           cargar_codigo_ddamfn, clases_del_checkpoint, construir_ddamnet, leer_pesos,
                           plegar_normalizacion, sha256)
from modelo_facial import eval_transform, load_rgb

TPC_VERSION = "4.0"
Z_THRESHOLD = 16
FLAG_PATTERN = re.compile(r"unsupported|not supported|error|warn|fail|exceed|fallback", re.IGNORECASE)
_ESTADO = {"variante": None, "etapa": "inicio"}   # lo lee el hilo de diagnóstico
VARIANTES = {
    "nativa": dict(prelu="nativa", hswish="original", cabeza="difusion", maximo="max"),
    "estandar": dict(prelu="descompuesta", hswish="nn", cabeza="nearest", maximo="relu"),
}


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def iniciar_diagnostico(carpeta: Path, intervalo: float = 2.0):
    """Registra la memoria del proceso y la etapa del script cada `intervalo` s (solo Linux/WSL) y, si Python
    cae por un error fatal, su pila. No se usan volcados periódicos de pila (faulthandler.dump_traceback_later):
    leer la pila del hilo principal mientras ejecuta código nativo provocó fallos de segmentación."""
    pilas = open(carpeta / "diagnostico_pilas.log", "w", encoding="utf-8")
    faulthandler.enable(file=pilas, all_threads=False)

    def leer_memoria():
        datos = {}
        with open("/proc/self/status", encoding="ascii") as f:
            for linea in f:
                clave, _, valor = linea.partition(":")
                if clave in ("VmRSS", "VmHWM", "VmSwap"):
                    datos[clave] = int(valor.split()[0]) // 1024   # kB -> MiB
        return datos

    def bucle():
        with open(carpeta / "diagnostico_memoria.tsv", "w", encoding="utf-8") as f:
            f.write("hora\tvariante\tetapa\tVmRSS_MiB\tVmHWM_MiB\tVmSwap_MiB\n")
            while True:
                d = leer_memoria()
                f.write(f"{time.strftime('%H:%M:%S')}\t{_ESTADO['variante']}\t{_ESTADO['etapa']}\t"
                        f"{d.get('VmRSS')}\t{d.get('VmHWM')}\t{d.get('VmSwap')}\n")
                f.flush()
                time.sleep(intervalo)

    threading.Thread(target=bucle, name="diagnostico_memoria", daemon=True).start()


# --------------------------------------------------------------------------- #
# Entradas: los mismos bytes uint8 sirven para la referencia (u/255 normalizada) y para MCT (u/256)
# --------------------------------------------------------------------------- #
def entradas_uint8(args):
    size = TAMANO_ENTRADA
    if args.calib_dir:
        files = sorted(p for p in args.calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) < args.calib_count:
            raise ValueError(f"{args.calib_dir} tiene {len(files)} imágenes; se piden {args.calib_count}")
        chosen = np.random.default_rng(args.seed).choice(len(files), args.calib_count, replace=False)
        transform = eval_transform(size)                       # PIL bilineal con antialias, u/256
        lotes = [(transform(load_rgb(files[i])) / INPUT_SCALE).round().to(torch.uint8).unsqueeze(0)
                 for i in sorted(chosen)]
        return lotes, "imagenes"
    generator = torch.Generator().manual_seed(args.seed)
    return [torch.randint(0, 256, (1, 3, size, size), generator=generator, dtype=torch.uint8)
            for _ in range(args.calib_count)], "aleatoria_uint8"


def a_escala(u):        # entrada compilada del IMX500
    return u.float() * INPUT_SCALE


def a_normalizada(u):   # entrada de los pesos publicados: ToTensor (u/255) + Normalize(ImageNet)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (u.float() / 255.0 - mean) / std


@torch.no_grad()
def logits(modelo, entradas, preparar, lote=32):
    partes = []
    for i in range(0, len(entradas), lote):
        salida = modelo(torch.cat([preparar(u) for u in entradas[i:i + lote]]))
        partes.append(salida[0] if isinstance(salida, tuple) else salida)
    return torch.cat(partes)


def comparar(a, b):
    return {"max_abs": float((a - b).abs().max()), "coincidencia_argmax": float((a.argmax(1) == b.argmax(1)).float().mean())}


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def construir(DDAM, estado, clases_ckpt, cabeza_nueva):
    red = construir_ddamnet(DDAM, clases_ckpt)
    red.load_state_dict(estado, strict=True)
    if cabeza_nueva is not None:
        red.fc = nn.Linear(red.fc.in_features, cabeza_nueva["weight"].shape[0])
        red.fc.load_state_dict(cabeza_nueva)
    return red.eval()


def operadores_fx(grafo):
    """Histograma de operaciones del grafo trazado (módulos por tipo; funciones y métodos por nombre)."""
    modulos = dict(grafo.named_modules())
    cuenta = Counter()
    for nodo in grafo.graph.nodes:
        if nodo.op == "call_module":
            cuenta[f"módulo:{type(modulos[nodo.target]).__name__}"] += 1
        elif nodo.op == "call_function":
            cuenta[f"función:{getattr(nodo.target, '__name__', str(nodo.target))}"] += 1
        elif nodo.op == "call_method":
            cuenta[f"método:{nodo.target}"] += 1
    return dict(sorted(cuenta.items()))


def operadores_onnx(ruta):
    try:
        import onnx
    except ImportError:
        return None
    modelo = onnx.load(str(ruta))
    return dict(sorted(Counter(f"{n.domain + '.' if n.domain else ''}{n.op_type}" for n in modelo.graph.node).items()))


def tensor_description(element):
    dimensions = [int(item.attrib["size"]) for item in element.findall("dimensions/dimension")]
    return {**element.attrib, "dimensions": dimensions}


def read_dnn_params(conversion_dir):
    packer = conversion_dir / "packerOut.zip"
    if not packer.is_file():
        return None
    with ZipFile(packer) as archive:
        params = ElementTree.fromstring(archive.read("dnnParams.xml"))
    memory = params.find(".//l2memory")
    return {
        "inputs": [tensor_description(e) for e in params.iter("inputTensor")],
        "outputs": [tensor_description(e) for e in params.iter("outputTensor")],
        "l2memory": dict(memory.attrib) if memory is not None else None,
    }


def probar_variante(r, contexto, args, target):
    """Rellena r etapa a etapa; si algo falla, r conserva la última etapa iniciada."""
    import mct_quantizers as mctq
    import model_compression_toolkit as mct
    import onnxruntime as ort

    DDAM, MixedFeatureNet = contexto["codigo"]
    entradas, ref, num_classes = contexto["entradas"], contexto["ref"], contexto["num_classes"]
    opciones = r["opciones"]
    folder = args.output / r["variante"]
    folder.mkdir()
    _ESTADO["etapa"] = r["etapa"] = "adaptacion"

    # 1. Adaptación y equivalencia con el código original (entrada normalizada, sin plegar)
    red = construir(DDAM, contexto["estado"], contexto["clases_ckpt"], contexto["cabeza_nueva"])
    r["sustituciones"] = adaptar(red, DDAM, MixedFeatureNet, prelu=opciones["prelu"], hswish=opciones["hswish"],
                                 cabeza=opciones["cabeza"])
    modelo = ClasificadorDDAMFN(red, maximo=opciones["maximo"]).eval()
    r["equivalencia_adaptado"] = comparar(logits(modelo, entradas, a_normalizada), ref)
    # Solo redondeo de coma flotante; si se supera, hay un error en las reescrituras (se avisa y se sigue:
    # la memoria y los operadores no dependen de ello).
    tolerancia = 1e-3 * max(1.0, float(ref.abs().max()))
    r["equivalencia_adaptado"].update(tolerancia=tolerancia,
                                      equivalente=r["equivalencia_adaptado"]["max_abs"] <= tolerancia)
    if not r["equivalencia_adaptado"]["equivalente"]:
        print(f"AVISO: la adaptación no reproduce el original: {r['equivalencia_adaptado']}", flush=True)

    # 2. Plegado de la normalización: entrada u/256, como la compilada del piloto
    if not args.no_fold:
        plegar_normalizacion(modelo)
        r["equivalencia_plegado"] = comparar(logits(modelo, entradas, a_escala), ref)
    preparar = a_normalizada if args.no_fold else a_escala

    # 3. Trazado con torch.fx (MCT lo hace internamente; aquí se aísla para diagnosticar)
    _ESTADO["etapa"] = r["etapa"] = "trazado_fx"
    grafo = torch.fx.symbolic_trace(modelo)
    r["parametros_grafo"] = sum(p.numel() for p in grafo.parameters())
    r["operadores_fx"] = operadores_fx(grafo)
    r["equivalencia_fx"] = comparar(logits(grafo, entradas, preparar), logits(modelo, entradas, preparar))

    # 4. PTQ con MCT (configuración de ptq_mse) y exportación a ONNX
    _ESTADO["etapa"] = r["etapa"] = "mct"
    # Lotes como en cuantizar_variantes.py (1.024 fotogramas en lotes de 32). Con lotes de 1, MCT guarda
    # estadísticas por iteración en cada uno de los ~1.100 nodos de DDAMFN y la memoria crece sin parar.
    b = args.calib_batch
    lotes = [torch.cat([preparar(u) for u in entradas[i:i + b]]) for i in range(0, len(entradas), b)]
    r["calibracion_lotes"] = [len(lotes), b]

    def representative_data():
        for lote in lotes:
            yield [lote]

    def un_lote():   # la exportación usa un solo fotograma, como exportar_onnx() de cuantizar_variantes.py
        yield [lotes[0][:1]]

    E = mct.core.QuantizationErrorMethod
    core = mct.core.CoreConfig(quantization_config=mct.core.QuantizationConfig(
        activation_error_method=E.MSE, weights_error_method=E.MSE, z_threshold=Z_THRESHOLD))
    t0 = time.perf_counter()
    quantized, _ = mct.ptq.pytorch_post_training_quantization(
        in_module=copy.deepcopy(modelo), representative_data_gen=representative_data,
        core_config=core, target_platform_capabilities=target,
    )
    r["segundos_mct"] = round(time.perf_counter() - t0, 1)
    _ESTADO["etapa"] = r["etapa"] = "exportacion_onnx"
    onnx_path = folder / "imx500.onnx"
    mct.exporter.pytorch_export_model(
        model=quantized, save_model_path=str(onnx_path), repr_dataset=un_lote, output_names=["logits"],
    )
    r["onnx_bytes"] = onnx_path.stat().st_size
    r["operadores_onnx"] = operadores_onnx(onnx_path)

    # 5. Comprobación de funcionamiento del ONNX (forma, valores finitos y argmax frente a FP32)
    _ESTADO["etapa"] = r["etapa"] = "onnx_runtime"
    options = mctq.get_ort_session_options()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    muestra = entradas[:64]
    salidas = np.concatenate([session.run(None, {input_name: preparar(u).numpy()})[0] for u in muestra])
    if salidas.shape != (len(muestra), num_classes) or not np.isfinite(salidas).all():
        raise ValueError(f"Salida ONNX inesperada: {salidas.shape}")
    fp32 = logits(modelo, muestra, preparar).numpy()
    r["coincidencia_argmax_fp32_vs_onnx"] = float(np.mean(salidas.argmax(1) == fp32.argmax(1)))
    r["max_abs_logits_fp32_vs_onnx"] = float(np.abs(salidas - fp32).max())
    if args.skip_convert:
        _ESTADO["etapa"] = r["etapa"] = "completa_sin_conversor"
        return

    # 6. Conversor del IMX500
    _ESTADO["etapa"] = r["etapa"] = "conversor"
    command = [args.converter, "-i", str(onnx_path), "-o", str(folder / "conversion")]
    t0 = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        log, returncode = process.stdout + "\n--- stderr ---\n" + process.stderr, process.returncode
    except subprocess.TimeoutExpired as error:
        log, returncode = f"Tiempo agotado tras {args.timeout} s\n{error.stdout or ''}\n{error.stderr or ''}", None
    r["segundos_conversor"] = round(time.perf_counter() - t0, 1)
    (folder / "conversion.log").write_text(log, encoding="utf-8")
    reports = sorted((folder / "conversion").glob("*MemoryReport.json"))
    memory = json.loads(reports[0].read_text(encoding="utf-8"))["Memory Report"] if reports else None
    dnn = read_dnn_params(folder / "conversion")
    inputs = dnn["inputs"] if dnn else []
    outputs = dnn["outputs"] if dnn else []
    size = TAMANO_ENTRADA
    r.update({
        "command": " ".join(command), "returncode": returncode,
        "flagged_log_lines": [line.strip() for line in log.splitlines() if FLAG_PATTERN.search(line)][:200],
        "memory_report": memory, "dnn_params": dnn,
        "fit_in_chip": memory.get("Fit In Chip") if memory else None,
        "input_as_pilot": bool(inputs) and inputs[0]["dimensions"] == [3, size, size]
        and inputs[0].get("format") == "unsigned" and inputs[0].get("bitsPerElement") == "8"
        and inputs[0].get("shift") == "0" and float(inputs[0].get("scale", "nan")) == INPUT_SCALE,
        "output_has_num_classes": bool(outputs) and outputs[0]["dimensions"] == [num_classes],
    })
    _ESTADO["etapa"] = r["etapa"] = "completa" if returncode == 0 and memory else "conversor"


# --------------------------------------------------------------------------- #
# Informe
# --------------------------------------------------------------------------- #
def markdown(results, meta):
    lines = [f"# Prueba de viabilidad de DDAMFN en el IMX500 ({TAMANO_ENTRADA}×{TAMANO_ENTRADA}, "
             f"cabeza de {meta['num_classes']} clases)", "",
             f"Pesos: `{Path(meta['checkpoint']).name}` (SHA-256 `{meta['checkpoint_sha256'][:16]}…`, "
             f"{meta['clases_checkpoint']} clases en el checkpoint"
             + (", cabeza sustituida por una nueva sin entrenar" if meta["cabeza_sustituida"] else "") + "). "
             f"MCT {meta['versions'].get('model-compression-toolkit')}, TPC {TPC_VERSION}, ptq_mse "
             f"(MSE, z = {Z_THRESHOLD}), conversor {meta['versions'].get('imx500-converter')}. "
             f"Calibración: {meta['calibracion']} ({meta['calib_count']} en lotes de {meta['calib_batch']}). "
             "No se evalúa exactitud en ABAW.", "",
             "| Variante | Etapa alcanzada | Adaptado: máx. dif. | Plegado: máx. dif. / argmax | Parám. grafo | "
             "FP32 vs ONNX (argmax) | Conversor (código) | Cabe | Memoria usada | Utilización | Modelo | "
             "Ejecución | Entrada = piloto | Salida = N | Líneas marcadas |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
    def numero(valor, formato):
        return "–" if valor is None else format(valor, formato)

    for r in results:
        m = r.get("memory_report") or {}
        ea, ep = r.get("equivalencia_adaptado") or {}, r.get("equivalencia_plegado") or {}
        adaptado = "–" if not ea else numero(ea["max_abs"], ".2g") + ("" if ea.get("equivalente", True) else " ⚠")
        plegado = "–" if not ep else f"{numero(ep['max_abs'], '.3g')} / {numero(ep['coincidencia_argmax'], '.3f')}"
        celdas = [r["variante"], r.get("etapa", "–"), adaptado, plegado, r.get("parametros_grafo", "–"),
                  numero(r.get("coincidencia_argmax_fp32_vs_onnx"), ".3f"), r.get("returncode", "–"),
                  m.get("Fit In Chip", "–"), m.get("Memory Usage", "–"), m.get("Memory Utilization", "–"),
                  m.get("Model Memory Physical Size", "–"), m.get("Runtime Memory Physical Size", "–"),
                  r.get("input_as_pilot", "–"), r.get("output_has_num_classes", "–"),
                  len(r.get("flagged_log_lines", []))]
        lines.append("| " + " | ".join(str(c) for c in celdas) + " |")
    lines += ["", "«Etapa alcanzada» es la última etapa iniciada; «completa» significa que el conversor terminó "
              "con código 0 y dejó el informe de memoria. La diferencia del plegado no es cero por el relleno de "
              "ceros de la primera convolución (afecta a los píxeles del borde), igual que en las otras arquitecturas.",
              "", "Las líneas marcadas del registro del conversor están en `resumen_conversion.json` y en "
              "`<variante>/conversion.log`. Revísalas a mano: que haya una línea marcada no implica un fallo.", ""]
    errores = [r for r in results if "error" in r]
    if errores:
        lines += ["## Errores", ""] + [f"- {r['variante']} (etapa {r.get('etapa')}): {r['error']}" for r in errores] + [""]
    return "\n".join(lines)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ddamfn-repo", type=Path, default=Path("~/DDAMFN"),
                        help="Clon de github.com/simon20010923/DDAMFN (fuera del repositorio del TFM)")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Checkpoint publicado con clave model_state_dict (p. ej. affecnet8_epoch25_acc0.6469.pth)")
    parser.add_argument("--labels", type=Path, help="labels.txt de datos_abaw_v2 (fija el número de clases)")
    parser.add_argument("--num-classes", type=int, help="Alternativa a --labels")
    parser.add_argument("--variantes", nargs="+", choices=list(VARIANTES), default=list(VARIANTES))
    parser.add_argument("--output", type=Path, default=Path("resultados/prueba_conversion_ddamfn"))
    parser.add_argument("--calib-dir", type=Path, help="Carpeta con recortes (opcional); si no, datos aleatorios")
    parser.add_argument("--calib-count", type=int, default=1024, help="Como la PTQ real (1.024 fotogramas)")
    parser.add_argument("--calib-batch", type=int, default=32, help="Como la PTQ real (lotes de 32)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--converter", default="imxconv-pt")
    parser.add_argument("--timeout", type=int, default=3600, help="Segundos por conversión")
    parser.add_argument("--no-fold", action="store_true", help="No plegar la normalización")
    parser.add_argument("--skip-convert", action="store_true", help="Solo adaptación, MCT y ONNX, sin el conversor")
    parser.add_argument("--diagnostico", action="store_true",
                        help="Registra memoria y pilas de Python en la carpeta de salida (fallos por memoria)")
    args = parser.parse_args()
    if args.labels:
        num_classes = len([l for l in args.labels.read_text(encoding="utf-8").splitlines() if l.strip()])
    elif args.num_classes:
        num_classes = args.num_classes
    else:
        parser.error("Indica --labels o --num-classes")
    if not args.checkpoint.is_file():
        parser.error(f"No existe {args.checkpoint}")
    if not args.skip_convert and shutil.which(args.converter) is None:
        parser.error(f"No se encuentra {args.converter}. Activa el entorno del piloto o usa --skip-convert")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.diagnostico:
        iniciar_diagnostico(args.output)

    DDAM, MixedFeatureNet = cargar_codigo_ddamfn(args.ddamfn_repo)
    estado = leer_pesos(args.checkpoint)
    clases_ckpt = clases_del_checkpoint(estado)
    cabeza_nueva = None
    if clases_ckpt != num_classes:   # cabeza nueva, igual para la referencia y para todas las variantes
        cabeza_nueva = nn.Linear(estado["fc.weight"].shape[1], num_classes).state_dict()
    entradas, calibracion = entradas_uint8(args)
    referencia = construir(DDAM, estado, clases_ckpt, cabeza_nueva)   # código original, sin reescrituras
    ref = logits(referencia, entradas, a_normalizada)
    contexto = {"codigo": (DDAM, MixedFeatureNet), "estado": estado, "clases_ckpt": clases_ckpt,
                "cabeza_nueva": cabeza_nueva, "entradas": entradas, "ref": ref, "num_classes": num_classes}

    from edgemdt_tpc import get_target_platform_capabilities

    target = get_target_platform_capabilities(tpc_version=TPC_VERSION, device_type="imx500")
    java = subprocess.run(["java", "-version"], capture_output=True, text=True) if shutil.which("java") else None
    git = subprocess.run(["git", "-C", str(args.ddamfn_repo.expanduser()), "rev-parse", "HEAD"],
                         capture_output=True, text=True) if shutil.which("git") else None
    meta = {
        "architecture": "DDAMFN (DDAMFN++, MixedFeatureNet + 2 cabezas CoordAtt)", "input_size": TAMANO_ENTRADA,
        "num_classes": num_classes, "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "clases_checkpoint": clases_ckpt, "cabeza_sustituida": cabeza_nueva is not None,
        "ddamfn_repo_commit": git.stdout.strip() if git and git.returncode == 0 else None,
        "calibracion": calibracion, "calib_count": len(entradas), "calib_batch": args.calib_batch, "seed": args.seed,
        "fold_normalization": not args.no_fold, "normalizacion_pesos": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "tpc": TPC_VERSION, "z_threshold": Z_THRESHOLD, "error_method": "MSE (pesos y activaciones)",
        "python": platform.python_version(), "platform": platform.platform(),
        "java": (java.stderr or java.stdout).strip().splitlines()[0] if java else None,
        "versions": {name: package_version(name) for name in (
            "torch", "torchvision", "model-compression-toolkit", "edge-mdt", "edge-mdt-tpc", "mct-quantizers",
            "imx500-converter", "onnx", "onnxruntime")},
        "variantes": {n: VARIANTES[n] for n in args.variantes},
    }
    results = []
    for nombre in args.variantes:
        print(f"== Variante {nombre}: {VARIANTES[nombre]}", flush=True)
        r = {"variante": nombre, "opciones": VARIANTES[nombre]}
        _ESTADO.update(variante=nombre, etapa="inicio")
        results.append(r)
        try:
            probar_variante(r, contexto, args, target)
        except Exception as error:  # se registra la etapa y se sigue con la otra variante
            r["error"] = f"{type(error).__name__}: {error}"
            r["traza"] = traceback.format_exc()[-4000:]
            print(r["traza"], flush=True)
        write_report(args.output / "resumen_conversion.json", {**meta, "results": results})
        print(json.dumps({k: v for k, v in r.items()
                          if k not in ("dnn_params", "flagged_log_lines", "operadores_fx", "operadores_onnx", "traza")},
                         indent=2, ensure_ascii=False, default=str), flush=True)
    text = markdown(results, meta)
    (args.output / "resumen_conversion.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
