"""Prueba temprana de conversión: EfficientFace con N clases -> PTQ (MCT) -> ONNX -> imxconv-pt.

Derivado de prueba_conversion.py de tfm_facial_imx500: solo cambian el modelo (EfficientFace, con
pesos de ImageNet o sin pesos previos, --init) y los textos. Es la primera comprobación de que MCT y
el conversor aceptan la rama local (cortes del mapa en cuatro), el modulador (atención de canal y
espacial con convoluciones dilatadas y producto con difusión) y channel_shuffle.

Objetivo: confirmar, antes de entrenar, que el modelo facial cabe en el IMX500 y que el conversor
acepta todos sus operadores a las resoluciones candidatas. No mide exactitud: la cabeza está sin
entrenar y la calibración puede ser aleatoria. La memoria y los operadores dependen de la
arquitectura y de la resolución, no del valor de los pesos.

Repite la llamada a MCT del piloto (modelo.py: TPC 4.0, z_threshold = 16, mismo exportador).
Requiere el entorno del piloto (edge-mdt[pt] 1.3.0: MCT 2.5.1, edge-mdt-tpc, imx500-converter
3.18.2) y Java 17 para el conversor. Ejemplo:
    python prueba_conversion_efficientface.py --labels ../tfm_facial_imx500/datos_abaw_v2/labels.txt \
        --sizes 160 224 --calib-count 30 --output resultados/prueba_conversion_ef
"""

import argparse
import json
import platform
import re
import shutil
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import torch

from metricas import utf8_console, write_report
from modelo_efficientface import (NORMALIZATIONS, build_efficientface, check_input_size, fold_input_normalization,
                                  load_initial_weights)
from modelo_facial import INPUT_SCALE, eval_transform, load_rgb

TPC_VERSION = "4.0"
FLAG_PATTERN = re.compile(r"unsupported|not supported|error|warn|fail|exceed|fallback", re.IGNORECASE)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def calibration_tensors(args, size):
    if args.calib_dir:
        files = sorted(p for p in args.calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) < args.calib_count:
            raise ValueError(f"{args.calib_dir} tiene {len(files)} imágenes; se piden {args.calib_count}")
        chosen = np.random.default_rng(args.seed).choice(len(files), args.calib_count, replace=False)
        transform = eval_transform(size)
        return [transform(load_rgb(files[i])).unsqueeze(0) for i in sorted(chosen)], "imagenes"
    generator = torch.Generator().manual_seed(args.seed)
    return [torch.randint(0, 256, (1, 3, size, size), generator=generator).float() * INPUT_SCALE
            for _ in range(args.calib_count)], "aleatoria_uint8"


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


def convert_one(args, size, num_classes, target):
    import mct_quantizers as mctq
    import model_compression_toolkit as mct
    import onnxruntime as ort

    folder = args.output / f"s{size}"
    folder.mkdir()
    model = build_efficientface(num_classes, size)
    load_initial_weights(model, args.init)
    if args.init == "imagenet" and not args.no_fold:
        fold_input_normalization(model, *NORMALIZATIONS["imagenet"])  # mismo camino que el entrenamiento
    model.eval()
    calibration, calibration_kind = calibration_tensors(args, size)

    def representative_data():
        for batch in calibration:
            yield [batch]

    core = mct.core.CoreConfig(quantization_config=mct.core.QuantizationConfig(z_threshold=16))
    quantized, _ = mct.ptq.pytorch_post_training_quantization(
        in_module=model, representative_data_gen=representative_data,
        core_config=core, target_platform_capabilities=target,
    )
    onnx_path = folder / "imx500.onnx"
    mct.exporter.pytorch_export_model(
        model=quantized, save_model_path=str(onnx_path), repr_dataset=representative_data, output_names=["logits"],
    )
    # Comprobación de funcionamiento del ONNX (forma y valores finitos), no de exactitud.
    options = mctq.get_ort_session_options()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    agreement = []
    with torch.no_grad():
        for batch in calibration[: min(16, len(calibration))]:
            onnx_logits = session.run(None, {input_name: batch.numpy()})[0]
            if onnx_logits.shape != (1, num_classes) or not np.isfinite(onnx_logits).all():
                raise ValueError(f"Salida ONNX inesperada a {size}: {onnx_logits.shape}")
            agreement.append(int(onnx_logits.argmax()) == int(model(batch).argmax()))
    result = {"size": size, "calibration": calibration_kind, "calibration_count": len(calibration),
              "onnx_bytes": onnx_path.stat().st_size, "onnx_output_shape": [1, num_classes],
              "sanity_argmax_agreement_fp32_vs_onnx": float(np.mean(agreement))}
    if args.skip_convert:
        return result
    command = [args.converter, "-i", str(onnx_path), "-o", str(folder / "conversion")]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        log, returncode = process.stdout + "\n--- stderr ---\n" + process.stderr, process.returncode
    except subprocess.TimeoutExpired as error:
        log, returncode = f"Tiempo agotado tras {args.timeout} s\n{error.stdout or ''}\n{error.stderr or ''}", None
    (folder / "conversion.log").write_text(log, encoding="utf-8")
    reports = sorted((folder / "conversion").glob("*MemoryReport.json"))
    memory = json.loads(reports[0].read_text(encoding="utf-8"))["Memory Report"] if reports else None
    dnn = read_dnn_params(folder / "conversion")
    inputs = dnn["inputs"] if dnn else []
    outputs = dnn["outputs"] if dnn else []
    result.update({
        "command": " ".join(command), "returncode": returncode,
        "flagged_log_lines": [line.strip() for line in log.splitlines() if FLAG_PATTERN.search(line)][:200],
        "memory_report": memory, "dnn_params": dnn,
        "fit_in_chip": memory.get("Fit In Chip") if memory else None,
        "input_as_pilot": bool(inputs) and inputs[0]["dimensions"] == [3, size, size]
        and inputs[0].get("format") == "unsigned" and inputs[0].get("bitsPerElement") == "8"
        and inputs[0].get("shift") == "0" and float(inputs[0].get("scale", "nan")) == INPUT_SCALE,
        "output_has_num_classes": bool(outputs) and outputs[0]["dimensions"] == [num_classes],
    })
    return result


def markdown(results, meta):
    lines = ["# Prueba temprana de conversión (EfficientFace, cabeza de {} clases, pesos {})".format(
                 meta["num_classes"], meta["init"]), "",
             f"MCT {meta['versions'].get('model-compression-toolkit')}, TPC {TPC_VERSION}, conversor "
             f"{meta['versions'].get('imx500-converter')}. Calibración: {results[0]['calibration'] if results else '–'}. "
             "Cabeza sin entrenar: no se evalúa exactitud.", "",
             "| Entrada | Conversor (código) | Cabe | Memoria usada | Utilización | Modelo | Ejecución | "
             "Coste entrada persistente | Entrada = piloto (uint8, 1/256, 0) | Salida = N | Líneas marcadas |",
             "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
    for r in results:
        m = r.get("memory_report") or {}
        network = (m.get("Networks") or [{}])[0]
        lines.append(f"| {r['size']}×{r['size']} | {r.get('returncode', '–')} | {m.get('Fit In Chip', '–')} | "
                     f"{m.get('Memory Usage', '–')} | {m.get('Memory Utilization', '–')} | "
                     f"{m.get('Model Memory Physical Size', '–')} | {m.get('Runtime Memory Physical Size', '–')} | "
                     f"{network.get('Input Persistence Cost', '–')} | {r.get('input_as_pilot', '–')} | "
                     f"{r.get('output_has_num_classes', '–')} | {len(r.get('flagged_log_lines', []))} |")
    lines += ["", "Las líneas marcadas del registro del conversor (palabras como unsupported, error o warning) "
              "están en `resumen_conversion.json` y en `s<tamaño>/conversion.log`. Revísalas a mano: "
              "que haya una línea marcada no implica un fallo.", ""]
    return "\n".join(lines)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, help="labels.txt generado por preparar_abaw.py")
    parser.add_argument("--num-classes", type=int, help="Alternativa a --labels")
    parser.add_argument("--sizes", type=int, nargs="+", default=[160, 224], help="Múltiplos de 16")
    parser.add_argument("--init", choices=("imagenet", "scratch"), default="imagenet",
                        help="Pesos de partida (la memoria y los operadores no dependen de sus valores)")
    parser.add_argument("--output", type=Path, default=Path("resultados/prueba_conversion_ef"))
    parser.add_argument("--calib-dir", type=Path, help="Carpeta con recortes (opcional); si no, datos aleatorios")
    parser.add_argument("--calib-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--converter", default="imxconv-pt")
    parser.add_argument("--timeout", type=int, default=3600, help="Segundos por conversión")
    parser.add_argument("--no-fold", action="store_true", help="No plegar la normalización (no cambia el grafo)")
    parser.add_argument("--skip-convert", action="store_true", help="Solo MCT y ONNX, sin el conversor")
    args = parser.parse_args()
    if args.labels:
        labels = args.labels.read_text(encoding="utf-8").splitlines()
        num_classes = len([label for label in labels if label.strip()])
    elif args.num_classes:
        num_classes = args.num_classes
    else:
        parser.error("Indica --labels o --num-classes")
    for size in args.sizes:
        try:
            check_input_size(size)
        except ValueError as error:
            parser.error(str(error))
    if not args.skip_convert and shutil.which(args.converter) is None:
        parser.error(f"No se encuentra {args.converter}. Activa el entorno del piloto o usa --skip-convert")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    from edgemdt_tpc import get_target_platform_capabilities

    target = get_target_platform_capabilities(tpc_version=TPC_VERSION, device_type="imx500")
    java = subprocess.run(["java", "-version"], capture_output=True, text=True) if shutil.which("java") else None
    meta = {
        "architecture": "EfficientFace", "init": args.init, "num_classes": num_classes, "sizes": args.sizes,
        "seed": args.seed, "fold_normalization": args.init == "imagenet" and not args.no_fold,
        "tpc": TPC_VERSION, "z_threshold": 16, "python": platform.python_version(), "platform": platform.platform(),
        "java": (java.stderr or java.stdout).strip().splitlines()[0] if java else None,
        "versions": {name: package_version(name) for name in (
            "torch", "torchvision", "model-compression-toolkit", "edge-mdt", "edge-mdt-tpc", "mct-quantizers",
            "imx500-converter", "onnx", "onnxruntime")},
    }
    results = []
    for size in args.sizes:
        print(f"== {size}×{size}", flush=True)
        try:
            results.append(convert_one(args, size, num_classes, target))
        except Exception as error:  # se registra y se sigue con el resto de tamaños
            results.append({"size": size, "error": f"{type(error).__name__}: {error}"})
        write_report(args.output / "resumen_conversion.json", {**meta, "results": results})
        print(json.dumps({k: v for k, v in results[-1].items() if k not in ("dnn_params", "flagged_log_lines")},
                         indent=2, ensure_ascii=False), flush=True)
    text = markdown([r for r in results if "error" not in r], meta)
    errors = [r for r in results if "error" in r]
    if errors:
        text += "\n## Errores\n\n" + "\n".join(f"- {r['size']}: {r['error']}" for r in errors) + "\n"
    (args.output / "resumen_conversion.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
