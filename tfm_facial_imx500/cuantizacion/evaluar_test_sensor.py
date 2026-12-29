"""Evalúa un paquete de tensores mediante inyección en el IMX500 (piloto COCO o modelo facial).

Versión generalizada del evaluador del piloto (validado el 21/11/2026). La inyección
(`inject_and_wait`) no cambia. Cambios:
- El paquete puede tener cualquier número de clases y de muestras: las clases, la forma
  de entrada y las referencias se leen de test.json, no se fijan las del piloto.
- --continuar reanuda un resultado interrumpido (mismo modelo y mismo paquete).
- Valores por defecto de las decisiones del 19 y el 21/11: 600 s de espera de arranque
  y 20 reintentos.
- El CSV incluye los logits del sensor y las predicciones de todas las referencias.
- Relleno de alineación (29/12/2026): el sensor espera cada plano con el ancho alineado a 32 bytes y el alto a 2
  líneas, como hace IMX500.prepare_tensor_for_injection() en Picamera2. Con 160 × 160 no cambia nada; con 112 × 112
  (DDAMFN) se envían 3 × 112 × 128 bytes. Sin él, la transferencia no se completa y el controlador devuelve el error 11.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification_metrics(expected, predicted, labels):
    count = len(labels)
    confusion = np.zeros((count, count), dtype=np.int64)
    np.add.at(confusion, (expected, predicted), 1)
    correct = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    precision = correct / np.maximum(predicted_count, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(predicted_count + support, 1)
    return {
        "sample_count": len(expected),
        "accuracy": float(correct.sum() / len(expected)),
        "f1_macro": float(f1.mean()),
        "labels": labels,
        "confusion_expected_by_predicted": confusion.tolist(),
        "per_class": {
            label: {"precision": float(precision[i]), "recall": float(recall[i]),
                    "f1": float(f1[i]), "support": int(support[i])}
            for i, label in enumerate(labels)
        },
    }


def load_test(folder):
    dataset = json.loads((folder / "test.json").read_text(encoding="utf-8"))
    samples = dataset["samples"]
    labels = dataset["labels"]
    if not labels or not samples:
        raise ValueError("El paquete no tiene clases o muestras")
    channels, height, width = dataset["input_shape_chw"]
    if (
        channels != 3
        or dataset["input_format"] != "RGB"
        or dataset["input_dtype"] != "uint8"
        or dataset["input_scale"] != 1 / 256
        or dataset["input_shift"] != 0
    ):
        raise ValueError("El formato de los tensores difiere de la entrada compilada (RGB uint8, escala 1/256)")
    if len({sample["image_id"] for sample in samples}) != len(samples):
        raise ValueError("Hay imágenes de origen repetidas")
    payloads = []
    for sample in samples:
        path = (folder / sample["tensor_file"]).resolve()
        if folder.resolve() not in path.parents or file_sha256(path) != sample["tensor_sha256"]:
            raise ValueError(f"Tensor incorrecto: {sample['tensor_file']}")
        payload = path.read_bytes()
        if len(payload) != channels * height * width or sample["expected_index"] not in range(len(labels)):
            raise ValueError(f"Muestra incompatible: {sample['image_id']}")
        payloads.append(payload)
    if np.unique([sample["expected_index"] for sample in samples]).size != len(labels):
        print("AVISO: el paquete no contiene todas las clases", flush=True)
    return dataset, payloads


def align_payload(payload, channels, height, width):
    """Rellena con ceros cada plano: ancho múltiplo de 32 bytes y alto múltiplo de 2 líneas (como Picamera2)."""
    extra_height, extra_width = -height % 2, -width % 32
    if not extra_height and not extra_width:
        return payload
    planes = np.frombuffer(payload, dtype=np.uint8).reshape(channels, height, width)
    return np.pad(planes, ((0, 0), (0, extra_height), (0, extra_width))).tobytes()


def inject_and_wait(camera, picam, payload, class_count, timeout, retries):
    # Estas dos APIs privadas son las usadas por el ejemplo oficial de Picamera2.
    set_input = camera._IMX500__set_input_tensor
    parse_info = camera._IMX500__get_output_tensor_info
    started = time.monotonic()
    last_reason = "sin resultado asociado a la inyección"
    for attempt in range(1, retries + 1):
        descriptor = os.memfd_create("coco_test_tensor", os.MFD_CLOEXEC)
        try:
            with os.fdopen(os.dup(descriptor), "wb") as tensor_file:
                tensor_file.write(payload)
            set_input(descriptor)
            raw_target = camera.get_injection_cmp_frm()
        finally:
            os.close(descriptor)
        if not isinstance(raw_target, int) or raw_target < 0:
            raise RuntimeError(f"Contador de inyección inesperado: {raw_target!r}")
        target = raw_target & 0xFF
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            metadata = picam.capture_metadata(wait=max(0.001, deadline - time.monotonic()))
            info = metadata.get("CnnOutputTensorInfo")
            if info is None:
                continue
            frame_count = parse_info(info)["frameCount"]
            difference = (frame_count - target + 128) % 256 - 128
            if difference < 0:
                continue
            if difference > 0:
                last_reason = f"se perdió el fotograma {target}, se recibió {frame_count}"
                break
            outputs = camera.get_outputs(metadata)
            if outputs is None:
                continue
            logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
            if len(outputs) != 1 or logits.shape != (class_count,) or not np.isfinite(logits).all():
                raise ValueError("El sensor devolvió una salida incompatible con el clasificador")
            kpi = camera.get_kpi_info(metadata)
            return {
                "logits": logits.tolist(), "predicted_index": int(logits.argmax()),
                "injection_frame": target, "output_frame": int(frame_count), "attempts": attempt,
                "dnn_ms": float(kpi[0]) if kpi is not None else None,
                "injection_to_result_ms": 1000 * (time.monotonic() - started),
            }
    raise TimeoutError(f"Inyección sin resultado tras {retries} intentos: {last_reason}")


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def evaluate(args, dataset, payloads, report):
    from picamera2 import Picamera2
    from picamera2.devices.imx500 import IMX500

    required = ("_IMX500__set_input_tensor", "_IMX500__get_output_tensor_info", "get_injection_cmp_frm")
    if not all(hasattr(IMX500, name) for name in required):
        raise RuntimeError("Esta versión de Picamera2 carece de las APIs de inyección requeridas. Consulta PRUEBA_SENSOR.md")
    camera = IMX500(str(args.model), tensor_injection=True)
    config = camera.config["input_tensor"]
    channels, height, width = dataset["input_shape_chw"]
    if camera.get_input_size() != (width, height) or config["dtype"] != "unsigned" or config["input_format"] != "RGB":
        raise ValueError(f"El RPK debe tener entrada RGB uint8 de {width} × {height}, como el paquete")
    report["sensor_input_config"] = config
    payloads = [align_payload(payload, channels, height, width) for payload in payloads]
    report["injected_bytes"] = len(payloads[0])
    try:
        report["picamera2_version"] = version("picamera2")
    except PackageNotFoundError:
        report["picamera2_version"] = None
    with Picamera2(camera.camera_num) as picam:
        configuration = picam.create_preview_configuration(
            main={"size": (640, 480)}, controls={"FrameRate": 12, "CnnEnableInputTensor": True},
            buffer_count=30, queue=False,
        )
        camera.show_network_fw_progress_bar()
        picam.start(configuration, show_preview=False)
        try:
            # Espera la primera captura para que el firmware esté preparado.
            picam.capture_metadata(wait=args.startup_timeout)
            total = len(payloads)
            done = len(report["samples"])  # > 0 al reanudar con --continuar
            for index, (sample, payload) in enumerate(zip(dataset["samples"], payloads), start=1):
                if index <= done:
                    continue
                result = inject_and_wait(camera, picam, payload, len(dataset["labels"]), args.timeout, args.retries)
                result.update({"image_id": sample["image_id"], "expected_index": sample["expected_index"]})
                report["samples"].append(result)
                write_report(args.output, report)
                expected = dataset["labels"][sample["expected_index"]]
                predicted = dataset["labels"][result["predicted_index"]]
                print(f"{index:0{len(str(total))}d}/{total} imagen={sample['image_id']} real={expected} "
                      f"predicción={predicted} intentos={result['attempts']}", flush=True)
        finally:
            picam.stop()


def finish_report(report, dataset):
    records = report["samples"]
    if [record["image_id"] for record in records] != [sample["image_id"] for sample in dataset["samples"]]:
        raise ValueError("La secuencia de resultados no coincide con las muestras del paquete")
    expected = [sample["expected_index"] for sample in records]
    predicted = [sample["predicted_index"] for sample in records]
    report["metrics"] = classification_metrics(expected, predicted, dataset["labels"])
    report["comparison"] = {}
    for backend, metrics in dataset["reference_metrics"].items():
        reference = [sample[backend]["predicted_index"] for sample in dataset["samples"]]
        disagreements = [sample["image_id"] for sample, ref, pred in zip(dataset["samples"], reference, predicted) if ref != pred]
        report["comparison"][backend] = {
            "reference_accuracy": metrics["accuracy"], "reference_f1_macro": metrics["f1_macro"],
            "delta_f1_sensor_minus_reference": report["metrics"]["f1_macro"] - metrics["f1_macro"],
            "prediction_agreement": 1 - len(disagreements) / len(records),
            "disagreement_image_ids": disagreements,
            "logits_mean_absolute_error": float(np.mean([
                np.abs(np.array(record["logits"]) - sample[backend]["logits"]).mean()
                for record, sample in zip(records, dataset["samples"])
            ])),
        }
    dnn = [sample["dnn_ms"] for sample in records if sample["dnn_ms"] is not None]
    report["dnn_ms_median"] = float(np.median(dnn)) if dnn else None
    report["dnn_ms_p95"] = float(np.percentile(dnn, 95)) if dnn else None
    attempts = [sample["attempts"] for sample in records]
    report["injection"] = {
        "samples_with_reinjection": int(sum(a > 1 for a in attempts)), "max_attempts": int(max(attempts)),
        "sum_injection_to_result_s": float(sum(sample["injection_to_result_ms"] for sample in records) / 1000),
    }
    report["status"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="RPK empaquetado a partir del packerOut.zip incluido")
    parser.add_argument("--test", type=Path, default=Path("test"))
    parser.add_argument("--output", type=Path, default=Path("resultado_sensor.json"))
    parser.add_argument("--timeout", type=float, default=15, help="Segundos por intento de inyección")
    parser.add_argument("--startup-timeout", type=float, default=600, help="Decisión del 19/11/2026")
    parser.add_argument("--retries", type=int, default=20, help="Decisión del 21/11/2026 para ejecuciones largas")
    parser.add_argument("--continuar", action="store_true",
                        help="Reanuda --output si quedó a medias con el mismo modelo y el mismo paquete")
    args = parser.parse_args()
    if min(args.timeout, args.startup_timeout) <= 0 or args.retries < 1:
        parser.error("Los tiempos y el número de intentos deben ser positivos")
    if not args.model.is_file():
        parser.error(f"No existe {args.model}")
    dataset, payloads = load_test(args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_sha256, test_sha256 = file_sha256(args.model), file_sha256(args.test / "test.json")
    if args.continuar and args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report.get("status") == "complete":
            parser.error(f"{args.output} ya está completo")
        if (report["model_sha256"], report["test_sha256"]) != (model_sha256, test_sha256):
            parser.error("El resultado a reanudar se obtuvo con otro modelo u otro paquete")
        report["status"] = "in_progress"
        report.pop("error", None)
        report.setdefault("resumed_utc", []).append(datetime.now(timezone.utc).isoformat())
        print(f"Reanudando tras {len(report['samples'])} muestras", flush=True)
    else:
        # Reserva un resultado nuevo para conservar las pruebas anteriores.
        with args.output.open("x", encoding="utf-8"):
            pass
        report = {
            "status": "in_progress", "created_utc": datetime.now(timezone.utc).isoformat(),
            "model_sha256": model_sha256, "test_sha256": test_sha256,
            "model": str(args.model), "python": platform.python_version(), "platform": platform.platform(),
            "labels": dataset["labels"], "expected_sample_count": len(payloads), "samples": [],
            "startup_timeout_s": args.startup_timeout, "retries": args.retries, "timeout_s": args.timeout,
        }
    write_report(args.output, report)
    try:
        evaluate(args, dataset, payloads, report)
        finish_report(report, dataset)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        write_report(args.output, report)
        raise
    write_report(args.output, report)
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        backends = list(dataset["reference_metrics"])
        class_count = len(dataset["labels"])
        writer.writerow(["image_id", "expected", "sensor", *backends, "dnn_ms", "attempts",
                         *(f"logit_{i}" for i in range(class_count))])
        for sample, result in zip(dataset["samples"], report["samples"]):
            indices = [sample["expected_index"], result["predicted_index"]]
            indices.extend(sample[name]["predicted_index"] for name in backends)
            writer.writerow([sample["image_id"], *(dataset["labels"][i] for i in indices), result["dnn_ms"],
                             result["attempts"], *result["logits"]])
    print(json.dumps({key: value for key, value in report.items() if key not in ("samples", "sensor_input_config")}, indent=2))


if __name__ == "__main__":
    main()
