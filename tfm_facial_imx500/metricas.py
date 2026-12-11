"""Utilidades comunes de métricas y registro.

`file_sha256`, `classification_metrics` y `write_report` se copian sin cambios de
`evaluar_test_sensor.py` del piloto (repositorio piloto_coco_imx500, commit cf1506e),
para que el ordenador y el sensor calculen las métricas con el mismo código.
"""

import hashlib
import json
import sys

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


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utf8_console():
    """Salida en UTF-8 también en Windows cuando se redirige a un fichero (evita UnicodeEncodeError)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
