"""Evalúa en el test la última época de entrenamiento (ultimo.pt) de varias ejecuciones FP32.

Regla de selección alternativa a la del entrenamiento (mejor F1 macro de la validación propia): época fija,
la última del protocolo (10). Motivo (07/12/2026): la validación propia tiene un solo vídeo de Fear y otro
de Sadness; el de Sadness aporta el 24,8 % de los fotogramas evaluados y decidió la época elegida en
EfficientFace (semilla 42) y en MobileNetV2 (semilla 42). La regla se aplica igual a los dos modelos y no
usa el test para elegir nada.

Sirve para ejecuciones de entrenar_fp32_efficientface.py (EfficientFace), de entrenar_fp32.py (MobileNetV2) y de
../ddamfn_abaw8/entrenar_fp32_ddamfn.py (DDAMFN). Todas las ejecuciones de una llamada deben compartir la
entrada: DDAMFN (112 × 112) se evalúa en una llamada aparte.
- No reentrena: carga el estado de la última época que guarda ultimo.pt (normalización ya plegada).
- Lee el test una sola vez y evalúa todos los modelos sobre los mismos lotes, en FP32 y sin TF32, con el
  mismo cargador y la misma configuración de cuDNN que el entrenamiento.
- Control: en las ejecuciones cuya mejor época fue la última, debe reproducir exactamente las predicciones
  de su predicciones_test.npz.

Uso (WSL, desde efficientface_abaw8, con el entorno activado y las variables de la guía):
    python evaluar_epoca_final.py \
        --runs resultados/fp32_efficientface_s42_20261207_173155 resultados/fp32_efficientface_s4[3-6] \
               ../tfm_facial_imx500/resultados/fp32_propio_s42_20261126_002117 \
               ../tfm_facial_imx500/resultados/fp32_abaw8_s4[3-6] \
        --partitions "$particiones" --expr-root "$expr" \
        --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
        --output resultados/evaluacion_epoca_final
Genera en --output una carpeta por ejecución (fp32_test_epoca_final.json, predicciones_test_epoca_final.npz
y confusion_test_epoca_final.png) y el resumen resumen_epoca_final.json / .md.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from abaw import temporal_subset
from entrenar_fp32_efficientface import load_data, make_loader, save_confusion_figure, seed_everything
from metricas import classification_metrics, file_sha256, utf8_console, write_report
from modelo_efficientface import build_efficientface
from modelo_facial import build_model, eval_transform

# Configuración que deben compartir todas las ejecuciones para evaluarlas sobre los mismos lotes.
SHARED = ("input_size", "batch_size", "test_stride", "partitions_sha256", "labels", "frame_offset")


def num(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"media": float(values.mean()), "desv": float(values.std(ddof=1)) if values.size > 1 else None,
            "min": float(values.min()), "max": float(values.max()), "n": int(values.size)}


def mean_sd(s):
    return num(s["media"]) + ("" if s["desv"] is None else " ± " + num(s["desv"]))


def load_run(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    test = json.loads((path / "fp32_test.json").read_text(encoding="utf-8"))
    # ultimo.pt lo genera el propio entrenar_fp32*.py (incluye historial y configuración, no solo tensores).
    state = torch.load(path / "ultimo.pt", map_location="cpu", weights_only=False)
    if state["epoch"] != config["epochs"]:
        raise ValueError(f"{path}: ultimo.pt es de la época {state['epoch']}, no de la última ({config['epochs']})")
    arch = config.get("architecture", "MobileNetV2")  # la configuración de la línea base no guarda la clave
    # Etiqueta del modelo: con pesos iniciales distintos de ImageNet (la comparación principal), se añaden entre
    # paréntesis para no mezclar versiones en el resumen, p. ej. «EfficientFace (AffectNet-8)».
    init, pesos = config.get("init"), str(config.get("init_weights") or "").lower()
    origen = {"affectnet8": "AffectNet-8", "scratch": "desde cero"}.get(init)
    if init == "efficientface":
        origen = "AffectNet-8" if "affectnet8" in pesos else "pesos de los autores"
    name = arch if origen is None else f"{arch} ({origen})"
    if arch == "EfficientFace":
        net = build_efficientface(len(config["labels"]), config["input_size"])
    elif arch == "DDAMFN":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ddamfn_abaw8"))
        from modelo_ddamfn import ClasificadorDDAMFN, cargar_codigo_ddamfn, construir_ddamnet
        DDAM, _ = cargar_codigo_ddamfn(config["ddamfn_repo"])
        net = ClasificadorDDAMFN(construir_ddamnet(DDAM, len(config["labels"])))   # grafo entrenado
    else:
        net = build_model(len(config["labels"]), pretrained=False)
    return {"path": path, "name": name, "seed": config["seed"], "config": config, "test": test,
            "weights": state["model"], "epoch": state["epoch"], "ultimo_sha256": file_sha256(path / "ultimo.pt"),
            "net": net}


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Carpetas de las ejecuciones")
    parser.add_argument("--partitions", type=Path, required=True, help="particiones.json común a todas")
    parser.add_argument("--expr-root", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="Mismas raíces y orden que en el inventario")
    parser.add_argument("--output", type=Path, required=True, help="Carpeta nueva para los resultados")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    # La carpeta puede existir (p. ej., resultados/evaluacion_epoca_final ya tiene MobileNetV2 y EfficientFace),
    # pero no se sobrescribe ninguna ejecución ya evaluada.
    ya_evaluadas = [path.name for path in args.runs if (args.output / path.name).exists()]
    if ya_evaluadas:
        raise FileExistsError(f"Ya hay resultados en {args.output} para {ya_evaluadas}: usa otra carpeta")

    seed_everything(0)  # cuDNN determinista y sin TF32, como en el entrenamiento
    device = torch.device(args.device)
    runs = [load_run(path) for path in args.runs]
    keys = [(run["name"], run["seed"]) for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Hay ejecuciones repetidas del mismo modelo y semilla: indica solo una de cada {keys}")
    reference = runs[0]["config"]
    for run in runs[1:]:
        different = [key for key in SHARED if run["config"].get(key) != reference.get(key)]
        if different:
            raise ValueError(f"{run['path']} difiere de {runs[0]['path']} en {different}")
    if file_sha256(args.partitions) != reference["partitions_sha256"]:
        raise ValueError("particiones.json no es el que usaron las ejecuciones")

    _, labels, indexes = load_data(SimpleNamespace(partitions=args.partitions, expr_root=args.expr_root,
                                                   expr_train=None, expr_val=None, images=args.images))
    if labels != reference["labels"]:
        raise ValueError("Las clases de particiones.json no coinciden con las de las ejecuciones")
    test_index = indexes["test"]
    positions = temporal_subset(test_index, reference["test_stride"])
    loader = make_loader(test_index, positions, eval_transform(reference["input_size"]),
                         SimpleNamespace(seed=0, batch_size=reference["batch_size"], workers=args.workers),
                         False, 0, device.type == "cuda")
    for run in runs:
        # Mismo formato de memoria que en el entrenamiento: modelo en channels_last y después los pesos.
        run["net"].to(device, memory_format=torch.channels_last)
        run["net"].load_state_dict(run.pop("weights"))
        run["net"].eval()

    print(f"Evaluando {len(runs)} modelos sobre {positions.size} fotogramas de test…", flush=True)
    logits = [[] for _ in runs]
    expected, seen = [], []
    with torch.no_grad():
        for images, label, position in loader:
            inputs = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            for i, run in enumerate(runs):
                logits[i].append(run["net"](inputs).float().cpu().numpy())
            expected.append(label.numpy())
            seen.append(position.numpy())
    expected, seen = np.concatenate(expected), np.concatenate(seen)
    video_index, frame = test_index.video_index[seen], test_index.frame[seen]

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, run in enumerate(runs):
        values = np.concatenate(logits[i])
        if not np.isfinite(values).all():
            raise ValueError(f"{run['path']}: logits no finitos")
        predicted = values.argmax(axis=1)
        previous = np.load(run["path"] / "predicciones_test.npz")
        for key, ours in (("video_index", video_index), ("frame", frame), ("label", expected)):
            if not np.array_equal(previous[key], ours):
                raise ValueError(f"{run['path']}: los fotogramas de test no coinciden con su predicciones_test.npz ({key})")
        best_epoch = run["test"]["best_epoch"]
        control = None
        if best_epoch == run["epoch"]:
            control = {"predicciones_identicas": bool(np.array_equal(previous["predicted"], predicted)),
                       "max_dif_logits": float(np.abs(previous["logits"] - values).max())}
        metrics = classification_metrics(expected, predicted, labels)
        metrics.update({
            "split": "test (validación oficial de ABAW 8th)", "regla": "época fija (última)", "epoch": run["epoch"],
            "modelo": run["name"], "seed": run["seed"], "run": str(run["path"]), "ultimo_sha256": run["ultimo_sha256"],
            "partitions_sha256": reference["partitions_sha256"], "mejor_epoca_validacion": best_epoch,
            "concordancia_con_mejor_epoca": float(np.mean(previous["predicted"] == predicted)), "control": control})
        folder = args.output / run["path"].name
        folder.mkdir()
        write_report(folder / "fp32_test_epoca_final.json", metrics)
        np.savez_compressed(folder / "predicciones_test_epoca_final.npz", videos=np.asarray(test_index.videos),
                            video_index=video_index, frame=frame, label=expected,
                            logits=values.astype(np.float32), predicted=predicted)
        save_confusion_figure(metrics, folder / "confusion_test_epoca_final.png",
                              f"{run['name']} FP32, semilla {run['seed']}, época {run['epoch']} (fija), "
                              f"test ABAW 8th, {len(expected)} fotogramas")
        rows.append({
            "modelo": run["name"], "seed": run["seed"], "run": str(run["path"]), "mejor_epoca": best_epoch,
            "f1_mejor_epoca": run["test"]["f1_macro"], "exactitud_mejor_epoca": run["test"]["accuracy"],
            "f1_epoca_final": metrics["f1_macro"], "exactitud_epoca_final": metrics["accuracy"],
            "f1_por_clase_epoca_final": {label: metrics["per_class"][label]["f1"] for label in labels},
            "concordancia": metrics["concordancia_con_mejor_epoca"], "control": control})
        flag = "" if control is None else (" | control OK" if control["predicciones_identicas"] else " | CONTROL FALLIDO")
        print(f"{run['name']} s{run['seed']}: F1 macro época {run['epoch']} = {metrics['f1_macro']:.4f} "
              f"(mejor época {best_epoch}: {run['test']['f1_macro']:.4f}){flag}", flush=True)

    rows.sort(key=lambda r: (r["modelo"], r["seed"]))
    models = sorted({r["modelo"] for r in rows})
    summary = {model: {
        "semillas": [r["seed"] for r in rows if r["modelo"] == model],
        **{key: stats([r[key] for r in rows if r["modelo"] == model])
           for key in ("f1_mejor_epoca", "f1_epoca_final", "exactitud_mejor_epoca", "exactitud_epoca_final")},
        "f1_por_clase_epoca_final": {label: stats([r["f1_por_clase_epoca_final"][label] for r in rows
                                                   if r["modelo"] == model]) for label in labels},
    } for model in models}
    failed = [f"{r['modelo']} s{r['seed']}" for r in rows if r["control"] and not r["control"]["predicciones_identicas"]]

    lines = ["# Test FP32 con dos reglas de selección de época", "",
             f"Test: {len(expected)} fotogramas, los mismos para todas las ejecuciones. «Mejor época»: la de mayor "
             "F1 macro en la validación propia (regla del entrenamiento). «Época final»: la última (regla fija). "
             "Media ± desviación típica muestral.", "",
             "| Modelo | Semilla | Mejor época | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) | Concordancia | Control |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        control = "–" if r["control"] is None else ("idéntico" if r["control"]["predicciones_identicas"] else "FALLIDO")
        lines.append(f"| {r['modelo']} | {r['seed']} | {r['mejor_epoca']} | {num(r['f1_mejor_epoca'])} | "
                     f"{num(r['f1_epoca_final'])} | {num(r['exactitud_mejor_epoca'])} | {num(r['exactitud_epoca_final'])} | "
                     f"{num(r['concordancia'])} | {control} |")
    lines += ["", "## Media ± desviación por modelo", "",
              "| Modelo | n | F1 macro (mejor época) | F1 macro (época final) | Exactitud (mejor época) | Exactitud (época final) |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for model in models:
        s = summary[model]
        lines.append(f"| {model} | {s['f1_epoca_final']['n']} | {mean_sd(s['f1_mejor_epoca'])} | {mean_sd(s['f1_epoca_final'])} | "
                     f"{mean_sd(s['exactitud_mejor_epoca'])} | {mean_sd(s['exactitud_epoca_final'])} |")
    lines += ["", "## F1 por clase en la época final (media ± desviación)", "",
              "| Clase | " + " | ".join(models) + " |", "| --- |" + " ---: |" * len(models)]
    for label in labels:
        lines.append(f"| {label} | " + " | ".join(mean_sd(summary[m]["f1_por_clase_epoca_final"][label]) for m in models) + " |")
    if failed:
        lines += ["", f"**Control fallido** (no reproduce las predicciones guardadas de su mejor época): {', '.join(failed)}."]
    stem = "resumen_epoca_final"   # si ya hay un resumen de otra llamada, se añade la fecha
    if (args.output / f"{stem}.json").exists():
        from datetime import datetime
        stem += f"_{datetime.now():%Y%m%d_%H%M%S}"
    write_report(args.output / f"{stem}.json", {"resumen": summary, "por_ejecucion": rows})
    (args.output / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
