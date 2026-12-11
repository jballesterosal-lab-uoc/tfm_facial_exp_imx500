"""Resume las ejecuciones FP32 de varias semillas: media ± desviación y valores por semilla.

Copia de tfm_facial_imx500/Claude outputs/resumir_semillas.py con dos cambios (07/12/2026):
- FREE_KEYS incluye también los valores que entrenar_fp32*.py deriva de la semilla: el submuestreo
  temporal de cada época depende de ella, así que cambian los pasos por época, el total, los pasos de
  calentamiento y las épocas que descartan un lote de una sola muestra. No son cambios de protocolo.
- --title permite indicar el modelo en el título del resumen. Sirve para EfficientFace y MobileNetV2.

Comprueba antes de resumir que todas las ejecuciones comparten protocolo: misma configuración (salvo
semilla, directorio y rutas de recortes), mismo código (huellas de entorno.json) y misma partición.
Dos ejecuciones con la misma semilla solo se aceptan si su checkpoint es idéntico (se cuenta una).

Uso:
    python resumir_semillas.py resultados/fp32_abaw8_s42 resultados/fp32_abaw8_s4[3-6] \
        --inventory datos_abaw_v2/inventario.json --output resultados/resumen_semillas
Genera <output>.json y <output>.md.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Claves de config.json que pueden variar entre réplicas sin cambiar el experimento.
FREE_KEYS = {"seed", "run", "images", "resume",
             # derivados de la semilla (submuestreo temporal por época)
             "steps_per_epoch", "total_steps", "warmup_steps", "epochs_dropping_single_sample_batch"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def num(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {"media": float(values.mean()), "desv": float(values.std(ddof=1)) if values.size > 1 else None,
            "min": float(values.min()), "max": float(values.max()), "n": int(values.size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--inventory", type=Path, help="inventario.json, para el F1 de validación sin las "
                                                       "clases que tienen un solo vídeo")
    parser.add_argument("--output", type=Path, default=Path("resultados/resumen_semillas"))
    parser.add_argument("--title", default="Línea base FP32", help="Modelo o experimento, para el título")
    args = parser.parse_args()

    single = []
    if args.inventory:
        videos = load(args.inventory)["summary"]["val_propia"]["videos_with_class"]
        single = [label for label, count in videos.items() if count == 1]

    reference, rows, seen = None, [], {}
    for run in args.runs:
        config, env = load(run / "config.json"), load(run / "entorno.json")
        test, val, training = load(run / "fp32_test.json"), load(run / "fp32_val.json"), load(run / "entrenamiento.json")
        protocol = {k: v for k, v in config.items() if k not in FREE_KEYS}
        if reference is None:
            reference = {"protocol": protocol, "code": env["code_sha256"], "run": str(run)}
        else:
            changed = sorted(k for k in set(protocol) | set(reference["protocol"])
                             if protocol.get(k) != reference["protocol"].get(k))
            if changed:
                raise ValueError(f"{run} no usa el mismo protocolo que {reference['run']}: {changed}")
            if env["code_sha256"] != reference["code"]:
                raise ValueError(f"{run} usa un código distinto de {reference['run']} (huellas de entorno.json)")
        seed = config["seed"]
        if seed in seen:
            if test["fp32_sha256"] != seen[seed]["fp32_sha256"]:
                raise ValueError(f"Semilla {seed} repetida con checkpoints distintos: revisa el determinismo")
            seen[seed]["replicas_identicas"].append(str(run))
            continue
        labels = test["labels"]
        row = {
            "seed": seed, "run": str(run), "fp32_sha256": test["fp32_sha256"], "replicas_identicas": [],
            "best_epoch": training["best_epoch"], "val_f1_macro": training["best_val_f1_macro"],
            "test_f1_macro": test["f1_macro"], "test_accuracy": test["accuracy"],
            "test_f1_por_clase": {label: test["per_class"][label]["f1"] for label in labels},
        }
        if single:
            with (run / "historial.csv").open(encoding="utf-8") as file:
                best = next(r for r in csv.DictReader(file) if int(r["epoch"]) == training["best_epoch"])
            row["val_f1_macro_sin_clases_de_un_video"] = float(np.mean(
                [float(best[f"val_f1_{label}"]) for label in labels if label not in single]))
        check = run / "verificacion.json"
        if check.exists():
            row["test_f1_macro_ic95_bootstrap_video"] = load(check)["bootstrap_por_video"]["f1_macro_ic95"]
        seen[seed] = row
        rows.append(row)

    rows.sort(key=lambda r: r["seed"])
    labels = list(rows[0]["test_f1_por_clase"])
    summary = {
        "semillas": [r["seed"] for r in rows], "clases_con_un_solo_video_en_val": single,
        "test_f1_macro": stats([r["test_f1_macro"] for r in rows]),
        "test_accuracy": stats([r["test_accuracy"] for r in rows]),
        "val_f1_macro": stats([r["val_f1_macro"] for r in rows]),
        "test_f1_por_clase": {label: stats([r["test_f1_por_clase"][label] for r in rows]) for label in labels},
        "mejor_epoca": [r["best_epoch"] for r in rows],
    }
    if single:
        summary["val_f1_macro_sin_clases_de_un_video"] = stats([r["val_f1_macro_sin_clases_de_un_video"] for r in rows])

    # Tabla en Markdown (coma decimal, como en la memoria).
    def mean_sd(s):
        return num(s["media"]) + ("" if s["desv"] is None else " ± " + num(s["desv"]))

    lines = [f"# {args.title}: resumen por semillas", "",
             f"Semillas: {', '.join(map(str, summary['semillas']))} (n = {len(rows)}). Media ± desviación típica "
             "muestral. La partición es la misma en todas (semilla de partición 42).", "",
             "| Semilla | Mejor época | F1 macro val | F1 macro val sin clases de un vídeo | F1 macro test | IC 95 % (bootstrap por vídeo) | Exactitud test |",
             "| ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for r in rows:
        ci = r.get("test_f1_macro_ic95_bootstrap_video")
        lines.append(f"| {r['seed']} | {r['best_epoch']} | {num(r['val_f1_macro'])} | "
                     f"{num(r['val_f1_macro_sin_clases_de_un_video']) if single else '–'} | {num(r['test_f1_macro'])} | "
                     f"{'[' + num(ci[0], 3) + '; ' + num(ci[1], 3) + ']' if ci else '–'} | {num(r['test_accuracy'])} |")
    lines.append(f"| **Media ± desv.** | – | {mean_sd(summary['val_f1_macro'])} | "
                 f"{mean_sd(summary['val_f1_macro_sin_clases_de_un_video']) if single else '–'} | "
                 f"{mean_sd(summary['test_f1_macro'])} | – | {mean_sd(summary['test_accuracy'])} |")
    lines += ["", "## F1 por clase en test", "", "| Clase | Media ± desv. | Mín. | Máx. |", "| --- | ---: | ---: | ---: |"]
    for label in labels:
        s = summary["test_f1_por_clase"][label]
        lines.append(f"| {label} | {mean_sd(s)} | {num(s['min'])} | {num(s['max'])} |")
    duplicates = [f"{r['seed']}: {', '.join(r['replicas_identicas'])}" for r in rows if r["replicas_identicas"]]
    if duplicates:
        lines += ["", "Réplicas con checkpoint idéntico (contadas una vez): " + "; ".join(duplicates) + "."]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps({"resumen": summary, "por_semilla": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
