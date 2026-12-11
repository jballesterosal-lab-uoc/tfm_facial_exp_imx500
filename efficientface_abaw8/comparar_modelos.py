"""Compara dos modelos FP32 entrenados con varias semillas sobre los mismos fotogramas de test.

Para cada regla de selección de época se pasan los ficheros de predicciones de cada modelo (uno por
semilla). El script calcula:
- el F1 macro y la exactitud por semilla, la media ± desviación de cada modelo y la diferencia B − A
  emparejada por semilla (la misma semilla comparte el submuestreo temporal de cada época), con su
  prueba t emparejada;
- intervalos de confianza del 95 % por bootstrap con los vídeos de origen del test como unidad (los
  fotogramas de un vídeo están correlacionados; las variantes izquierda/derecha y los clips de un mismo
  vídeo se agrupan con abaw.video_group). Se dan dos versiones: con los modelos fijos (solo varía el
  test) y remuestreando también las semillas, emparejadas entre modelos.
El F1 se calcula con la misma fórmula que metricas.classification_metrics.

Uso (desde efficientface_abaw8; la semilla se lee del nombre de la carpeta, «_s<semilla>»):
    python comparar_modelos.py --labels ../tfm_facial_imx500/datos_abaw_v2/labels.txt \
        --name-a EfficientFace --a resultados/evaluacion_epoca_final/fp32_efficientface_s4*/predicciones_test_epoca_final.npz \
        --name-b MobileNetV2 --b resultados/evaluacion_epoca_final/fp32_{propio,abaw8}_s4*/predicciones_test_epoca_final.npz \
        --rule "época final" --output resultados/comparacion_epoca_final
Genera <output>.json y <output>.md.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from abaw import video_group
from metricas import utf8_console

FIELDS = ("videos", "video_index", "frame", "label")


def num(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def seed_of(path):
    for part in reversed(Path(path).parts):
        match = re.search(r"_s(\d+)(?:_|$)", part)
        if match:
            return int(match[1])
    raise ValueError(f"No se encuentra la semilla («_s<semilla>») en {path}")


def load(paths, reference):
    runs = {}
    for path in paths:
        data = np.load(path)
        if reference is None:
            reference = {key: data[key] for key in FIELDS}
        elif not all(np.array_equal(data[key], reference[key]) for key in FIELDS):
            raise ValueError(f"{path}: no son los mismos fotogramas de test que el primer fichero")
        seed = seed_of(path)
        if seed in runs:
            raise ValueError(f"Semilla {seed} repetida en un mismo modelo: {path}")
        runs[seed] = {"path": str(path), "predicted": data["predicted"]}
    return runs, reference


def counts_by_group(label, predicted, group, n_groups, n_classes):
    """Aciertos, predicciones y soporte por grupo de vídeo y clase: matrices [grupos, clases]."""
    tp = np.zeros((n_groups, n_classes)); pred = np.zeros((n_groups, n_classes)); sup = np.zeros((n_groups, n_classes))
    np.add.at(sup, (group, label), 1)
    np.add.at(pred, (group, predicted), 1)
    hit = label == predicted
    np.add.at(tp, (group[hit], label[hit]), 1)
    return tp, pred, sup


def macro_f1(tp, pred, sup):
    """F1 macro como metricas.classification_metrics: 2·TP / max(predichas + soporte, 1)."""
    return (2 * tp / np.maximum(pred + sup, 1)).mean(axis=-1)


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"media": float(values.mean()), "desv": float(values.std(ddof=1)) if values.size > 1 else None}


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--name-a", required=True)
    parser.add_argument("--a", type=Path, nargs="+", required=True, help="Predicciones del modelo A, una por semilla")
    parser.add_argument("--name-b", required=True)
    parser.add_argument("--b", type=Path, nargs="+", required=True, help="Predicciones del modelo B, una por semilla")
    parser.add_argument("--rule", required=True, help="Regla de selección de época, para el informe")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="Semilla del bootstrap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    labels = [line.strip() for line in args.labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    runs_a, reference = load(args.a, None)
    runs_b, reference = load(args.b, reference)
    seeds = sorted(runs_a)
    if sorted(runs_b) != seeds:
        raise ValueError(f"Las semillas no coinciden: {seeds} frente a {sorted(runs_b)}")

    label = reference["label"]
    names = [video_group(str(video)) for video in reference["videos"]]
    group_names = sorted(set(names))
    group_of_video = np.array([group_names.index(name) for name in names])
    group = group_of_video[reference["video_index"]]
    n_groups, n_classes = len(group_names), len(labels)

    per_seed, counts = [], {"a": [], "b": []}
    for seed in seeds:
        row = {"seed": seed}
        for key, runs in (("a", runs_a), ("b", runs_b)):
            predicted = runs[seed]["predicted"]
            c = counts_by_group(label, predicted, group, n_groups, n_classes)
            counts[key].append(c)
            row[f"f1_{key}"] = float(macro_f1(*(m.sum(axis=0) for m in c)))
            row[f"exactitud_{key}"] = float(np.mean(predicted == label))
        row["dif_f1"] = row["f1_b"] - row["f1_a"]
        per_seed.append(row)

    f1_a = np.array([r["f1_a"] for r in per_seed]); f1_b = np.array([r["f1_b"] for r in per_seed])
    diff = f1_b - f1_a
    t_test = scipy_stats.ttest_rel(f1_b, f1_a) if len(seeds) > 1 else None

    # Bootstrap por vídeo de origen: W[b, g] = veces que el grupo g entra en la réplica b.
    rng = np.random.default_rng(args.seed)
    W = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
                  for _ in range(args.bootstrap)]).astype(np.float64)
    boot = {}
    for key in ("a", "b"):
        # [semillas, réplicas]: F1 macro de cada modelo entrenado en cada réplica del test
        boot[key] = np.stack([macro_f1(W @ tp, W @ pred, W @ sup) for tp, pred, sup in counts[key]])
    fixed = {"a": boot["a"].mean(axis=0), "b": boot["b"].mean(axis=0)}
    seed_idx = rng.integers(0, len(seeds), (args.bootstrap, len(seeds)))  # mismas semillas en A y B
    columns = np.arange(args.bootstrap)[:, None]
    both = {key: boot[key].T[columns, seed_idx].mean(axis=1) for key in ("a", "b")}

    def interval(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return [float(low), float(high)]

    result = {
        "regla": args.rule, "modelo_a": args.name_a, "modelo_b": args.name_b, "semillas": seeds,
        "fotogramas_test": int(label.size), "grupos_de_video_test": n_groups,
        "bootstrap": {"replicas": args.bootstrap, "semilla": args.seed, "unidad": "vídeo de origen (abaw.video_group)"},
        "por_semilla": per_seed,
        "f1_a": summary(f1_a), "f1_b": summary(f1_b), "dif_f1_b_menos_a": summary(diff),
        "semillas_con_b_mejor": int((diff > 0).sum()),
        "prueba_t_emparejada": None if t_test is None else {"t": float(t_test.statistic), "p_bilateral": float(t_test.pvalue)},
        "ic95_modelos_fijos": {"f1_a": interval(fixed["a"]), "f1_b": interval(fixed["b"]),
                               "dif_f1": interval(fixed["b"] - fixed["a"]),
                               "prob_dif_positiva": float(np.mean(fixed["b"] > fixed["a"]))},
        "ic95_videos_y_semillas": {"f1_a": interval(both["a"]), "f1_b": interval(both["b"]),
                                   "dif_f1": interval(both["b"] - both["a"]),
                                   "prob_dif_positiva": float(np.mean(both["b"] > both["a"]))},
        "ficheros": {"a": {s: runs_a[s]["path"] for s in seeds}, "b": {s: runs_b[s]["path"] for s in seeds}},
    }

    a, b = args.name_a, args.name_b
    ci = lambda pair: f"[{num(pair[0])}; {num(pair[1])}]"  # noqa: E731
    lines = [f"# {b} frente a {a}: F1 macro de test ({args.rule})", "",
             f"Test: {label.size} fotogramas de {n_groups} vídeos de origen. Semillas: {', '.join(map(str, seeds))}. "
             f"Diferencia = {b} − {a}, emparejada por semilla.", "",
             f"| Semilla | {a} | {b} | Diferencia |", "| ---: | ---: | ---: | ---: |"]
    for r in per_seed:
        lines.append(f"| {r['seed']} | {num(r['f1_a'])} | {num(r['f1_b'])} | {num(r['dif_f1'])} |")
    m = lambda s: num(s["media"]) + ("" if s["desv"] is None else " ± " + num(s["desv"]))  # noqa: E731
    lines.append(f"| **Media ± desv.** | {m(result['f1_a'])} | {m(result['f1_b'])} | {m(result['dif_f1_b_menos_a'])} |")
    lines += ["", f"- {b} mejor en {result['semillas_con_b_mejor']} de {len(seeds)} semillas."]
    if t_test is not None:
        lines.append(f"- Prueba t emparejada por semilla (n = {len(seeds)}): t = {num(t_test.statistic, 2)}, "
                     f"p bilateral = {num(t_test.pvalue, 3)}.")
    lines += [f"- IC 95 % por bootstrap de vídeos ({args.bootstrap} réplicas), modelos fijos: diferencia "
              f"{ci(result['ic95_modelos_fijos']['dif_f1'])}; {a} {ci(result['ic95_modelos_fijos']['f1_a'])}; "
              f"{b} {ci(result['ic95_modelos_fijos']['f1_b'])}.",
              f"- IC 95 % remuestreando vídeos y semillas: diferencia {ci(result['ic95_videos_y_semillas']['dif_f1'])}; "
              f"proporción de réplicas con {b} mejor: {num(result['ic95_videos_y_semillas']['prob_dif_positiva'], 3)}."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
