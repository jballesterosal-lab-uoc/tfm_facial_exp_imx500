"""Resume la PTQ de varias semillas de entrenamiento y de dos modelos: degradación FP32 → PTQ y comparación.

Lee las carpetas de cuantizar_variantes.py (vía cuantizar_modelo.py / lanzar_ptq.sh) con nombre
<modelo>_s<semilla>_e10 y, para una variante (ptq_mse por defecto):
- por ejecución: F1 macro y exactitud FP32 y PTQ en el test (cada semilla de calibración y su media), ΔF1
  emparejado (mismos fotogramas), concordancia de predicciones FP32-PTQ, memoria del informe del conversor
  (semilla de calibración 42) y número de avisos del conversor;
- por modelo: media ± desviación entre semillas de entrenamiento y la desviación entre calibraciones dentro de
  cada semilla (ruido de la calibración), con IC 95 % de ΔF1 por bootstrap de vídeos de origen;
- entre modelos (si hay dos con las mismas semillas): diferencia de F1 PTQ emparejada por semilla, prueba t e
  IC 95 % por bootstrap de vídeos, junto a la misma diferencia en FP32.
La variante que se elegiría para el sensor se decide con la validación en comparar_variantes.py, no aquí.

Uso (desde efficientface_abaw8):
    python resumir_ptq.py resultados/ptq/*_e10 --output resultados/ptq/resumen_ptq_mse
Genera <output>.json y <output>.md.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from comparar_modelos import counts_by_group, macro_f1
from metricas import utf8_console

K = 8
NAME = re.compile(r"(?P<modelo>.+)_s(?P<semilla>\d+)_e10$")


def num(value, digits=4):
    return "–" if value is None else f"{value:.{digits}f}".replace(".", ",")


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {"media": float(values.mean()), "desv": float(values.std(ddof=1)) if values.size > 1 else None}


def mean_sd(s):
    return num(s["media"]) + ("" if s["desv"] is None else " ± " + num(s["desv"]))


def load_pred(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("pred", "etiqueta", "video", "frame", "grupo")}


def memory(folder):
    reports = sorted((folder / "conversor").glob("*MemoryReport.json")) if (folder / "conversor").exists() else []
    if not reports:
        return None
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    report = report.get("Memory Report", report)  # el conversor 3.18.2 anida el informe bajo esta clave
    log = folder / "conversor.log"
    warnings = sum("WARN" in line for line in log.read_text(encoding="utf-8").splitlines()) if log.exists() else None
    return {"uso": report.get("Memory Usage"), "utilizacion": report.get("Memory Utilization"),
            "cabe": report.get("Fit In Chip"), "modelo": report.get("Model Memory Physical Size"),
            "ejecucion": report.get("Runtime Memory Physical Size"), "avisos": warnings}


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="Carpetas <modelo>_s<semilla>_e10")
    parser.add_argument("--variante", default="ptq_mse")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="Semilla del bootstrap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference, groups, runs = None, None, {}
    for path in sorted(p for p in args.runs if p.is_dir()):
        match = NAME.match(path.name)
        if not match:
            continue
        fp32 = load_pred(path / "fp32" / "pred_test.npz")
        if reference is None:
            reference = fp32
            names = sorted(set(fp32["grupo"].astype(str)))
            groups = np.searchsorted(names, fp32["grupo"].astype(str))
            n_groups = len(names)
        elif not all(np.array_equal(fp32[k], reference[k]) for k in ("video", "frame", "etiqueta")):
            raise ValueError(f"{path}: los fotogramas de test no coinciden con los de la primera ejecución")
        label = reference["etiqueta"].astype(np.int64)
        calibrations = {}
        for folder in sorted(path.glob(f"{args.variante}_s*")):
            info = json.loads((folder / "info_cuantizacion.json").read_text(encoding="utf-8"))
            if info.get("estado") != "ok":
                print(f"AVISO: {folder} terminó con estado {info.get('estado')}: {info.get('error', '')}")
                continue
            pred = load_pred(folder / "pred_test.npz")
            if not np.array_equal(pred["frame"], reference["frame"]):
                raise ValueError(f"{folder}: fotogramas distintos de los de FP32")
            calibrations[int(info["semilla_calib"])] = {
                "pred": pred["pred"].astype(np.int64), "memoria": memory(folder),
                "onnx_vs_torch": (info.get("onnx_vs_torch") or {}).get("concordancia_pred"),
                "conversor_codigo": (info.get("conversor") or {}).get("codigo_salida")}
        if not calibrations:
            print(f"AVISO: {path} no tiene ejecuciones correctas de {args.variante}; se omite")
            continue
        runs[(match["modelo"], int(match["semilla"]))] = {"path": path, "fp32": fp32["pred"].astype(np.int64),
                                                          "calib": calibrations}
    if not runs:
        raise SystemExit("No hay ejecuciones que resumir")
    label = reference["etiqueta"].astype(np.int64)

    rng = np.random.default_rng(args.seed)
    W = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
                  for _ in range(args.bootstrap)]).astype(np.float64)

    def f1_point(pred):
        return float(macro_f1(*(m.sum(axis=0) for m in counts_by_group(label, pred, groups, n_groups, K))))

    def f1_boot(pred):
        tp, pr, sup = counts_by_group(label, pred, groups, n_groups, K)
        return macro_f1(W @ tp, W @ pr, W @ sup)

    rows, boot = [], {}
    for (model, seed), run in sorted(runs.items()):
        f1_fp32 = f1_point(run["fp32"])
        f1_q = {c: f1_point(d["pred"]) for c, d in sorted(run["calib"].items())}
        concord = [float(np.mean(d["pred"] == run["fp32"])) for d in run["calib"].values()]
        first = run["calib"][min(run["calib"])]
        rows.append({
            "modelo": model, "semilla": seed, "carpeta": str(run["path"]), "f1_fp32": f1_fp32,
            "exactitud_fp32": float(np.mean(run["fp32"] == label)),
            "f1_ptq_por_calibracion": f1_q, "f1_ptq": float(np.mean(list(f1_q.values()))),
            "desv_entre_calibraciones": float(np.std(list(f1_q.values()), ddof=1)) if len(f1_q) > 1 else None,
            "exactitud_ptq": float(np.mean([np.mean(d["pred"] == label) for d in run["calib"].values()])),
            "delta_f1": float(np.mean(list(f1_q.values()))) - f1_fp32, "concordancia": float(np.mean(concord)),
            "memoria_conversor": first["memoria"], "conversor_codigo": first["conversor_codigo"],
            "onnx_vs_torch": first["onnx_vs_torch"]})
        boot[(model, seed)] = {"fp32": f1_boot(run["fp32"]),
                               "ptq": np.mean([f1_boot(d["pred"]) for d in run["calib"].values()], axis=0)}

    def interval(values):
        low, high = np.percentile(values, [2.5, 97.5])
        return [float(low), float(high)]

    models = sorted({r["modelo"] for r in rows})
    per_model = {}
    for model in models:
        mine = [r for r in rows if r["modelo"] == model]
        seeds = [r["semilla"] for r in mine]
        b_fp32 = np.mean([boot[(model, s)]["fp32"] for s in seeds], axis=0)
        b_ptq = np.mean([boot[(model, s)]["ptq"] for s in seeds], axis=0)
        per_model[model] = {
            "semillas": seeds, "f1_fp32": summary([r["f1_fp32"] for r in mine]),
            "f1_ptq": summary([r["f1_ptq"] for r in mine]), "delta_f1": summary([r["delta_f1"] for r in mine]),
            "ic95_delta_f1_videos": interval(b_ptq - b_fp32),
            "desv_entre_calibraciones_media": float(np.mean([r["desv_entre_calibraciones"] for r in mine
                                                             if r["desv_entre_calibraciones"] is not None] or [np.nan])),
            "concordancia": summary([r["concordancia"] for r in mine]),
            "exactitud_fp32": summary([r["exactitud_fp32"] for r in mine]),
            "exactitud_ptq": summary([r["exactitud_ptq"] for r in mine])}

    comparison = None
    if len(models) == 2:
        a, b = models
        common = sorted(set(per_model[a]["semillas"]) & set(per_model[b]["semillas"]))
        if len(common) >= 2:
            get = {(r["modelo"], r["semilla"]): r for r in rows}
            d_ptq = np.array([get[(b, s)]["f1_ptq"] - get[(a, s)]["f1_ptq"] for s in common])
            d_fp32 = np.array([get[(b, s)]["f1_fp32"] - get[(a, s)]["f1_fp32"] for s in common])
            t = scipy_stats.ttest_rel([get[(b, s)]["f1_ptq"] for s in common], [get[(a, s)]["f1_ptq"] for s in common])
            mean_boot = lambda m, key: np.mean([boot[(m, s)][key] for s in common], axis=0)  # noqa: E731
            comparison = {"modelo_a": a, "modelo_b": b, "semillas": common,
                          "dif_f1_ptq": summary(d_ptq), "dif_f1_fp32": summary(d_fp32),
                          "semillas_con_b_mejor_ptq": int((d_ptq > 0).sum()),
                          "prueba_t_ptq": {"t": float(t.statistic), "p_bilateral": float(t.pvalue)},
                          "ic95_dif_f1_ptq_videos": interval(mean_boot(b, "ptq") - mean_boot(a, "ptq")),
                          "ic95_dif_f1_fp32_videos": interval(mean_boot(b, "fp32") - mean_boot(a, "fp32"))}

    lines = [f"# PTQ ({args.variante}) frente a FP32 en el test, época 10", "",
             f"Test: {label.size} fotogramas de {n_groups} vídeos de origen. F1 PTQ = media de las semillas de "
             "calibración; ΔF1 = F1 PTQ − F1 FP32 sobre los mismos fotogramas. Memoria: informe del conversor "
             "(calibración 42).", "",
             "| Modelo | Semilla | F1 FP32 | F1 PTQ por calibración | F1 PTQ | ΔF1 | Concordancia | Memoria | Avisos del conversor |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: |"]
    for r in rows:
        mem = r["memoria_conversor"] or {}
        calib = "; ".join(f"{c}: {num(v)}" for c, v in r["f1_ptq_por_calibracion"].items())
        lines.append(f"| {r['modelo']} | {r['semilla']} | {num(r['f1_fp32'])} | {calib} | {num(r['f1_ptq'])} | "
                     f"{num(r['delta_f1'])} | {num(r['concordancia'])} | {mem.get('uso', '–')} ({mem.get('utilizacion', '–')}) | "
                     f"{mem.get('avisos', '–')} |")
    lines += ["", "## Por modelo (media ± desviación entre semillas de entrenamiento)", "",
              "| Modelo | n | F1 FP32 | F1 PTQ | ΔF1 | IC 95 % ΔF1 (vídeos) | DT entre calibraciones | Concordancia | Exactitud FP32 → PTQ |",
              "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
    for model in models:
        s = per_model[model]
        ci = s["ic95_delta_f1_videos"]
        lines.append(f"| {model} | {len(s['semillas'])} | {mean_sd(s['f1_fp32'])} | {mean_sd(s['f1_ptq'])} | "
                     f"{mean_sd(s['delta_f1'])} | [{num(ci[0])}; {num(ci[1])}] | {num(s['desv_entre_calibraciones_media'])} | "
                     f"{mean_sd(s['concordancia'])} | {mean_sd(s['exactitud_fp32'])} → {mean_sd(s['exactitud_ptq'])} |")
    if comparison:
        c = comparison
        lines += ["", f"## {c['modelo_b']} − {c['modelo_a']} (emparejado por semilla)", "",
                  "| | Diferencia de F1 macro | IC 95 % (vídeos) |", "| --- | ---: | --- |",
                  f"| FP32 | {mean_sd(c['dif_f1_fp32'])} | [{num(c['ic95_dif_f1_fp32_videos'][0])}; {num(c['ic95_dif_f1_fp32_videos'][1])}] |",
                  f"| PTQ | {mean_sd(c['dif_f1_ptq'])} | [{num(c['ic95_dif_f1_ptq_videos'][0])}; {num(c['ic95_dif_f1_ptq_videos'][1])}] |",
                  "", f"{c['modelo_b']} mejor tras la PTQ en {c['semillas_con_b_mejor_ptq']} de {len(c['semillas'])} semillas; "
                  f"prueba t emparejada: t = {num(c['prueba_t_ptq']['t'], 2)}, p = {num(c['prueba_t_ptq']['p_bilateral'], 3)}."]
    result = {"variante": args.variante, "fotogramas_test": int(label.size), "grupos_de_video": n_groups,
              "bootstrap": {"replicas": args.bootstrap, "semilla": args.seed},
              "por_ejecucion": rows, "por_modelo": per_model, "comparacion": comparison}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
                                                encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
