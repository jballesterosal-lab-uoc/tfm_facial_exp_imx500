"""Compara por pares las variantes de PTQ de una ejecución con una variante de referencia (ptq_mse por defecto).

comparar_variantes.py (cadena del 28/11) elige la variante con más F1 macro en validación y compara su ventaja
solo con la desviación entre semillas de calibración. Este script añade la incertidumbre del muestreo de
vídeos. Para cada variante y partición (validación y test):
- ΔF1 = F1(variante) − F1(referencia), con los mismos fotogramas y la misma semilla de calibración, y su IC 95 %
  por bootstrap de vídeos de origen (las dos variantes se evalúan sobre las mismas réplicas);
- p bilateral del bootstrap y p corregido por Holm según el número de variantes comparadas con la referencia;
- ΔF1 frente al FP32 con su IC, concordancia de predicciones con el FP32, clase más predicha y su fracción, y
  rango de los logits (una salida constante da una sola clase y un rango casi nulo).
El F1 macro usa la misma fórmula que metricas.classification_metrics y comparar_modelos.py
(2·TP / max(predichas + soporte, 1)); se copia aquí para no depender de scipy.

La elección de la variante para el sensor se hace con la validación; el test solo se informa.

Uso (desde efficientface_abaw8):
    python comparar_variantes_pareado.py resultados/ptq/efficientface_s42_e10 resultados/ptq/mobilenetv2_s42_e10 \
        --output resultados/ptq/comparacion_pareada_s42
Genera <output>.json y <output>.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

K = 8
CLASES = ("Neutral", "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Other")  # orden de ABAW EXPR
CAMPOS = ("video", "frame", "etiqueta", "grupo")


def counts_by_group(label, predicted, group, n_groups, n_classes):
    """Aciertos, predicciones y soporte por grupo de vídeo y clase (igual que comparar_modelos.py)."""
    tp = np.zeros((n_groups, n_classes)); pred = np.zeros((n_groups, n_classes)); sup = np.zeros((n_groups, n_classes))
    np.add.at(sup, (group, label), 1)
    np.add.at(pred, (group, predicted), 1)
    hit = label == predicted
    np.add.at(tp, (group[hit], label[hit]), 1)
    return tp, pred, sup


def macro_f1(tp, pred, sup):
    return (2 * tp / np.maximum(pred + sup, 1)).mean(axis=-1)


def num(x, d=4):
    return f"{x:+.{d}f}".replace(".", ",") if x is not None else "—"


def holm(pvalues):
    orden = np.argsort(pvalues)
    m = len(pvalues)
    ajustados = np.empty(m)
    acumulado = 0.0
    for rango, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - rango) * pvalues[i]))
        ajustados[i] = acumulado
    return ajustados


def comparar(run: Path, particion: str, referencia: str, calib: int, n_boot: int, semilla: int) -> dict:
    fp32 = np.load(run / "fp32" / f"pred_{particion}.npz")
    sufijo = f"_s{calib}"
    variantes = sorted(p.parent.name[:-len(sufijo)] for p in run.glob(f"*{sufijo}/pred_{particion}.npz"))
    if referencia not in variantes:
        raise SystemExit(f"{run}: falta {referencia}{sufijo}")
    grupos, g = np.unique(fp32["grupo"], return_inverse=True)
    y = fp32["etiqueta"].astype(np.int64)
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(grupos), size=(n_boot, len(grupos)))

    def cuentas(pred):
        return counts_by_group(y, pred.astype(np.int64), g, len(grupos), K)

    def f1_punto(c):
        return float(macro_f1(*(m.sum(0) for m in c)))

    def f1_boot(c):
        return macro_f1(*(m[idx].sum(1) for m in c))

    def ic(valores):
        return [float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))]

    c_fp32 = cuentas(fp32["pred"])
    f1_fp32, boot_fp32 = f1_punto(c_fp32), f1_boot(c_fp32)
    datos = {}
    for v in variantes:
        d = np.load(run / f"{v}{sufijo}" / f"pred_{particion}.npz")
        for campo in CAMPOS:
            if not np.array_equal(d[campo], fp32[campo]):
                raise SystemExit(f"{run / (v + sufijo)}: {campo} no coincide con el FP32 ({particion})")
        c = cuentas(d["pred"])
        frac = np.bincount(d["pred"].astype(np.int64), minlength=K) / len(d["pred"])
        datos[v] = {"pred": d["pred"], "cuentas": c, "f1": f1_punto(c), "boot": f1_boot(c),
                    "exactitud": float((d["pred"] == y).mean()),
                    "concordancia_fp32": float((d["pred"] == fp32["pred"]).mean()),
                    "clase_mas_predicha": CLASES[int(frac.argmax())], "fraccion_clase_mas_predicha": float(frac.max()),
                    "rango_logits": float(np.ptp(d["logits"]))}
    ref = datos[referencia]
    filas = {}
    for v, x in datos.items():
        dif_fp32 = x["boot"] - boot_fp32
        fila = {k: x[k] for k in ("f1", "exactitud", "concordancia_fp32", "clase_mas_predicha",
                                  "fraccion_clase_mas_predicha", "rango_logits")}
        fila |= {"delta_fp32": x["f1"] - f1_fp32, "ic95_delta_fp32": ic(dif_fp32)}
        if v != referencia:
            dif = x["boot"] - ref["boot"]
            p = min(1.0, 2 * min(float((dif <= 0).mean()), float((dif >= 0).mean())))
            fila |= {"delta_ref": x["f1"] - ref["f1"], "ic95_delta_ref": ic(dif), "p_boot": p,
                     "concordancia_ref": float((x["pred"] == ref["pred"]).mean())}
        filas[v] = fila
    otras = [v for v in filas if v != referencia]
    for v, p in zip(otras, holm(np.array([filas[v]["p_boot"] for v in otras]))):
        filas[v]["p_holm"] = float(p)
    return {"n_fotogramas": int(len(y)), "n_videos": int(len(grupos)), "f1_fp32": f1_fp32, "variantes": filas}


def tabla(res: dict, referencia: str) -> list:
    n = f"{res['n_fotogramas']:,}".replace(",", ".")
    lineas = [f"FP32: F1 macro {res['f1_fp32']:.4f}".replace(".", ",")
              + f" · n = {n} fotogramas, {res['n_videos']} vídeos de origen", "",
              f"| Variante | F1 macro | ΔF1 vs FP32 [IC 95 %] | ΔF1 vs {referencia} [IC 95 %] | p (Holm) | "
              "Concordancia con FP32 | Clase más predicha | Rango de logits |",
              "|---|---|---|---|---|---|---|---|"]
    for v, f in sorted(res["variantes"].items(), key=lambda kv: (kv[0] != referencia, -kv[1]["f1"])):
        a, b = f["ic95_delta_fp32"]
        ref = "referencia" if v == referencia else (
            f"{num(f['delta_ref'])} [{num(f['ic95_delta_ref'][0])}; {num(f['ic95_delta_ref'][1])}]")
        p = "—" if v == referencia else f"{f['p_boot']:.3f} ({f['p_holm']:.3f})".replace(".", ",")
        constante = " ⚠ salida constante" if f["fraccion_clase_mas_predicha"] >= 0.99 else ""
        lineas.append(f"| {v} | {f['f1']:.4f}".replace(".", ",") + f" | {num(f['delta_fp32'])} [{num(a)}; {num(b)}] | "
                      f"{ref} | {p} | {100 * f['concordancia_fp32']:.1f} %".replace(".", ",")
                      + f" | {f['clase_mas_predicha']} ({100 * f['fraccion_clase_mas_predicha']:.1f} %)".replace(".", ",")
                      + f"{constante} | " + f"{f['rango_logits']:.3g}".replace(".", ",") + " |")
    return lineas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="Carpetas <modelo>_s<semilla>_e10 con la fase 2")
    parser.add_argument("--referencia", default="ptq_mse")
    parser.add_argument("--semilla-calib", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42, help="Semilla del bootstrap")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    resultado = {"referencia": args.referencia, "semilla_calib": args.semilla_calib, "bootstrap": args.bootstrap,
                 "seed": args.seed, "ejecuciones": {}}
    md = ["# Variantes de PTQ comparadas por pares con " + args.referencia, "",
          f"Semilla de calibración {args.semilla_calib}. IC 95 % y p bilateral por bootstrap de vídeos de origen "
          f"({args.bootstrap:_} réplicas, semilla {args.seed}); Holm corrige por el número de variantes comparadas "
          "con la referencia. La variante del sensor se elige con la validación; el test solo se informa.".replace("_", "."),
          ""]
    for run in args.runs:
        resultado["ejecuciones"][run.name] = {}
        md += [f"## {run.name}", ""]
        for particion, titulo in (("val", "Validación propia"), ("test", "Test")):
            res = comparar(run, particion, args.referencia, args.semilla_calib, args.bootstrap, args.seed)
            resultado["ejecuciones"][run.name][particion] = res
            md += [f"### {titulo}", ""] + tabla(res, args.referencia) + [""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
