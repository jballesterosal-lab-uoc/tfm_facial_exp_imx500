"""F1 por clase en el test antes y después de la PTQ, por versión de modelo (época 10).

Lee las mismas carpetas que resumir_ptq.py (<modelo>_s<semilla>_e10, de lanzar_ptq.sh) y, para una variante
(ptq_mse por defecto):
- por ejecución: F1 de cada clase en FP32 y tras la PTQ (media de las calibraciones con "estado": "ok") y su
  diferencia sobre los mismos fotogramas; también cuántos fotogramas se predicen de cada clase;
- por modelo: media ± desviación entre semillas de entrenamiento de la diferencia por clase y número de
  semillas en las que baja.
Es descriptivo: sin IC ni corrección. La media de las 8 diferencias por clase es la ΔF1 macro de resumir_ptq.py.

Uso (desde efficientface_abaw8):
    python f1_por_clase_ptq.py resultados/ptq/*_e10 ../ddamfn_abaw8/resultados/ptq/*_e10 \
        --output ../ddamfn_abaw8/resultados/ptq/f1_por_clase_ptq_mse
Genera <output>.json y <output>.md. Solo necesita numpy.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

CLASES = ["Neutral", "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Other"]  # orden de ABAW
K = len(CLASES)
NAME = re.compile(r"(?P<modelo>.+)_s(?P<semilla>\d+)_e10$")


def f1_por_clase(y, p):
    """F1 de cada clase (0 si la clase no aparece ni se predice), como en comparar_modelos.macro_f1."""
    tp = np.bincount(y[p == y], minlength=K).astype(np.float64)
    predichas = np.bincount(p, minlength=K).astype(np.float64)
    soporte = np.bincount(y, minlength=K).astype(np.float64)
    denominador = predichas + soporte
    return np.divide(2 * tp, denominador, out=np.zeros(K), where=denominador > 0)


def cargar(ruta):
    with np.load(ruta, allow_pickle=False) as datos:
        return {clave: datos[clave] for clave in ("pred", "etiqueta", "frame")}


def num(valor, cifras=4, signo=False):
    texto = f"{valor:+.{cifras}f}" if signo else f"{valor:.{cifras}f}"
    return texto.replace(".", ",").replace("-", "−")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="Carpetas <modelo>_s<semilla>_e10")
    parser.add_argument("--variante", default="ptq_mse")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    filas, referencia = [], None
    for carpeta in sorted(p for p in args.runs if p.is_dir()):
        nombre = NAME.match(carpeta.name)
        if not nombre:
            continue
        fp32 = cargar(carpeta / "fp32" / "pred_test.npz")
        if referencia is None:
            referencia = fp32
        elif not (np.array_equal(fp32["frame"], referencia["frame"])
                  and np.array_equal(fp32["etiqueta"], referencia["etiqueta"])):
            raise SystemExit(f"{carpeta}: los fotogramas de test no coinciden con los de la primera ejecución")
        y = fp32["etiqueta"].astype(np.int64)
        p_fp32 = fp32["pred"].astype(np.int64)
        calibraciones = {}
        for sub in sorted(carpeta.glob(f"{args.variante}_s*")):
            info = json.loads((sub / "info_cuantizacion.json").read_text(encoding="utf-8"))
            if info.get("estado") != "ok":
                print(f"AVISO: {sub} terminó con estado {info.get('estado')}; se omite")
                continue
            pred = cargar(sub / "pred_test.npz")
            if not np.array_equal(pred["frame"], fp32["frame"]):
                raise SystemExit(f"{sub}: fotogramas distintos de los de FP32")
            calibraciones[int(info["semilla_calib"])] = pred["pred"].astype(np.int64)
        if not calibraciones:
            print(f"AVISO: {carpeta} no tiene ejecuciones correctas de {args.variante}; se omite")
            continue
        f1_fp32 = f1_por_clase(y, p_fp32)
        f1_ptq = np.mean([f1_por_clase(y, p) for p in calibraciones.values()], axis=0)
        filas.append({
            "modelo": nombre["modelo"], "semilla": int(nombre["semilla"]), "carpeta": str(carpeta),
            "calibraciones": sorted(calibraciones),
            "f1_fp32": dict(zip(CLASES, f1_fp32.tolist())), "f1_ptq": dict(zip(CLASES, f1_ptq.tolist())),
            "delta": dict(zip(CLASES, (f1_ptq - f1_fp32).tolist())),
            "delta_f1_macro": float((f1_ptq - f1_fp32).mean()),
            "predichos_fp32": dict(zip(CLASES, np.bincount(p_fp32, minlength=K).tolist())),
            "predichos_ptq": dict(zip(CLASES, np.mean([np.bincount(p, minlength=K) for p in calibraciones.values()],
                                                      axis=0).tolist())),
        })
    if not filas:
        raise SystemExit("No hay ejecuciones que resumir")

    modelos = sorted({f["modelo"] for f in filas})
    por_modelo = {}
    for modelo in modelos:
        mias = [f for f in filas if f["modelo"] == modelo]
        d = np.array([[f["delta"][c] for c in CLASES] for f in mias])
        base = np.array([[f["f1_fp32"][c] for c in CLASES] for f in mias])
        por_modelo[modelo] = {
            "semillas": [f["semilla"] for f in mias],
            "f1_fp32_media": dict(zip(CLASES, base.mean(0).tolist())),
            "delta_media": dict(zip(CLASES, d.mean(0).tolist())),
            "delta_desv": dict(zip(CLASES, (d.std(0, ddof=1) if len(mias) > 1 else np.full(K, np.nan)).tolist())),
            "semillas_con_caida": dict(zip(CLASES, (d < 0).sum(0).tolist())),
            "delta_f1_macro_media": float(d.mean()),
        }

    lineas = [f"# F1 por clase en el test: PTQ ({args.variante}) frente a FP32, época 10", "",
              f"Test: {referencia['etiqueta'].size} fotogramas. Diferencia = F1 PTQ (media de las calibraciones) − F1 "
              "FP32 de cada clase, sobre los mismos fotogramas; media ± desviación entre semillas de entrenamiento y, "
              "entre paréntesis, semillas en las que baja. Descriptivo: sin IC ni corrección.", "",
              "| Modelo | n | " + " | ".join(CLASES) + " | F1 macro |",
              "| --- | ---: | " + " | ".join("---:" for _ in CLASES) + " | ---: |"]
    for modelo in modelos:
        s = por_modelo[modelo]
        n = len(s["semillas"])
        celdas = [f"{num(s['delta_media'][c], signo=True)} ± {num(s['delta_desv'][c])} ({s['semillas_con_caida'][c]}/{n})"
                  for c in CLASES]
        lineas.append(f"| {modelo} | {n} | " + " | ".join(celdas) + f" | {num(s['delta_f1_macro_media'], signo=True)} |")
    lineas += ["", "## F1 FP32 por clase (media de las semillas)", "",
               "| Modelo | " + " | ".join(CLASES) + " |", "| --- | " + " | ".join("---:" for _ in CLASES) + " |"]
    for modelo in modelos:
        lineas.append(f"| {modelo} | " + " | ".join(num(por_modelo[modelo]["f1_fp32_media"][c]) for c in CLASES) + " |")
    lineas += ["", "## Fotogramas predichos de cada clase, FP32 → PTQ (media de las calibraciones)", "",
               "| Modelo | Semilla | " + " | ".join(CLASES) + " |", "| --- | ---: | " + " | ".join("---" for _ in CLASES) + " |"]
    for f in filas:
        lineas.append(f"| {f['modelo']} | {f['semilla']} | " + " | ".join(
            f"{f['predichos_fp32'][c]} → {f['predichos_ptq'][c]:.0f}" for c in CLASES) + " |")

    resultado = {"variante": args.variante, "clases": CLASES, "fotogramas_test": int(referencia["etiqueta"].size),
                 "por_ejecucion": filas, "por_modelo": por_modelo}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
