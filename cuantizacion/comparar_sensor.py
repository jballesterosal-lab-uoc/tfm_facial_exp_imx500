#!/usr/bin/env python3
"""Compara las salidas del IMX500 (evaluar_test_sensor.py) con las referencias del PC.

Lee el paquete (test.json de preparar_subconjunto_sensor.py) y uno o varios
resultados del evaluador (resultado_sensor_*.json, una ejecución cada uno), y calcula:
  - F1 macro y exactitud del sensor en el subconjunto, y las de cada referencia del PC.
  - Frente a cada referencia (fp32, ptq_torch, ptq_onnx): concordancia top-1, cambios de
    acierto y ΔF1 macro (sensor − referencia) con IC del 95 % por bootstrap de vídeos de origen.
  - Frente a ptq_onnx: diferencia máxima de logits y fotogramas con diferencias.
  - Repetibilidad entre ejecuciones: fotogramas con predicción o logits distintos.
  - dnn_ms (mediana y p95) y reinyecciones.

  python comparar_sensor.py --paquete <carpeta del paquete> --sensor resultado_sensor_01.json resultado_sensor_02.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metricas_ptq import bootstrap_delta_f1, comparar_predicciones, metricas


def cargar_resultado(ruta: Path, ids: list[str], n_clases: int) -> dict:
    informe = json.loads(ruta.read_text(encoding="utf-8"))
    por_id = {m["image_id"]: m for m in informe["samples"]}
    presentes = np.array([i in por_id for i in ids])
    logits = np.full((len(ids), n_clases), np.nan)
    for k, i in enumerate(ids):
        if i in por_id:
            logits[k] = por_id[i]["logits"]
    return {"nombre": ruta.stem, "estado": informe.get("status"), "presentes": presentes, "logits": logits,
            "pred": np.where(presentes, np.nan_to_num(logits, nan=-np.inf).argmax(1), -1),
            "dnn_ms": [m["dnn_ms"] for m in informe["samples"] if m.get("dnn_ms") is not None],
            "intentos": [m["attempts"] for m in informe["samples"]],
            "model_sha256": informe.get("model_sha256")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paquete", required=True, type=Path)
    p.add_argument("--sensor", required=True, nargs="+", type=Path)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--salida", type=Path, default=None)
    args = p.parse_args()

    paquete = json.loads((args.paquete / "test.json").read_text(encoding="utf-8"))
    etiquetas, muestras = paquete["labels"], paquete["samples"]
    k = len(etiquetas)
    ids = [m["image_id"] for m in muestras]
    y = np.array([m["expected_index"] for m in muestras])
    grupos = np.array([m["grupo"] for m in muestras])
    referencias = {n: np.array([m[n]["logits"] for m in muestras]) for n in paquete["reference_metrics"]}

    informe = {"paquete": str(args.paquete), "variante": paquete.get("origen", {}).get("variante"),
               "n_paquete": len(ids),
               "pc": {n: metricas(y, l.argmax(1), k)["f1_macro"] for n, l in referencias.items()}, "sensor": {}}
    ejecuciones = [cargar_resultado(r, ids, k) for r in args.sensor]
    for e in ejecuciones:
        m = e["presentes"]
        res = {"estado": e["estado"], "n_con_salida": int(m.sum()), "n_sin_salida": int((~m).sum()),
               "model_sha256": e["model_sha256"]}
        if m.any():
            ys, ps, g = y[m], e["pred"][m], grupos[m]
            mm = metricas(ys, ps, k, etiquetas)
            res.update({"f1_macro": mm["f1_macro"], "exactitud": mm["exactitud"],
                        "f1_por_clase": {c: d["f1"] for c, d in mm["por_clase"].items()},
                        "matriz_confusion": mm["matriz_confusion"]})
            for n, l in referencias.items():
                pr = l[m].argmax(1)
                res[f"vs_{n}"] = comparar_predicciones(ys, pr, ps) | {
                    "bootstrap": bootstrap_delta_f1(ys, pr, ps, g, k, args.n_boot)}
                if n == "ptq_onnx":
                    dif = np.abs(e["logits"][m] - l[m]).max(1)
                    res[f"vs_{n}"].update({"max_abs_dif_logits": float(dif.max()),
                                           "n_con_dif_logits_mayor_1e-6": int((dif > 1e-6).sum()),
                                           "ids_discrepantes": [ids[j] for j in np.flatnonzero(m)[pr != ps]]})
            res["dnn_ms_mediana"] = float(np.median(e["dnn_ms"])) if e["dnn_ms"] else None
            res["dnn_ms_p95"] = float(np.percentile(e["dnn_ms"], 95)) if e["dnn_ms"] else None
            res["muestras_con_reinyeccion"] = int(sum(a > 1 for a in e["intentos"]))
            res["max_intentos"] = int(max(e["intentos"]))
        informe["sensor"][e["nombre"]] = res

    if len(ejecuciones) > 1:
        base = ejecuciones[0]
        informe["repetibilidad"] = {}
        for e in ejecuciones[1:]:
            m = base["presentes"] & e["presentes"]
            informe["repetibilidad"][f"{base['nombre']}_vs_{e['nombre']}"] = {
                "n_comunes": int(m.sum()),
                "n_pred_distinta": int((base["pred"][m] != e["pred"][m]).sum()),
                "n_logits_distintos": int((np.abs(base["logits"][m] - e["logits"][m]).max(1) > 0).sum()),
                "mismo_modelo": base["model_sha256"] == e["model_sha256"]}

    salida = args.salida or args.paquete / "comparacion_sensor.json"
    salida.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")
    print("F1 macro en el subconjunto (PC):", {n: round(v, 4) for n, v in informe["pc"].items()})
    for nombre, r in informe["sensor"].items():
        if "f1_macro" not in r:
            print(f"{nombre}: sin salidas ({r['estado']})")
            continue
        b = r["vs_fp32"]["bootstrap"]
        linea = (f"{nombre} [{r['estado']}]: F1 {r['f1_macro']:.4f} · concordancia FP32 {r['vs_fp32']['concordancia']:.4f}"
                 f" · ΔF1 vs FP32 {b['delta_f1_macro']:+.4f} [{b['ic95_inf']:+.4f}, {b['ic95_sup']:+.4f}]")
        if "vs_ptq_onnx" in r:
            linea += f" · concordancia ONNX {r['vs_ptq_onnx']['concordancia']:.4f}"
        print(linea + f" · sin salida {r['n_sin_salida']} · dnn_ms mediana {r['dnn_ms_mediana']}")
    for par, r in informe.get("repetibilidad", {}).items():
        print(f"Repetibilidad {par}: {r['n_logits_distintos']} fotogramas con logits distintos de {r['n_comunes']}")
    print(f"Informe completo: {salida}")


if __name__ == "__main__":
    main()
