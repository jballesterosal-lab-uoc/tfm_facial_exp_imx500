"""Resume la evaluación de ptq_mse en el IMX500 de los dos modelos (último paso de pi_sensor.sh analizar).

Lee, para cada modelo, de la carpeta sensor_pi/:
- analisis/<modelo>_comparacion_sensor.json (comparar_sensor.py): F1 del sensor en el subconjunto, concordancia y
  ΔF1 frente al FP32, a la simulación de MCT (ptq_torch) y al ONNX (ptq_onnx), repetibilidad y dnn_ms;
- resultados/vivo/<modelo>_escena_*.json (prueba_en_vivo.py): dnn_ms y salidas por segundo de cada ejecución;
- modelos/<modelo>/origen.json (pc_sensor.sh preparar): memoria según el informe del conversor.
Además compara los dos modelos en el sensor sobre los mismos fotogramas y bytes: ΔF1 (MobileNetV2 −
EfficientFace) de la primera ejecución completa de cada uno, con IC 95 % por bootstrap de vídeos de origen
(metricas_ptq.bootstrap_delta_f1), junto a la misma diferencia en FP32 y en ptq_torch sobre el subconjunto.
Es una sola semilla de entrenamiento por modelo: la comparación con 5 semillas es la del PC.

Uso (pi_sensor.sh analizar lo lanza así desde sensor_pi/, en la Pi o en el PC; solo necesita numpy):
    PYTHONPATH=../../tfm_facial_imx500/cuantizacion python3 ../resumir_sensor.py --sensor-pi . \
        --output analisis/resumen_sensor
Genera <output>.json y <output>.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from metricas_ptq import bootstrap_delta_f1

MODELOS = (("efficientface", "EfficientFace"), ("mobilenetv2", "MobileNetV2"))


def leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def num(x, d=4, signo=False):
    if x is None:
        return "—"
    return (f"{x:+.{d}f}" if signo else f"{x:.{d}f}").replace(".", ",")


def rango(valores, d=2):
    valores = [v for v in valores if v is not None]
    if not valores:
        return "—"
    return num(min(valores), d) if min(valores) == max(valores) else f"{num(min(valores), d)}–{num(max(valores), d)}"


def ic(b):
    return f"{num(b['delta_f1_macro'], signo=True)} [{num(b['ic95_inf'], signo=True)}; {num(b['ic95_sup'], signo=True)}]"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor-pi", type=Path, default=Path("sensor_pi"))
    p.add_argument("--variante", default="ptq_mse_s42")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sp = args.sensor_pi

    resumen = {"variante": args.variante, "modelos": {}, "entre_modelos": None}
    datos = {}
    for clave, titulo in MODELOS:
        nombre = f"{clave}_{args.variante}"
        comp = leer(sp / "analisis" / f"{nombre}_comparacion_sensor.json")
        paquete = leer(sp / "paquetes" / nombre / "test.json")
        origen = leer(sp / "modelos" / nombre / "origen.json")
        completas = sorted(k for k, v in comp["sensor"].items() if v.get("estado") == "complete")
        if not completas:
            raise SystemExit(f"{nombre}: ninguna ejecución completa del sensor")
        s = comp["sensor"][completas[0]]
        vivo = [leer(f)["resumen"] for f in sorted((sp / "resultados" / "vivo").glob(f"{nombre}_escena_*.json"))]
        resumen["modelos"][titulo] = {
            "ejecucion_principal": completas[0], "ejecuciones_completas": completas,
            "n_subconjunto": comp["n_paquete"], "f1_pc_subconjunto": comp["pc"],
            "f1_sensor": s["f1_macro"], "exactitud_sensor": s["exactitud"],
            "delta_f1_sensor_menos_fp32": s["vs_fp32"]["bootstrap"],
            "concordancia": {r: s[f"vs_{r}"]["concordancia"] for r in ("fp32", "ptq_torch", "ptq_onnx") if f"vs_{r}" in s},
            "onnx": {k: s["vs_ptq_onnx"].get(k) for k in ("max_abs_dif_logits", "n_con_dif_logits_mayor_1e-6",
                                                         "ids_discrepantes")} if "vs_ptq_onnx" in s else None,
            "repetibilidad": comp.get("repetibilidad"),
            "dnn_ms_inyeccion": {"mediana": s.get("dnn_ms_mediana"), "p95": s.get("dnn_ms_p95")},
            "muestras_con_reinyeccion": s.get("muestras_con_reinyeccion"),
            "vivo": {"ejecuciones": len(vivo), "fps_pedido": sorted({v.get("fps_pedido") for v in vivo}),
                     "dnn_ms_mediana": [v.get("dnn_ms_mediana") for v in vivo],
                     "dnn_ms_p95": [v.get("dnn_ms_p95") for v in vivo],
                     "salidas_por_segundo": [v.get("salidas_por_segundo") for v in vivo],
                     "sha256_modelo": sorted({v.get("sha256_modelo") for v in vivo})},
            "memoria_conversor": origen["memoria"], "network_rpk_sha256": s.get("model_sha256"),
            "f1_test_completo_pc": origen.get("f1_test_completo_pc"),
        }
        muestras = paquete["samples"]
        ids = [m["image_id"] for m in muestras]
        sensor = {m["image_id"]: m for m in leer(sp / "resultados" / nombre / f"{completas[0]}.json")["samples"]}
        datos[titulo] = {
            "ids": ids, "y": np.array([m["expected_index"] for m in muestras]),
            "grupo": np.array([m["grupo"] for m in muestras]), "k": len(paquete["labels"]),
            "sensor": np.array([sensor[i]["predicted_index"] for i in ids]),
            "fp32": np.array([m["fp32"]["predicted_index"] for m in muestras]),
            "ptq_torch": np.array([m["ptq_torch"]["predicted_index"] for m in muestras]),
        }

    (_, a), (_, b) = MODELOS
    da, db = datos[a], datos[b]
    if da["ids"] != db["ids"] or not np.array_equal(da["y"], db["y"]) or not np.array_equal(da["grupo"], db["grupo"]):
        raise SystemExit("Los dos paquetes no tienen los mismos fotogramas: no se pueden comparar los modelos")
    resumen["entre_modelos"] = {
        "diferencia": f"{b} − {a}",
        **{fuente: bootstrap_delta_f1(da["y"], da[fuente], db[fuente], da["grupo"], da["k"], args.n_boot)
           for fuente in ("sensor", "fp32", "ptq_torch")},
    }

    md = [f"# {args.variante} en el IMX500: resumen", "",
          "Subconjunto fijo del test (mismos fotogramas y bytes para los dos modelos). Su F1 no es comparable con el "
          "del test completo. IC 95 % por bootstrap de vídeos de origen.", "",
          "| Medida | " + " | ".join(t for _, t in MODELOS) + " |", "|---|---|---|"]
    filas = [
        ("Fotogramas del subconjunto", lambda r: f"{r['n_subconjunto']}"),
        ("F1 macro en el sensor (ejecución principal)", lambda r: num(r["f1_sensor"])),
        ("F1 macro FP32 / ptq_torch / ptq_onnx en el PC (subconjunto)",
         lambda r: " / ".join(num(r["f1_pc_subconjunto"].get(k)) for k in ("fp32", "ptq_torch", "ptq_onnx"))),
        ("ΔF1 sensor − FP32 [IC 95 %]", lambda r: ic(r["delta_f1_sensor_menos_fp32"])),
        ("Concordancia con FP32 / ptq_torch / ptq_onnx",
         lambda r: " / ".join(num(r["concordancia"].get(k), 4) for k in ("fp32", "ptq_torch", "ptq_onnx"))),
        ("Diferencia máxima de logits frente al ONNX", lambda r: num((r["onnx"] or {}).get("max_abs_dif_logits"), 3)),
        ("Repetibilidad: fotogramas con logits distintos entre ejecuciones",
         lambda r: ", ".join(f"{v['n_logits_distintos']} de {v['n_comunes']}" for v in (r["repetibilidad"] or {}).values())
         or "—"),
        ("dnn_ms en la inyección: mediana / p95",
         lambda r: f"{num(r['dnn_ms_inyeccion']['mediana'], 2)} / {num(r['dnn_ms_inyeccion']['p95'], 2)}"),
        ("En vivo: dnn_ms mediana (rango entre ejecuciones)", lambda r: rango(r["vivo"]["dnn_ms_mediana"])),
        ("En vivo: salidas por segundo (rango)", lambda r: rango(r["vivo"]["salidas_por_segundo"])),
        ("Ejecuciones en vivo / FrameRate pedido",
         lambda r: f"{r['vivo']['ejecuciones']} / {', '.join(str(f) for f in r['vivo']['fps_pedido']) or '—'}"),
        ("Memoria según el conversor", lambda r: f"{r['memoria_conversor'].get('Memory Usage')} de "
                                                 f"{r['memoria_conversor'].get('Total Memory Available On Chip')}"),
        ("SHA-256 de network.rpk", lambda r: (r["network_rpk_sha256"] or "—")[:16] + "…"),
    ]
    for etiqueta, f in filas:
        md.append(f"| {etiqueta} | " + " | ".join(f(resumen["modelos"][t]) for _, t in MODELOS) + " |")
    e = resumen["entre_modelos"]
    md += ["", f"Diferencia entre modelos ({e['diferencia']}, una semilla de entrenamiento): sensor {ic(e['sensor'])}; "
               f"FP32 en el subconjunto {ic(e['fp32'])}; ptq_torch {ic(e['ptq_torch'])}."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
