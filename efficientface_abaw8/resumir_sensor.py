"""Resume la evaluación de la PTQ en el IMX500 de los modelos analizados (último paso de pi_sensor.sh analizar).

Lee, para cada modelo, de la carpeta sensor_pi/:
- analisis/<modelo>_comparacion_sensor.json (comparar_sensor.py): F1 del sensor en el subconjunto, concordancia y
  ΔF1 frente al FP32, a la simulación de MCT (ptq_torch) y al ONNX (ptq_onnx), repetibilidad y dnn_ms;
- resultados/vivo/<modelo>_escena_*.json (prueba_en_vivo.py): dnn_ms y salidas por segundo de cada ejecución;
- modelos/<modelo>/origen.json (pc_sensor.sh preparar): memoria según el informe del conversor.
Además compara los modelos en el sensor sobre los mismos fotogramas: ΔF1 de la primera ejecución completa de cada uno,
con IC 95 % por bootstrap de vídeos de origen (metricas_ptq.bootstrap_delta_f1), junto a la misma diferencia en FP32 y
en ptq_torch sobre el subconjunto. Solo se calculan los contrastes A, B y C del protocolo de la comparación ampliada
cuyos dos modelos estén analizados (D usa DDAMFN desde cero, que no va al sensor). Un modelo sin análisis se omite.
Con DDAMFN cambian los bytes, no los fotogramas: su entrada es de 112 × 112.
Es una sola semilla de entrenamiento por modelo: la comparación con 5 semillas es la del PC.
Si un modelo tiene más de una variante analizada (30/12/2026: DDAMFN con mp_w50_gptq_s42, además de ptq_mse_s42), cada una
ocupa una columna y se añade su diferencia con la principal en el sensor y en ptq_torch. Los contrastes A, B y C usan
siempre la principal (--variante). De las capturas en vivo se leen también dsp_ms y las hechas a otros FPS
(resultados/vivo_<N>fps).

Uso (pi_sensor.sh analizar lo lanza así desde sensor_pi/, en la Pi o en el PC; solo necesita numpy):
    PYTHONPATH=../../tfm_facial_imx500/cuantizacion python3 ../resumir_sensor.py --sensor-pi . \
        --output analisis/resumen_sensor
Genera <output>.json y <output>.md.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from metricas_ptq import bootstrap_delta_f1

MODELOS = (("efficientface", "EfficientFace"), ("mobilenetv2", "MobileNetV2"),
           ("efficientface_affectnet8", "EfficientFace (AffectNet-8)"), ("ddamfn_affectnet8", "DDAMFN (AffectNet-8)"))
# (contraste del protocolo, modelo de referencia, modelo comparado): diferencia = comparado − referencia
CONTRASTES = (("A", "efficientface", "mobilenetv2"), ("B", "efficientface_affectnet8", "ddamfn_affectnet8"),
              ("C", "efficientface", "efficientface_affectnet8"))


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


def analizadas(sp: Path, clave: str) -> list:
    """Variantes del modelo con comparacion_sensor.json."""
    otras = []
    for f in sorted((sp / "analisis").glob(f"{clave}_*_comparacion_sensor.json")):
        v = re.fullmatch(clave + r"_((?:ptq|mp|gptq)(?:_\w+)?_s\d+)_comparacion_sensor\.json", f.name)
        if v:
            otras.append(v.group(1))
    return otras


def buscar(sp: Path, clave: str, variante: str):
    """Variante principal del modelo: la pedida o, si no está, la única que haya (p. ej., DDAMFN con mp_w75_s42)."""
    otras = analizadas(sp, clave)
    if variante in otras or not otras:
        return variante if otras else None
    if len(otras) > 1:
        raise SystemExit(f"{clave}: hay varias variantes analizadas ({', '.join(otras)}) y ninguna es {variante}")
    return otras[0]


def en_vivo(sp: Path, carpeta: str, nombre: str) -> list:
    """Resumen de cada captura, con la mediana de dsp_ms (prueba_en_vivo.py la guarda solo por salida)."""
    capturas = []
    for f in sorted((sp / "resultados" / carpeta).glob(f"{nombre}_escena_*.json")):
        d = leer(f)
        dsp = [r["dsp_ms"] for r in d.get("registros", []) if r.get("dsp_ms") is not None]
        capturas.append(d["resumen"] | {"dsp_ms_mediana": float(np.median(dsp)) if dsp else None})
    return capturas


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
    datos, titulos, adicionales = {}, {}, []
    columnas = []   # (clave, título, variante, es la principal)
    for clave, titulo in MODELOS:
        principal = buscar(sp, clave, args.variante)
        if principal is None:
            continue
        for v in [principal] + [v for v in analizadas(sp, clave) if v != principal]:
            columnas.append((clave, titulo if v == args.variante else f"{titulo}, {v}", v, v == principal))
    for clave, titulo, variante, es_principal in columnas:
        if es_principal:
            titulos[clave] = titulo
        else:
            adicionales.append((titulos[clave], titulo))
        nombre = f"{clave}_{variante}"
        comp = leer(sp / "analisis" / f"{nombre}_comparacion_sensor.json")
        paquete = leer(sp / "paquetes" / nombre / "test.json")
        origen = leer(sp / "modelos" / nombre / "origen.json")
        completas = sorted(k for k, v in comp["sensor"].items() if v.get("estado") == "complete")
        if not completas:
            raise SystemExit(f"{nombre}: ninguna ejecución completa del sensor")
        s = comp["sensor"][completas[0]]
        vivo, vivo30 = en_vivo(sp, "vivo", nombre), en_vivo(sp, "vivo_30fps", nombre)
        otros = {}   # FPS pedido -> capturas, para las carpetas vivo_<N>fps distintas de 30
        for d in sorted((sp / "resultados").glob("vivo_*fps")):
            n = d.name.removeprefix("vivo_").removesuffix("fps")
            if n != "30" and (capturas := en_vivo(sp, d.name, nombre)):
                otros[n] = capturas
        resumen["modelos"][titulo] = {
            "variante": variante, "entrada_chw": paquete["input_shape_chw"],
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
                     "dsp_ms_mediana": [v.get("dsp_ms_mediana") for v in vivo],
                     "salidas_por_segundo": [v.get("salidas_por_segundo") for v in vivo],
                     "sha256_modelo": sorted({v.get("sha256_modelo") for v in vivo})},
            "vivo_30fps": {"ejecuciones": len(vivo30),
                           "salidas_por_segundo": [v.get("salidas_por_segundo") for v in vivo30]},
            "vivo_otros_fps": {n: {"ejecuciones": len(c), "salidas_por_segundo": [v.get("salidas_por_segundo") for v in c]}
                               for n, c in otros.items()},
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

    if not datos:
        raise SystemExit(f"No hay ningún modelo analizado en {sp / 'analisis'}")
    resumen["entre_modelos"] = {}
    for contraste, ref, comparado in CONTRASTES:
        if ref not in titulos or comparado not in titulos:
            continue
        a, b = titulos[ref], titulos[comparado]
        da, db = datos[a], datos[b]
        if da["ids"] != db["ids"] or not np.array_equal(da["y"], db["y"]) or not np.array_equal(da["grupo"], db["grupo"]):
            raise SystemExit(f"{a} y {b} no tienen los mismos fotogramas: no se pueden comparar")
        resumen["entre_modelos"][contraste] = {
            "diferencia": f"{b} − {a}",
            **{fuente: bootstrap_delta_f1(da["y"], da[fuente], db[fuente], da["grupo"], da["k"], args.n_boot)
               for fuente in ("sensor", "fp32", "ptq_torch")},
        }
    resumen["entre_variantes"] = {}
    for base, otra in adicionales:
        da, db = datos[base], datos[otra]
        if da["ids"] != db["ids"] or not np.array_equal(da["y"], db["y"]) or not np.array_equal(da["fp32"], db["fp32"]):
            raise SystemExit(f"{base} y {otra} no tienen los mismos fotogramas o el mismo FP32: no se pueden comparar")
        resumen["entre_variantes"][otra] = {
            "diferencia": f"{otra} − {base}",
            **{fuente: bootstrap_delta_f1(da["y"], da[fuente], db[fuente], da["grupo"], da["k"], args.n_boot)
               for fuente in ("sensor", "ptq_torch")},
        }
    titulos = [t for _, t, _, _ in columnas]

    md = [f"# {args.variante} en el IMX500: resumen", "",
          "Subconjunto fijo del test (mismos fotogramas para todos los modelos; mismos bytes para los que tienen la "
          "misma resolución de entrada). Su F1 no es comparable con el "
          "del test completo. IC 95 % por bootstrap de vídeos de origen.", "",
          "| Medida | " + " | ".join(titulos) + " |", "|---" * (len(titulos) + 1) + "|"]
    filas = [
        ("Fotogramas del subconjunto", lambda r: f"{r['n_subconjunto']}"),
        ("Entrada", lambda r: f"{r['entrada_chw'][1]} × {r['entrada_chw'][2]}"),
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
        ("En vivo: dsp_ms mediana (rango entre ejecuciones)", lambda r: rango(r["vivo"]["dsp_ms_mediana"])),
        ("En vivo: salidas por segundo (rango)", lambda r: rango(r["vivo"]["salidas_por_segundo"])),
        ("En vivo a 30 fps: salidas por segundo (rango)", lambda r: rango(r["vivo_30fps"]["salidas_por_segundo"])),
        ("En vivo a otros fps pedidos: salidas por segundo (rango)",
         lambda r: "; ".join(f"{n}: {rango(v['salidas_por_segundo'])}" for n, v in r["vivo_otros_fps"].items()) or "—"),
        ("Ejecuciones en vivo / FrameRate pedido",
         lambda r: f"{r['vivo']['ejecuciones']} / {', '.join(str(f) for f in r['vivo']['fps_pedido']) or '—'}"),
        ("Memoria según el conversor", lambda r: f"{r['memoria_conversor'].get('Memory Usage')} de "
                                                 f"{r['memoria_conversor'].get('Total Memory Available On Chip')}"),
        ("SHA-256 de network.rpk", lambda r: (r["network_rpk_sha256"] or "—")[:16] + "…"),
    ]
    for etiqueta, f in filas:
        md.append(f"| {etiqueta} | " + " | ".join(f(resumen["modelos"][t]) for t in titulos) + " |")
    for contraste, e in resumen["entre_modelos"].items():
        md += ["", f"Contraste {contraste}, diferencia entre modelos ({e['diferencia']}, una semilla de entrenamiento): "
                   f"sensor {ic(e['sensor'])}; FP32 en el subconjunto {ic(e['fp32'])}; ptq_torch {ic(e['ptq_torch'])}."]
    for e in resumen["entre_variantes"].values():
        md += ["", f"Diferencia entre variantes del mismo modelo ({e['diferencia']}): sensor {ic(e['sensor'])}; "
                   f"ptq_torch {ic(e['ptq_torch'])}."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    args.output.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
