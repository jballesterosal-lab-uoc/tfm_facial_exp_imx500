#!/usr/bin/env python3
"""Paquete de inyección para evaluar_test_sensor.py con un subconjunto fijo del test facial.

Inyectar los 279.749 fotogramas del test no es viable (≈ 1 s por imagen en el
piloto). Se elige un subconjunto estratificado y reproducible y se escribe en el
formato que lee evaluar_test_sensor.py:

  <salida>/test.json            clases, formato de entrada, muestras y referencias del PC
  <salida>/tensores/<id>.bin    bytes uint8 de cada entrada (3 × 160 × 160, o 3 × 112 × 112 en DDAMFN), con la
                                disposición del piloto (--disposicion)
  <salida>/resumen.json         parámetros, soporte por clase y F1 del PC en el subconjunto

Referencias por muestra (logits y clase predicha): `fp32`, `ptq_torch` (simulación de
MCT en PyTorch) y, con --onnx, `ptq_onnx` (el ONNX exportado, sobre los mismos bytes).

Muestreo: por clase, max(--min-por-clase, proporción × --n) fotogramas, repartidos por
igual entre vídeos y al azar dentro de cada vídeo, con semilla fija. Con el mínimo por
clase, el F1 del subconjunto NO es comparable con el del test completo: sirve para
comparar sensor, FP32 y PTQ sobre los mismos bytes.

Tamaño de entrada (26/12/2026): es el que cuantizar_modelo.py registró en <run>/origen_ptq.json ("tam_entrada",
112 en DDAMFN) o, si el registro es anterior y no lo tiene, 160. La elección de fotogramas no depende del tamaño:
todos los modelos usan los mismos.

--lote-onnx N evalúa el ONNX en lotes de N. En DDAMFN, de uno en uno tarda unos 3,3 s por fotograma (medido en la PTQ:
850 s para 256). Los lotes solo se usan si en el primero dan exactamente los mismos logits que de uno en uno; si no,
se avisa y se sigue de uno en uno. test.json registra el lote usado.

Disposición de los bytes: debe ser la del paquete del piloto, que dio un 100 % de
concordancia con FP32. Si no la recuerdas:
  python preparar_subconjunto_sensor.py --inspeccionar-piloto <carpeta test del piloto>
escribe la primera muestra decodificada como CHW y como HWC; la buena es la que se ve
como una foto normal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import adaptador_datos as ad
from metricas_ptq import metricas


def elegir(etiquetas: np.ndarray, videos: np.ndarray, n: int, minimo: int, semilla: int) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    total = len(etiquetas)
    elegidos = []
    for c in range(ad.NUM_CLASES):
        idx_c = np.flatnonzero(etiquetas == c)
        if len(idx_c) == 0:
            continue
        objetivo = min(len(idx_c), max(minimo, round(n * len(idx_c) / total)))
        por_video = defaultdict(list)
        for i in idx_c:
            por_video[videos[i]].append(i)
        nombres = sorted(por_video)
        colas = {v: list(rng.permutation(por_video[v])) for v in nombres}
        orden = [nombres[j] for j in rng.permutation(len(nombres))]
        tomados = []
        while len(tomados) < objetivo:
            for v in orden:
                if colas[v] and len(tomados) < objetivo:
                    tomados.append(int(colas[v].pop()))
        elegidos.extend(tomados)
    return np.array(sorted(elegidos))


def a_bytes(u8_hwc: np.ndarray, disposicion: str) -> bytes:
    return (u8_hwc.transpose(2, 0, 1) if disposicion == "chw" else u8_hwc).tobytes()


def fijar_tam_entrada(run: Path) -> int:
    """Pone adaptador_datos.TAM_ENTRADA al tamaño de entrada del modelo cuantizado (como cuantizar_modelo.py)."""
    origen = run / "origen_ptq.json"
    tam = int(json.loads(origen.read_text(encoding="utf-8")).get("tam_entrada", 160)) if origen.exists() else 160
    if tam != ad.TAM_ENTRADA:
        ad.TAM_ENTRADA = tam
        ad._transformacion.cache_clear()
    return tam


def desde_bytes(datos: bytes, disposicion: str, alto: int | None = None, ancho: int | None = None) -> np.ndarray:
    alto, ancho = alto or ad.TAM_ENTRADA, ancho or ad.TAM_ENTRADA
    a = np.frombuffer(datos, dtype=np.uint8)
    return a.reshape(3, alto, ancho).transpose(1, 2, 0) if disposicion == "chw" else a.reshape(alto, ancho, 3)


def inspeccionar_piloto(carpeta: Path) -> None:
    from PIL import Image
    paquete = json.loads((carpeta / "test.json").read_text(encoding="utf-8"))
    _, alto, ancho = paquete["input_shape_chw"]
    rugosidad = {"chw": [], "hwc": []}
    for i, muestra in enumerate(paquete["samples"][:20]):
        datos = (carpeta / muestra["tensor_file"]).read_bytes()
        for d in rugosidad:
            img = desde_bytes(datos, d, alto, ancho).astype(np.int16)
            rugosidad[d].append(np.abs(np.diff(img, axis=0)).mean() + np.abs(np.diff(img, axis=1)).mean())
            if i == 0:
                Image.fromarray(desde_bytes(datos, d, alto, ancho)).resize((4 * ancho, 4 * alto), Image.NEAREST) \
                    .save(f"disposicion_{d}.png")
    medias = {d: float(np.median(v)) for d, v in rugosidad.items()}
    sugerida = min(medias, key=medias.get)
    print(json.dumps({"rugosidad_mediana": medias, "sugerida": sugerida,
                      "imagenes": ["disposicion_chw.png", "disposicion_hwc.png"]}, indent=2))
    print("Comprueba a ojo cuál de las dos imágenes es una foto normal y pásala con --disposicion.")


def logits_onnx(ruta_onnx: Path, entradas_u8: np.ndarray, lote: int = 1) -> tuple[np.ndarray, int]:
    """Logits del ONNX y tamaño de lote usado (1 si los lotes no reproducen exactamente la evaluación de uno en uno)."""
    import mct_quantizers as mctq
    import onnxruntime as ort
    sesion = ort.InferenceSession(str(ruta_onnx), mctq.get_ort_session_options(), providers=["CPUExecutionProvider"])
    nombre = sesion.get_inputs()[0].name

    def ejecutar(bloque: np.ndarray) -> np.ndarray:
        return sesion.run(None, {nombre: np.stack([ad.uint8_a_entrada(u8) for u8 in bloque])})[0]

    if lote > 1:
        primero = entradas_u8[:lote]
        sueltos = np.concatenate([ejecutar(primero[i:i + 1]) for i in range(len(primero))])
        try:
            juntos = ejecutar(primero)
            iguales = juntos.shape == sueltos.shape and np.array_equal(juntos, sueltos)
            motivo = "" if iguales else "los logits no son idénticos"
        except Exception as e:  # p. ej., un ONNX con el tamaño de lote fijo
            iguales, motivo = False, f"{type(e).__name__}: {str(e)[:200]}"
        if not iguales:
            print(f"AVISO: el ONNX se evalúa de uno en uno ({motivo} con lotes de {lote})", flush=True)
            lote = 1
    salidas = []
    for i in range(0, len(entradas_u8), lote):
        salidas.append(ejecutar(entradas_u8[i:i + lote]))
        hechos = min(i + lote, len(entradas_u8))
        if hechos % 256 < lote or hechos == len(entradas_u8):
            print(f"ONNX: {hechos}/{len(entradas_u8)} fotogramas", flush=True)
    return np.concatenate(salidas), lote


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inspeccionar-piloto", type=Path, help="carpeta del paquete del piloto (con test.json)")
    p.add_argument("--run", type=Path, help="carpeta de cuantizar_variantes.py")
    p.add_argument("--variante", help="ejecución que se cargará en el sensor, p. ej. ptq_mse_s42")
    p.add_argument("--partitions", type=Path)
    p.add_argument("--expr-root", type=Path)
    p.add_argument("--images", nargs="+", type=Path)
    p.add_argument("--salida", type=Path)
    p.add_argument("--disposicion", choices=("chw", "hwc"), help="orden de los bytes, el mismo que en el piloto")
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--min-por-clase", type=int, default=150)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--onnx", action="store_true", help="añadir la referencia del ONNX exportado (ptq_onnx)")
    p.add_argument("--lote-onnx", type=int, default=1, help="lote para evaluar el ONNX (ver arriba)")
    args = p.parse_args()
    if args.inspeccionar_piloto:
        inspeccionar_piloto(args.inspeccionar_piloto)
        return
    faltan = [a for a in ("run", "variante", "partitions", "expr_root", "images", "salida", "disposicion")
              if getattr(args, a) is None]
    if faltan:
        p.error("faltan argumentos: " + ", ".join("--" + a.replace("_", "-") for a in faltan))
    if (args.salida / "test.json").exists():
        p.error(f"{args.salida} ya contiene un paquete: usa otra carpeta")
    if args.lote_onnx < 1:
        p.error("--lote-onnx debe ser 1 o más")
    print(f"Tamaño de entrada: {fijar_tam_entrada(args.run)} × {ad.TAM_ENTRADA}", flush=True)

    ref = np.load(args.run / "fp32" / "pred_test.npz", allow_pickle=False)
    var = np.load(args.run / args.variante / "pred_test.npz", allow_pickle=False)
    fot = ad.listar_fotogramas(args.partitions, args.expr_root, args.images, "test", 1)
    for nombre, d in (("fp32", ref), (args.variante, var)):
        if len(fot) != len(d["etiqueta"]) or not all(
                f.video == str(v) and f.frame == int(fr) for f, v, fr in zip(fot, d["video"], d["frame"])):
            raise SystemExit(f"El test listado no coincide con las predicciones de {nombre}: "
                             "usa los mismos argumentos que en la cuantización.")

    etiquetas = ref["etiqueta"].astype(np.int64)
    videos = ref["video"].astype(str)
    idx = elegir(etiquetas, videos, args.n, args.min_por_clase, args.semilla)

    (args.salida / "tensores").mkdir(parents=True, exist_ok=True)  # existe si una preparación anterior se cortó
    entradas = np.empty((len(idx), ad.TAM_ENTRADA, ad.TAM_ENTRADA, 3), dtype=np.uint8)
    for k, i in enumerate(idx):
        entradas[k] = ad.cargar_imagen_uint8(fot[i].ruta)
        if not np.array_equal(desde_bytes(a_bytes(entradas[k], args.disposicion), args.disposicion), entradas[k]):
            raise AssertionError("La serialización de los bytes no es reversible")

    referencias = {"fp32": ref["logits"][idx], "ptq_torch": var["logits"][idx]}
    lote_onnx = None
    if args.onnx:
        referencias["ptq_onnx"], lote_onnx = logits_onnx(args.run / args.variante / "modelo.onnx", entradas, args.lote_onnx)

    muestras = []
    for k, i in enumerate(idx):
        ident = f"{k:05d}"
        archivo = f"tensores/{ident}.bin"
        datos = a_bytes(entradas[k], args.disposicion)
        (args.salida / archivo).write_bytes(datos)
        muestra = {"image_id": ident, "expected_index": int(etiquetas[i]), "tensor_file": archivo,
                   "tensor_sha256": hashlib.sha256(datos).hexdigest(), "video": fot[i].video,
                   "frame": fot[i].frame, "grupo": ad.video_origen(fot[i].video)}
        for nombre, logits in referencias.items():
            muestra[nombre] = {"predicted_index": int(logits[k].argmax()), "logits": [float(v) for v in logits[k]]}
        muestras.append(muestra)

    y = etiquetas[idx]
    metricas_ref = {nombre: metricas(y, logits.argmax(1), ad.NUM_CLASES) for nombre, logits in referencias.items()}
    paquete = {
        "labels": ad.NOMBRES_CLASES,
        "input_shape_chw": [3, ad.TAM_ENTRADA, ad.TAM_ENTRADA], "input_format": "RGB", "input_dtype": "uint8",
        "input_scale": ad.escala_entrada(), "input_shift": 0, "tensor_layout": args.disposicion,
        "samples": muestras,
        "reference_metrics": {n: {"accuracy": m["exactitud"], "f1_macro": m["f1_macro"]} for n, m in metricas_ref.items()},
        "origen": {"run": str(args.run), "variante": args.variante, "semilla": args.semilla, "n": args.n,
                   "min_por_clase": args.min_por_clase, "lote_onnx": lote_onnx, "comando": " ".join(sys.argv)},
    }
    (args.salida / "test.json").write_text(json.dumps(paquete, ensure_ascii=False) + "\n", encoding="utf-8")
    resumen = {
        "n": int(len(idx)), "videos": int(len(set(videos[idx]))),
        "por_clase": {ad.NOMBRES_CLASES[c]: int(n) for c, n in sorted(Counter(y.tolist()).items())},
        "f1_macro_pc_subconjunto": {n: m["f1_macro"] for n, m in metricas_ref.items()},
        "sha256_entradas": hashlib.sha256(entradas.tobytes()).hexdigest(),
        "nota": "Con mínimo por clase, el F1 del subconjunto no es comparable con el del test completo.",
    }
    (args.salida / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
