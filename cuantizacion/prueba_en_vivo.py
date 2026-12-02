#!/usr/bin/env python3
"""Prueba en vivo en la Raspberry Pi AI Camera: dnn_ms (KPI del sensor) y salidas por segundo.

No guarda imágenes: solo, por cada salida de la red, la marca de tiempo, la clase
predicha, los logits y el KPI del sensor. Sirve para las medidas operativas y para
una demostración cualitativa. No es una métrica predictiva: el modelo espera una
cara recortada y alineada, y aquí recibe un recorte fijo de la escena.

  python3 prueba_en_vivo.py --model ~/tfm/modelos/ptq_mse_s42/network.rpk \
      --etiquetas ~/tfm/modelos/ptq_mse_s42/etiquetas.txt --segundos 60 \
      --salida ~/tfm/vivo/ptq_mse_s42_escena1.json

API usada (la misma que evaluar_test_sensor.py): IMX500(ruta), show_network_fw_progress_bar(),
get_outputs(metadata), get_kpi_info(metadata) -> (dnn_ms, dsp_ms), set_inference_roi_abs(),
set_auto_aspect_ratio(). Comprobado contra la documentación, no en tu Pi: si algo
falla con python3-picamera2 0.3.39, compáralo con el script de la prueba óptica del piloto.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from picamera2 import Picamera2
from picamera2.devices import IMX500


def percentil(valores, q):
    return float(np.percentile(valores, q)) if valores else None


def version_python(nombre: str):
    try:
        from importlib.metadata import version
        return version(nombre)
    except Exception:
        return None


def version_paquete(nombre: str):
    try:
        return subprocess.run(["dpkg-query", "-W", "-f=${Version}", nombre],
                              capture_output=True, text=True, check=True).stdout
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, type=Path, help="network.rpk")
    p.add_argument("--etiquetas", type=Path, default=None)
    p.add_argument("--segundos", type=float, default=60)
    p.add_argument("--fps", type=float, default=12, help="FrameRate pedido a la cámara (declararlo en la memoria)")
    p.add_argument("--roi", nargs=4, type=int, default=None, metavar=("X", "Y", "ANCHO", "ALTO"),
                   help="recorte en píxeles a resolución completa del sensor")
    p.add_argument("--roi-centro", type=float, default=None,
                   help="recorte cuadrado centrado, como fracción del lado corto (p. ej. 0.4)")
    p.add_argument("--preview", action="store_true", help="mostrar la vista previa (no se guarda nada)")
    p.add_argument("--salida", required=True, type=Path, help="JSON con el registro y el resumen")
    args = p.parse_args()

    etiquetas = args.etiquetas.read_text(encoding="utf-8").split() if args.etiquetas else None
    huella = hashlib.sha256(args.model.read_bytes()).hexdigest()

    imx500 = IMX500(str(args.model))
    picam2 = Picamera2(imx500.camera_num)
    # Misma configuración de flujo que evaluar_test_sensor.py (640 × 480), sin inyección.
    config = picam2.create_preview_configuration(main={"size": (640, 480)}, controls={"FrameRate": args.fps},
                                                 buffer_count=12)
    imx500.show_network_fw_progress_bar()
    t_arranque = time.perf_counter()
    picam2.start(config, show_preview=args.preview)

    if args.roi:
        roi = tuple(args.roi)
        imx500.set_inference_roi_abs(roi)
    elif args.roi_centro:
        ancho, alto = picam2.camera_properties["PixelArraySize"]
        lado = int(min(ancho, alto) * args.roi_centro)
        roi = ((ancho - lado) // 2, (alto - lado) // 2, lado, lado)
        imx500.set_inference_roi_abs(roi)
    else:
        roi = "auto (relación de aspecto de la entrada)"
        imx500.set_auto_aspect_ratio()

    registros = []
    t_primera = None
    fin = None
    try:
        while True:
            metadata = picam2.capture_metadata()
            salidas = imx500.get_outputs(metadata)
            ahora = time.perf_counter()
            if salidas is None:
                if fin is None and ahora - t_arranque > 900:
                    raise SystemExit("Sin salidas de la red tras 15 min: revisa la carga del firmware.")
                continue
            if t_primera is None:
                t_primera = ahora
                fin = ahora + args.segundos  # la medida empieza con la primera salida
            if ahora >= fin:
                break
            logits = np.asarray(salidas[0], dtype=np.float64).reshape(-1)
            kpi = imx500.get_kpi_info(metadata)
            registros.append({"t": round(ahora - t_primera, 4), "pred": int(logits.argmax()),
                              "dnn_ms": float(kpi[0]) if kpi else None, "dsp_ms": float(kpi[1]) if kpi else None,
                              "logits": [round(float(v), 4) for v in logits]})
    finally:
        picam2.stop()

    dnn = [r["dnn_ms"] for r in registros if r["dnn_ms"] is not None]
    duracion = registros[-1]["t"] - registros[0]["t"] if len(registros) > 1 else 0.0
    cuenta = Counter(r["pred"] for r in registros)
    resumen = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": str(args.model), "sha256_modelo": huella,
        "fps_pedido": args.fps, "roi": roi, "segundos_pedidos": args.segundos,
        "segundos_hasta_primera_salida": round(t_primera - t_arranque, 2) if t_primera else None,
        "n_salidas": len(registros),
        "salidas_por_segundo": round((len(registros) - 1) / duracion, 2) if duracion > 0 else None,
        "dnn_ms_mediana": percentil(dnn, 50), "dnn_ms_p95": percentil(dnn, 95),
        "dnn_ms_min": min(dnn) if dnn else None, "dnn_ms_max": max(dnn) if dnn else None,
        "predicciones": {(etiquetas[c] if etiquetas and c < len(etiquetas) else str(c)): n for c, n in cuenta.most_common()},
        "entorno": {"kernel": platform.release(), "picamera2": version_python("picamera2"),
                    "python3-picamera2": version_paquete("python3-picamera2"),
                    "python3-libcamera": version_paquete("python3-libcamera"), "imx500-firmware": version_paquete("imx500-firmware")},
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps({"resumen": resumen, "registros": registros}, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
