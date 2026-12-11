"""PTQ de una ejecución FP32 (MobileNetV2 o EfficientFace) con la cadena del 28/11 de tfm_facial_imx500/cuantizacion.

No modifica los scripts originales: los importa tal cual y solo sustituye adaptador_datos.construir_modelo por
una versión que elige la arquitectura según el checkpoint (clave "architecture"; sin ella, MobileNetV2, como
en la línea base). Todo lo demás (datos, calibración, variantes, MCT, exportación a ONNX, conversor,
comprobación previa del FP32) es lo de cuantizar_variantes.py.

Con --ejecucion y --regla rellena los argumentos que dependen del checkpoint:
  --regla final  checkpoint <epoca_final>/<ejecución>/fp32_epoca10.pt (exportar_epoca_final.py), predicciones
                 y F1 esperado de evaluar_epoca_final.py
  --regla mejor  fp32.pt, predicciones_test.npz y fp32_test.json de la propia ejecución
El resto de argumentos pasa tal cual a cuantizar_variantes.py (--partitions, --expr-root, --images, --run,
--variantes, --semillas-calib, --convertir-cmd, --limite-fotogramas…).

--gptq-sin-sla (opcional, 09/12/2026): las variantes GPTQ (gptq, mp_*_gptq) usan
get_pytorch_gptq_config(..., use_hessian_sample_attention=False), es decir, GPTQ ponderado por el hessiano
pero sin Sample-Layer Attention. Se añadió porque, con la configuración por defecto de MCT 2.5.1, el
sistema mató el proceso (memoria) durante el cálculo del hessiano de gptq en EfficientFace. Sin la opción,
todo funciona exactamente como antes. origen_ptq.json guarda la configuración del hessiano que se usó.

Uso (WSL, desde efficientface_abaw8; lanzar_ptq.sh lo llama con los argumentos de cada fase):
    python cuantizar_modelo.py --ejecucion resultados/fp32_efficientface_s43 --regla final \
        --partitions "$particiones" --expr-root "$expr" \
        --images "$recortes/cropped_aligned" "$recortes/cropped_aligned_new_50_vids" \
        --variantes ptq_mse --semillas-calib 42 43 44 --run resultados/ptq/efficientface_s43_e10 \
        --convertir-cmd "imxconv-pt -i {onnx} -o {salida}"
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "tfm_facial_imx500"
CUANTIZACION = BASE / "cuantizacion"
SHARED = ("abaw.py", "metricas.py", "modelo_facial.py")
PTQ_FILES = ("adaptador_datos.py", "cuantizar_variantes.py", "metricas_ptq.py")
FILLED = ("--checkpoint", "--pred-fp32", "--f1-test-esperado", "--sha256-checkpoint")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_args(run, rule, final_dir):
    if rule == "final":
        folder = final_dir / run.name
        checkpoints = sorted(folder.glob("fp32_epoca*.pt"))
        if len(checkpoints) != 1:
            raise SystemExit(f"Se esperaba un fp32_epoca*.pt en {folder}: ejecuta antes exportar_epoca_final.py")
        report = json.loads((folder / "fp32_test_epoca_final.json").read_text(encoding="utf-8"))
        return checkpoints[0], folder / "predicciones_test_epoca_final.npz", report["f1_macro"]
    report = json.loads((run / "fp32_test.json").read_text(encoding="utf-8"))
    return run / "fp32.pt", run / "predicciones_test.npz", report["f1_macro"]


def construir_modelo(ruta_checkpoint):
    """Igual que adaptador_datos.construir_modelo (mismas comprobaciones) con la arquitectura del checkpoint."""
    import torch
    import adaptador_datos as ad
    from modelo_facial import INPUT_SCALE

    ck = torch.load(ruta_checkpoint, map_location="cpu", weights_only=True)
    if list(ck["labels"]) != ad.NOMBRES_CLASES:
        raise ValueError(f"Etiquetas del checkpoint {ck['labels']} distintas de NOMBRES_CLASES.")
    if ck["input_size"] != ad.TAM_ENTRADA or ck["input_scale"] != INPUT_SCALE:
        raise ValueError(f"El checkpoint espera {ck['input_size']} px y escala {ck['input_scale']}.")
    if not ck.get("normalization_folded", False):
        raise ValueError("El checkpoint no tiene la normalización plegada: la entrada del IMX500 sería distinta.")
    architecture = str(ck.get("architecture", "mobilenetv2")).lower()
    if architecture == "efficientface":
        from modelo_efficientface import build_efficientface
        modelo = build_efficientface(len(ck["labels"]), ck["input_size"])
    elif architecture == "mobilenetv2":
        from modelo_facial import build_model
        modelo = build_model(len(ck["labels"]), pretrained=False)
    else:
        raise ValueError(f"Arquitectura desconocida en el checkpoint: {architecture}")
    modelo.load_state_dict(ck["weights"], strict=True)  # ya incluye la normalización plegada
    print(f"Modelo: {architecture} ({sum(p.numel() for p in modelo.parameters()):,} parámetros), "
          f"época {ck.get('epoch')}, semilla {ck.get('seed')}", flush=True)
    return modelo.float().eval()


def configurar_gptq(sin_sla):
    """Devuelve la configuración del hessiano de GPTQ que usará cuantizar_variantes.py (para origen_ptq.json).

    Con sin_sla, sustituye mct.gptq.get_pytorch_gptq_config por la misma función con
    use_hessian_sample_attention=False. cuantizar_variantes.py la llama como
    mct.gptq.get_pytorch_gptq_config(n_epochs=...), así que solo cambian las variantes GPTQ."""
    import functools
    import inspect
    import model_compression_toolkit as mct

    original = mct.gptq.get_pytorch_gptq_config
    parametro = inspect.signature(original).parameters.get("use_hessian_sample_attention")
    if sin_sla:
        if parametro is None:
            raise SystemExit("Esta versión de MCT no admite use_hessian_sample_attention en get_pytorch_gptq_config")
        mct.gptq.get_pytorch_gptq_config = functools.partial(original, use_hessian_sample_attention=False)
    config = mct.gptq.get_pytorch_gptq_config(n_epochs=1)  # el hessiano no depende de n_epochs
    return {"use_hessian_sample_attention": False if sin_sla else (None if parametro is None else parametro.default),
            "hessian_weights_config": repr(getattr(config, "hessian_weights_config", None))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ejecucion", type=Path, required=True, help="Carpeta de la ejecución FP32")
    parser.add_argument("--regla", choices=("final", "mejor"), required=True, help="Checkpoint: época final o mejor época")
    parser.add_argument("--epoca-final", type=Path, default=HERE / "resultados" / "evaluacion_epoca_final",
                        help="Carpeta de evaluar_epoca_final.py y exportar_epoca_final.py")
    parser.add_argument("--gptq-sin-sla", action="store_true",
                        help="GPTQ sin Sample-Layer Attention (use_hessian_sample_attention=False)")
    args, rest = parser.parse_known_args()
    if any(arg.split("=")[0] in FILLED for arg in rest):
        raise SystemExit(f"{', '.join(FILLED)} los rellena este script a partir de --ejecucion y --regla")
    run_out = argparse.ArgumentParser(add_help=False)
    run_out.add_argument("--run", type=Path, required=True)
    output = run_out.parse_known_args(rest)[0].run

    for name in SHARED:  # los módulos comunes deben ser los mismos en las dos carpetas
        if sha256(HERE / name) != sha256(BASE / name):
            raise SystemExit(f"{name} difiere entre {HERE} y {BASE}")
    sys.path[:0] = [str(CUANTIZACION), str(BASE), str(HERE)]

    checkpoint, predictions, f1 = checkpoint_args(args.ejecucion, args.regla, args.epoca_final)
    output.mkdir(parents=True, exist_ok=True)
    gptq = configurar_gptq(args.gptq_sin_sla)
    print(f"GPTQ: use_hessian_sample_attention={gptq['use_hessian_sample_attention']} · "
          f"{gptq['hessian_weights_config']}", flush=True)
    origin = {"fecha": datetime.now().isoformat(timespec="seconds"), "ejecucion_fp32": str(args.ejecucion),
              "regla": args.regla, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "pred_fp32": str(predictions), "f1_test_esperado": f1, "gptq": gptq,
              "codigo_sha256": {name: sha256(CUANTIZACION / name) for name in PTQ_FILES}
              | {"cuantizar_modelo.py": sha256(__file__),
                 "modelo_efficientface.py": sha256(HERE / "modelo_efficientface.py")}}
    stamp = f"_{datetime.now():%Y%m%d_%H%M%S}" if (output / "origen_ptq.json").exists() else ""
    (output / f"origen_ptq{stamp}.json").write_text(json.dumps(origin, indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")

    import adaptador_datos
    adaptador_datos.construir_modelo = construir_modelo
    import cuantizar_variantes  # importa el mismo módulo adaptador_datos, ya con la función sustituida

    sys.argv = [str(CUANTIZACION / "cuantizar_variantes.py"), *rest, "--checkpoint", str(checkpoint),
                "--pred-fp32", str(predictions), "--f1-test-esperado", repr(f1),
                "--sha256-checkpoint", origin["checkpoint_sha256"]]
    cuantizar_variantes.main()


if __name__ == "__main__":
    main()
