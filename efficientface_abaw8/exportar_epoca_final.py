"""Exporta la última época (ultimo.pt) de ejecuciones FP32 al formato de fp32.pt, para cuantizarla.

Regla de selección decidida el 08/12/2026: época fija (la última, 10). ultimo.pt guarda el estado completo
del entrenamiento (pesos, optimizador, historial…); la cadena de PTQ espera el formato de fp32.pt
(pesos con la normalización plegada y metadatos). Este script escribe ese archivo junto a las predicciones
de la misma época que ya generó evaluar_epoca_final.py, de modo que la PTQ pueda comprobar que el modelo
reproduce esas predicciones antes de cuantizar.

Sirve para EfficientFace (entrenar_fp32_efficientface.py), MobileNetV2 (entrenar_fp32.py) y DDAMFN
(../ddamfn_abaw8/entrenar_fp32_ddamfn.py).
Control: si la mejor época de validación de la ejecución fue la última, los pesos exportados deben ser
idénticos a los de su fp32.pt.

Uso (desde efficientface_abaw8):
    python exportar_epoca_final.py resultados/fp32_efficientface_s42_20261207_173155 resultados/fp32_efficientface_s4[3-6] \
        ../tfm_facial_imx500/resultados/fp32_propio_s42_20261126_002117 ../tfm_facial_imx500/resultados/fp32_abaw8_s4[3-6] \
        --destino resultados/evaluacion_epoca_final
Escribe <destino>/<carpeta de la ejecución>/fp32_epoca<N>.pt y exportacion.json. Si el archivo ya existe y
coincide, no lo reescribe.
"""

import argparse
import json
from pathlib import Path

import torch

from metricas import file_sha256, utf8_console


def exportar(run, destino):
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    test = json.loads((run / "fp32_test.json").read_text(encoding="utf-8"))
    # ultimo.pt lo genera el propio entrenar_fp32*.py (incluye historial y configuración, no solo tensores).
    state = torch.load(run / "ultimo.pt", map_location="cpu", weights_only=False)
    epoch = state["epoch"]
    if epoch != config["epochs"]:
        raise ValueError(f"{run}: ultimo.pt es de la época {epoch}, no de la última ({config['epochs']})")
    folder = destino / run.name
    if not (folder / "predicciones_test_epoca_final.npz").exists():
        raise FileNotFoundError(f"Falta {folder / 'predicciones_test_epoca_final.npz'}: ejecuta antes evaluar_epoca_final.py")

    weights = {key: value.detach().cpu().contiguous().clone() for key, value in state["model"].items()}
    checkpoint = {"weights": weights, "labels": config["labels"], "input_size": config["input_size"],
                  "input_scale": config["input_scale"], "normalization_folded": bool(config["fold_normalization"]),
                  "epoch": epoch, "partitions_sha256": config["partitions_sha256"], "seed": config["seed"],
                  "origen": "ultimo.pt", "regla": "época fija (última)"}
    if config.get("architecture") == "EfficientFace":
        checkpoint.update({"architecture": "efficientface", "init": config["init"],
                           "normalization": config["normalization"]})
    elif config.get("architecture") == "DDAMFN":
        checkpoint.update({"architecture": "ddamfn", "init": config["init"], "normalization": config["normalization"],
                           "ddamfn_repo": config["ddamfn_repo"], "ddamfn_commit": config["ddamfn_upstream"]["commit"]})

    out = folder / f"fp32_epoca{epoch}.pt"
    if out.exists():
        previous = torch.load(out, map_location="cpu", weights_only=True)["weights"]
        if set(previous) != set(weights) or not all(torch.equal(previous[k], weights[k]) for k in weights):
            raise ValueError(f"{out} ya existe con otros pesos: no se sobrescribe")
        print(f"{run.name}: {out.name} ya existe y coincide", flush=True)
    else:
        torch.save(checkpoint, out)

    control = None
    if test["best_epoch"] == epoch:
        best = torch.load(run / "fp32.pt", map_location="cpu", weights_only=True)["weights"]
        control = set(best) == set(weights) and all(torch.equal(best[k].cpu(), weights[k]) for k in weights)
    report = {"ejecucion": str(run), "epoca": epoch, "ultimo_sha256": file_sha256(run / "ultimo.pt"),
              "checkpoint": str(out), "checkpoint_sha256": file_sha256(out),
              "arquitectura": config.get("architecture", "MobileNetV2"), "semilla": config["seed"],
              "mejor_epoca_validacion": test["best_epoch"], "control_igual_a_fp32_pt": control}
    (folder / "exportacion.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    flag = "" if control is None else (" | control OK" if control else " | CONTROL FALLIDO")
    print(f"{run.name}: época {epoch} -> {out} (SHA-256 {report['checkpoint_sha256'][:12]}…){flag}", flush=True)
    return control is not False


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="Carpetas de las ejecuciones FP32")
    parser.add_argument("--destino", type=Path, default=Path("resultados/evaluacion_epoca_final"))
    args = parser.parse_args()
    if not all([exportar(run, args.destino) for run in args.runs]):
        raise SystemExit("Algún control ha fallado: los pesos de la última época no coinciden con fp32.pt")


if __name__ == "__main__":
    main()
