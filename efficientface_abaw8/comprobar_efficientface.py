"""Comprobaciones de EfficientFace adaptado. CPU, sin datos de ABAW, unos segundos.

1. Equivalencia con el original (referencia_original/, commit 8d19537) a 224 x 224 con los mismos
   pesos, en modo evaluación y en modo entrenamiento.
2. Tamaños a la resolución del TFM: las ramas local y global de stage2 deben coincidir.
3. Trazado con torch.fx (el que usa MCT) y misma salida que el modelo.
4. Paso hacia delante y atrás con channels_last y precisión mixta en CPU (como en el entrenamiento).
5. Plegado de la normalización: misma salida de conv1 + BN en los píxeles no afectados por el relleno.
6. Exportación a ONNX (opset 17), operadores del grafo y comparación con ONNX Runtime si está instalado.
7. Opcional (--imagenet): carga parcial de ShuffleNetV2 IMAGENET1K_V1 (descarga de unos 9 MB).
Además informa del número de parámetros de EfficientFace y de MobileNetV2 con la misma cabeza.

Uso (en el entorno de la línea base):
    python comprobar_efficientface.py [--input-size 160] [--imagenet]
Termina con código 1 si falla alguna comprobación.
"""

import argparse
import copy
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch
import torch.fx
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modelo_efficientface import (NORMALIZATIONS, build_efficientface, copy_weights, count_parameters,  # noqa: E402
                                  fold_input_normalization, load_initial_weights)
from modelo_facial import INPUT_SCALE, build_model  # noqa: E402

NUM_CLASSES = 8
failures = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FALLO'}] {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        failures.append(name)


def randomize_batch_norm(model, generator):
    """Estadísticas y afinidad aleatorias para que la comparación en modo evaluación no sea trivial."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                n = module.num_features
                module.running_mean.copy_(torch.randn(n, generator=generator) * 0.1)
                module.running_var.copy_(torch.rand(n, generator=generator) + 0.5)
                module.weight.copy_(torch.rand(n, generator=generator) + 0.5)
                module.bias.copy_(torch.randn(n, generator=generator) * 0.1)


def max_diff(a, b):
    """Diferencia máxima relativa al mayor valor absoluto de la referencia `a`."""
    return float((a - b).abs().max()) / max(float(a.abs().max()), 1e-12)


def check_equivalence(generator):
    sys.path.insert(0, str(HERE / "referencia_original"))
    from models.EfficientFace import efficient_face  # original sin cambios

    torch.manual_seed(0)
    original = efficient_face()
    original.fc = nn.Linear(1024, NUM_CLASSES)
    randomize_batch_norm(original, generator)
    adapted = build_efficientface(NUM_CLASSES, 224)
    report = copy_weights(adapted, original.state_dict())
    check("1a. Pesos del original cargados en la versión adaptada",
          report["loaded"] + len(report["reshaped"]) == len(original.state_dict()) and not report["partial"],
          f"{report['loaded']} iguales + {len(report['reshaped'])} Linear -> Conv 1x1")
    x = torch.randn(4, 3, 224, 224, generator=generator)
    with torch.no_grad():
        original.eval()
        adapted.eval()
        d_eval = max_diff(original(x), adapted(x))
        original.train()
        adapted.train()
        d_train = max_diff(original(x), adapted(x))
    check("1b. Misma salida que el original a 224 (evaluación)", d_eval < 1e-5, f"máx |Δ| relativo = {d_eval:.2e}")
    check("1c. Misma salida que el original a 224 (entrenamiento)", d_train < 1e-5, f"máx |Δ| relativo = {d_train:.2e}")


def check_sizes(size, generator):
    model = build_efficientface(NUM_CLASSES, size).eval()
    shapes = {}
    hooks = [getattr(model, name).register_forward_hook(
        lambda _m, _i, out, name=name: shapes.__setitem__(name, tuple(out.shape))) for name in ("modulator", "local")]
    with torch.no_grad():
        logits = model(torch.rand(2, 3, size, size, generator=generator) * 255 * INPUT_SCALE)
    for hook in hooks:
        hook.remove()
    check(f"2. Ramas global y local con el mismo tamaño a {size}", shapes["modulator"] == shapes["local"]
          and tuple(logits.shape) == (2, NUM_CLASSES), f"{shapes}; salida {tuple(logits.shape)}")
    return model


def check_fx(model, size, generator):
    traced = torch.fx.symbolic_trace(model)
    x = torch.rand(2, 3, size, size, generator=generator)
    with torch.no_grad():
        d = max_diff(model(x), traced(x))
    ops = Counter(str(getattr(node.target, "__name__", node.target)) for node in traced.graph.nodes
                  if node.op in ("call_function", "call_method"))
    check("3. Trazado con torch.fx", d < 1e-6, f"máx |Δ| relativo = {d:.2e}; funciones y métodos: {dict(sorted(ops.items()))}")


def check_train_step(size, generator):
    model = build_efficientface(NUM_CLASSES, size).to(memory_format=torch.channels_last).train()
    x = torch.rand(4, 3, size, size, generator=generator).to(memory_format=torch.channels_last)
    y = torch.randint(0, NUM_CLASSES, (4,), generator=generator)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    check("4. Paso de entrenamiento con channels_last", all(g is not None and torch.isfinite(g).all() for g in grads),
          f"pérdida {float(loss):.4f}")


def check_fold(size, generator):
    mean, std = NORMALIZATIONS["imagenet"]
    reference = build_efficientface(NUM_CLASSES, size)
    randomize_batch_norm(reference, generator)
    reference.eval()
    folded = fold_input_normalization(copy.deepcopy(reference), mean, std)
    u = torch.randint(0, 256, (2, 3, size, size), generator=generator).float()
    normalized = (u / 255 - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
    with torch.no_grad():
        a = reference.conv1(normalized)[..., 1:, 1:]  # fila y columna 0 leen el relleno de ceros
        b = folded.conv1(u * INPUT_SCALE)[..., 1:, 1:]
    d = max_diff(a, b)
    check("5. Plegado de la normalización en conv1 (píxeles interiores)", d < 1e-4, f"máx |Δ| relativo = {d:.2e}")


def check_onnx(model, size, generator):
    x = torch.rand(1, 3, size, size, generator=generator)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "efficientface.onnx"
        try:
            torch.onnx.export(model, x, str(path), opset_version=17, input_names=["input"], output_names=["logits"])
        except Exception as error:
            check("6a. Exportación a ONNX", False, f"{type(error).__name__}: {error}")
            return
        check("6a. Exportación a ONNX", True, f"{path.stat().st_size / 1e6:.1f} MB")
        try:
            import onnx

            ops = Counter(node.op_type for node in onnx.load(str(path)).graph.node)
            print(f"     Operadores ONNX: {dict(sorted(ops.items()))}")
        except ImportError:
            print("     (onnx no está instalado: no se listan los operadores)")
        try:
            import onnxruntime as ort
        except ImportError:
            print("     (onnxruntime no está instalado: no se compara la salida)")
            return
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            d = max_diff(model(x), torch.from_numpy(session.run(None, {"input": x.numpy()})[0]))
        check("6b. ONNX Runtime = PyTorch", d < 1e-4, f"máx |Δ| relativo = {d:.2e}")


def check_imagenet(size):
    from torchvision.models import ShuffleNet_V2_X1_0_Weights

    model = build_efficientface(NUM_CLASSES, size)
    report = load_initial_weights(model, "imagenet")
    source = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)
    state = model.state_dict()
    same = all(torch.equal(state[k], v) for k, v in source.items()
               if not k.startswith("fc.") and state[k].shape == v.shape)
    corner = torch.equal(state["conv1.0.weight"][:24], source["conv1.0.weight"])
    zeros = (state["stage2.0.branch2.0.weight"][:, 24:].abs().sum() == 0
             and state["stage2.0.branch1.2.weight"][:, 24:].abs().sum() == 0)
    check("7. Carga parcial de ShuffleNetV2 IMAGENET1K_V1", same and corner and bool(zeros),
          f"{report['loaded']} completos, {len(report['partial'])} parciales, {len(report['skipped'])} omitidos (fc); "
          f"SHA-256 {report['source_sha256']}")
    for line in report["partial"]:
        print(f"     parcial: {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-size", type=int, default=160)
    parser.add_argument("--imagenet", action="store_true", help="Probar también la carga de los pesos de ImageNet")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    generator = torch.Generator().manual_seed(0)
    print(f"torch {torch.__version__}")

    check_equivalence(generator)
    model = check_sizes(args.input_size, generator)
    randomize_batch_norm(model, generator)
    check_fx(model, args.input_size, generator)
    check_train_step(args.input_size, generator)
    check_fold(args.input_size, generator)
    check_onnx(model, args.input_size, generator)
    if args.imagenet:
        check_imagenet(args.input_size)
    print(f"Parámetros con {NUM_CLASSES} clases: EfficientFace {count_parameters(model):,}; "
          f"MobileNetV2 {count_parameters(build_model(NUM_CLASSES)):,}".replace(",", "."))
    if failures:
        print(f"Fallan {len(failures)} comprobaciones: {failures}")
        sys.exit(1)
    print("Todas las comprobaciones son correctas.")


if __name__ == "__main__":
    main()
