"""FP32 con DDAMFN para EXPR de ABAW 8th, con la receta común (configuración básica).

Derivado de entrenar_fp32_efficientface.py (que a su vez deriva de entrenar_fp32.py de la línea base).
Datos, particiones, preprocesado, muestreo, pérdida, optimizador, programa de la tasa, congelación del
tronco, selección del modelo y salidas son los mismos; solo cambia el modelo. Diferencias:
- Modelo: DDAMFN (Zhang et al., 2023; DDAMFN++, red troncal MixedFeatureNet y dos cabezas de atención),
  importado de un clon local de github.com/simon20010923/DDAMFN (--ddamfn-repo), que no tiene licencia
  publicada y no se copia en el repositorio del TFM. Se entrena el grafo original (PReLU y máximo entre
  cabezas); la versión que acepta el conversor (PReLU descompuesta) se aplica solo al cuantizar y es exacta.
- Entrada fija de 112 × 112 (la convolución final de 7 × 7 necesita mapas de 7 × 7). Los recortes de
  Aff-Wild2 ya son de 112 × 112; MobileNetV2 y EfficientFace los amplían a 160.
- Pesos iniciales según --init: "affectnet8" (checkpoint publicado por los autores, --init-weights; la
  capa final se sustituye por una nueva de 8 clases) o "scratch". Con "affectnet8" la normalización de
  ImageNet de esos pesos se pliega en la primera convolución, como en las otras arquitecturas.
- Grupos de parámetros: --lr-head para los módulos sin pesos previos (con "affectnet8", solo la capa
  final) y --lr-backbone para el resto. --freeze-epochs congela lo preentrenado.
- Como en EfficientFace, una BatchNorm actúa sobre [N, C, 1, 1] (la del bloque Linear, tras la
  convolución de 7 × 7) y falla en entrenamiento si un lote tiene una sola muestra: solo en ese caso se
  descarta el último lote de la época.
- No se usan los complementos del entrenamiento original de DDAMFN (optimizador SAM, pérdida de atención
  entre cabezas, muestreador balanceado, RandomAffine, RandomErasing), igual que no se usó el LDG de
  EfficientFace: son método de entrenamiento, no arquitectura.

- Particiones: las de particiones.json (preparar_abaw.py). Antes de entrenar se comprueban las
  huellas SHA-256 de las anotaciones y los fotogramas útiles de cada vídeo.
- Entrenamiento: 1 de cada --train-stride fotogramas de cada vídeo y época. Cada vídeo recorre las
  fases en un orden sorteado con la semilla: las primeras --train-stride épocas son disjuntas y
  cubren todos los fotogramas útiles; la secuencia es reproducible.
- Pérdida: entropía cruzada con pesos por clase calculados en la partición de entrenamiento.
- Selección del modelo: F1 macro en la validación propia (1 de cada --val-stride fotogramas, fijo).
- Test: validación oficial, todos los fotogramas útiles, inferencia en FP32. Se guardan métricas por
  clase, matriz de confusión y logits por fotograma para compararlos después con PTQ y el sensor.

Ejemplo (los comandos completos están en README.md y en lanzar_semillas_ddamfn.sh):
    python entrenar_fp32_ddamfn.py --partitions ../tfm_facial_imx500/datos_abaw_v2/particiones.json \
        --expr-root ../datasets/ABAW_8th/.../EXPR_Recognition_Challenge \
        --images <recortes>/cropped_aligned <recortes>/cropped_aligned_new_50_vids \
        --ddamfn-repo ~/DDAMFN --init affectnet8 \
        --init-weights ~/DDAMFN/DDAMFN++/checkpoints_ver2.0/affecnet8_epoch25_acc0.6469.pth \
        --run resultados/fp32_ddamfn_affectnet8_s42 --seed 42
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # antes de inicializar CUDA

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from abaw import build_frame_index, find_expr_dirs, read_expr_dir, temporal_subset, video_group
from metricas import classification_metrics, file_sha256, utf8_console, write_report
from modelo_ddamfn import (DEFAULT_NORMALIZATION, NORMALIZATIONS, TAMANO_ENTRADA, cargar_codigo_ddamfn,
                           construir_clasificador, contar_parametros, info_codigo_ddamfn, plegar_normalizacion)
from modelo_facial import INPUT_SCALE, eval_transform, load_rgb, train_transform

CODE_FILES = ("entrenar_fp32_ddamfn.py", "abaw.py", "modelo_facial.py", "modelo_ddamfn.py", "metricas.py")
# Argumentos que pueden cambiar al reanudar sin alterar el experimento (la huella de --init-weights
# queda en config.json y sí se compara).
RESUME_FREE = {"resume", "run", "expr_root", "expr_train", "expr_val", "images", "init_weights", "ddamfn_repo"}


class FaceFrames(Dataset):
    def __init__(self, index, positions, transform):
        self.index, self.positions, self.transform = index, np.asarray(positions, dtype=np.int64), transform

    def __len__(self):
        return int(self.positions.size)

    def __getitem__(self, item):
        position = int(self.positions[item])
        return self.transform(load_rgb(self.index.path(position))), int(self.index.label[position]), position


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Algunas operaciones de CUDA no tienen versión determinista (p. ej., la retropropagación del
    # pooling adaptativo): se avisa en lugar de fallar. Por eso se repite con varias semillas.
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(_):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment(device):
    code_dir = Path(__file__).resolve().parent
    git = {}
    try:
        git["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=code_dir, capture_output=True,
                                       text=True, check=True).stdout.strip()
        git["dirty"] = bool(subprocess.run(["git", "status", "--porcelain"], cwd=code_dir, capture_output=True,
                                           text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        git = None
    return {
        "python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "device": str(device), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "versions": {name: package_version(name) for name in (
            "torch", "torchvision", "numpy", "pillow", "scikit-learn", "matplotlib")},
        "git": git, "code_sha256": {name: file_sha256(code_dir / name) for name in CODE_FILES},
    }


def class_weights(labels, num_classes, mode):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if (counts == 0).any():
        raise ValueError(f"Hay clases sin fotogramas de entrenamiento: {counts.tolist()}")
    if mode == "none":
        weights = np.ones(num_classes)
    elif mode == "balanced":
        weights = counts.sum() / (num_classes * counts)          # equivale a class_weight='balanced'
    else:  # sqrt
        weights = np.sqrt(counts.sum() / (num_classes * counts))
    weights /= (weights * counts).sum() / counts.sum()            # peso medio por fotograma = 1
    return counts.astype(np.int64), weights


def drops_last_batch(count, batch_size):
    """La BatchNorm del bloque Linear de DDAMFN recibe [N, C, 1, 1]: en entrenamiento falla con N = 1.
    Solo se descarta el último lote de la época cuando tendría una única muestra."""
    return count % batch_size == 1


def train_steps(count, batch_size):
    return count // batch_size if drops_last_batch(count, batch_size) else math.ceil(count / batch_size)


def make_loader(index, positions, transform, args, shuffle, epoch, cuda):
    generator = torch.Generator()
    generator.manual_seed(args.seed * 10_007 + epoch)
    return DataLoader(FaceFrames(index, positions, transform), batch_size=args.batch_size if shuffle else
                      2 * args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      worker_init_fn=seed_worker, generator=generator, pin_memory=cuda,
                      drop_last=shuffle and drops_last_batch(len(positions), args.batch_size))


def predict(model, loader, device):
    """Inferencia en FP32 (sin autocast): la línea base es FP32 también en la evaluación."""
    model.eval()
    logits, labels, positions = [], [], []
    with torch.no_grad():
        for images, expected, position in loader:
            inputs = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            logits.append(model(inputs).float().cpu().numpy())
            labels.append(expected.numpy())
            positions.append(position.numpy())
    logits = np.concatenate(logits)
    if not np.isfinite(logits).all():
        raise ValueError("Logits no finitos en la evaluación")
    return logits, np.concatenate(labels), np.concatenate(positions)


def save_confusion_figure(metrics, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    labels = metrics["labels"]
    confusion = np.asarray(metrics["confusion_expected_by_predicted"], dtype=np.float64)
    rows = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(7.5, 6.5))
    image = axis.imshow(rows, cmap="Blues", vmin=0, vmax=1)  # secuencial de un solo tono
    for i in range(len(labels)):
        for j in range(len(labels)):
            axis.text(j, i, f"{rows[i, j]:.2f}".replace(".", ",") + f"\n({int(confusion[i, j])})", ha="center", va="center", fontsize=7,
                      color="white" if rows[i, j] > 0.5 else "#1f1f1f")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicción")
    axis.set_ylabel("Etiqueta real")
    axis.set_title(title, fontsize=10)
    bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Proporción de la fila (exhaustividad)")
    bar.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def lr_lambda_factory(warmup_steps, total_steps):
    def factor(step):
        warmup = min(1.0, (step + 1) / max(1, warmup_steps))
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return warmup * 0.5 * (1.0 + math.cos(math.pi * progress))
    return factor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--expr-root", type=Path)
    parser.add_argument("--expr-train", type=Path)
    parser.add_argument("--expr-val", type=Path)
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="Mismas raíces y orden que en el inventario")
    parser.add_argument("--run", type=Path, required=True, help="Directorio nuevo para esta ejecución")
    parser.add_argument("--seed", type=int, default=42, help="Semilla del entrenamiento (la de la partición está en particiones.json)")
    parser.add_argument("--input-size", type=int, default=TAMANO_ENTRADA, help="Fija: 112 (DDAMFN no admite otra)")
    parser.add_argument("--ddamfn-repo", type=Path, default=Path("~/DDAMFN").expanduser(),
                        help="Clon de github.com/simon20010923/DDAMFN (fuera del repositorio del TFM)")
    parser.add_argument("--init", choices=("affectnet8", "scratch"), default="affectnet8",
                        help="Pesos iniciales: checkpoint publicado de AffectNet-8 (--init-weights) o ninguno")
    parser.add_argument("--init-weights", type=Path, help="Checkpoint publicado (solo con --init affectnet8)")
    parser.add_argument("--normalization", choices=("auto", *NORMALIZATIONS, "none"), default="auto",
                        help="Normalización de los pesos iniciales que se pliega en la primera convolución. "
                             "auto: imagenet con --init affectnet8 y none con --init scratch")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=1,
                        help="Épocas iniciales en que el tronco preentrenado está congelado")
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--train-stride", type=int, default=10)
    parser.add_argument("--val-stride", type=int, default=5)
    parser.add_argument("--test-stride", type=int, default=1)
    parser.add_argument("--class-weights", choices=("balanced", "sqrt", "none"), default="sqrt")
    parser.add_argument("--patience", type=int, default=0, help="Épocas sin mejora antes de parar (0 = sin parada)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--threads", type=int, default=None, help="Hilos de PyTorch en CPU")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Precisión mixta solo en el entrenamiento con CUDA (la evaluación es FP32)")
    parser.add_argument("--resume", action="store_true", help="Reanuda desde ultimo.pt en --run")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.train_stride, args.val_stride, args.test_stride) < 1:
        parser.error("Épocas, lote y pasos de muestreo deben ser positivos")
    if not 0 <= args.freeze_epochs < args.epochs:
        parser.error("--freeze-epochs debe ser menor que --epochs")
    if not args.expr_root and not (args.expr_train and args.expr_val):
        parser.error("Indica --expr-root o bien --expr-train y --expr-val")
    if args.input_size != TAMANO_ENTRADA:
        parser.error(f"DDAMFN solo admite --input-size {TAMANO_ENTRADA}")
    if (args.init == "affectnet8") != (args.init_weights is not None):
        parser.error("--init-weights se usa solo, y obligatoriamente, con --init affectnet8")
    if args.init_weights is not None and not args.init_weights.is_file():
        parser.error(f"No existe {args.init_weights}")
    if args.init == "scratch" and args.freeze_epochs:
        parser.error("Con --init scratch no hay tronco preentrenado: usa --freeze-epochs 0")
    if args.normalization == "auto":
        args.normalization = DEFAULT_NORMALIZATION[args.init]
    return args


def load_data(args):
    partitions = json.loads(args.partitions.read_text(encoding="utf-8"))
    labels = partitions["labels"]
    train_dir, val_dir = find_expr_dirs(args.expr_root) if args.expr_root else (args.expr_train, args.expr_val)
    train = {a.video: a for a in read_expr_dir(train_dir)}
    test = {a.video: a for a in read_expr_dir(val_dir)}
    partition_videos = partitions["partitions"]
    if set(partition_videos["test"]) != set(test):
        raise ValueError("El test del inventario debe contener toda la validación oficial")
    used_groups = set()
    indexes = {}
    if not partitions["image_roots"]:
        raise ValueError("particiones.json se generó sin recortes: repite preparar_abaw.py con --images")
    if len(partitions["image_roots"]) != len(args.images):
        raise ValueError("Indica las mismas raíces de recortes, en el mismo orden, que en el inventario")
    for split, videos in partition_videos.items():
        groups = {video_group(video) for video in videos}
        if used_groups & groups or len(set(videos)) != len(videos):
            raise ValueError(f"Vídeos repetidos o grupos compartidos en {split}")
        used_groups.update(groups)
        annotations = test if split == "test" else train
        for video in videos:
            annotation = annotations.get(video)
            if annotation is None or annotation.sha256 != partitions["annotations_sha256"][video]:
                raise ValueError(f"La anotación de {video} falta o difiere de la del inventario")
            if list(annotation.header) not in (labels, labels[:-1]):
                raise ValueError(f"Cabecera distinta en {video}")
        indexes[split] = build_frame_index(videos, annotations, args.images, partitions["frame_offset"],
                                           partitions["usable_frames"], partitions["images_listing_sha256"])
    return partitions, labels, indexes


def main():
    utf8_console()
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    cuda = device.type == "cuda"
    amp = args.amp and cuda
    args.run.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((args.run / name).exists() for name in ("fp32.pt", "ultimo.pt")):
        raise FileExistsError(f"{args.run} ya contiene un entrenamiento; usa otro --run o --resume")

    partitions, labels, indexes = load_data(args)
    train_index, val_index, test_index = indexes["train"], indexes["val_propia"], indexes["test"]
    num_classes = len(labels)
    counts, weights = class_weights(train_index.label, num_classes, args.class_weights)
    epoch_positions = {epoch: temporal_subset(train_index, args.train_stride, args.seed, epoch)
                       for epoch in range(1, args.epochs + 1)}
    steps = {epoch: train_steps(len(positions), args.batch_size) for epoch, positions in epoch_positions.items()}
    if min(steps.values()) == 0:
        raise ValueError("El muestreo deja al menos una época sin fotogramas de entrenamiento")
    total_steps = sum(steps.values())
    warmup_steps = int(round(args.warmup_epochs * steps[1]))
    val_positions = temporal_subset(val_index, args.val_stride)
    if np.unique(val_index.label[val_positions]).size != num_classes:
        raise ValueError("El muestreo de validación omite clases; reduce --val-stride antes de entrenar")

    DDAM, MixedFeatureNet = cargar_codigo_ddamfn(args.ddamfn_repo)
    model, init_report = construir_clasificador(DDAM, num_classes, args.init, args.init_weights)
    fold = args.normalization != "none"
    if fold:
        plegar_normalizacion(model, *NORMALIZATIONS[args.normalization])
    parameters = contar_parametros(model, MixedFeatureNet, DDAM)
    new_modules = init_report["new_modules"]
    pretrained_modules = [name for name, child in model.named_children()
                          if name not in new_modules and any(True for _ in child.parameters())]
    config = {
        **{key: (str(value) if isinstance(value, Path) else [str(v) for v in value] if isinstance(value, list) else value)
           for key, value in vars(args).items()},
        "labels": labels, "partitions_sha256": file_sha256(args.partitions),
        "partition_seed": partitions["seed"], "frame_offset": partitions["frame_offset"],
        "input_scale": INPUT_SCALE, "architecture": "DDAMFN", "ddamfn_upstream": info_codigo_ddamfn(args.ddamfn_repo),
        "training_graph": "original (PReLU y máximo entre cabezas); la versión para el IMX500 se aplica al cuantizar",
        "pretrained": init_report["source"], "init_report": init_report, "fold_normalization": fold,
        "normalization_values": dict(zip(("mean", "std"), NORMALIZATIONS[args.normalization])) if fold else None,
        "parameters": parameters["usados"], "parameters_total": parameters["total"],
        "pretrained_modules": pretrained_modules,
        "amp_effective": amp, "train_usable_frames": len(train_index), "train_counts": counts.tolist(),
        "class_weight_values": weights.tolist(), "val_usable_frames": len(val_index),
        "val_eval_frames": int(val_positions.size), "test_usable_frames": len(test_index),
        "steps_per_epoch": steps, "total_steps": total_steps, "warmup_steps": warmup_steps,
        "epochs_dropping_single_sample_batch": [epoch for epoch, positions in epoch_positions.items()
                                                if drops_last_batch(len(positions), args.batch_size)],
    }

    model.to(device, memory_format=torch.channels_last)
    groups = [{"params": [p for name in new_modules for p in getattr(model, name).parameters()],
               "lr": args.lr_head, "name": "sin_pesos_previos"}]
    if pretrained_modules:
        groups.append({"params": [p for name in pretrained_modules for p in getattr(model, name).parameters()],
                       "lr": args.lr_backbone, "name": "tronco_preentrenado"})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda_factory(warmup_steps, total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    history, best = [], {"f1": -1.0, "epoch": None, "val_metrics": None, "stale": 0}
    start_epoch = 1

    if args.resume and (args.run / "ultimo.pt").exists():
        state = torch.load(args.run / "ultimo.pt", map_location="cpu", weights_only=False)
        changed = {k for k in config if k not in RESUME_FREE and state["config"].get(k) != config[k]}
        if changed:
            raise ValueError(f"La configuración difiere de la ejecución guardada: {sorted(changed)}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"] + 1
        print(f"Reanudando en la época {start_epoch}", flush=True)
    else:
        write_report(args.run / "config.json", config)
        write_report(args.run / "entorno.json", environment(device))
        (args.run / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(json.dumps({k: config[k] for k in ("train_usable_frames", "val_eval_frames", "test_usable_frames",
                                             "train_counts", "class_weight_values", "total_steps", "parameters",
                                             "pretrained", "normalization", "pretrained_modules")},
                     ensure_ascii=False), flush=True)

    val_loader = make_loader(val_index, val_positions, eval_transform(args.input_size), args, False, 0, cuda)
    for epoch in range(start_epoch, args.epochs + 1):
        if args.patience and best["stale"] >= args.patience:
            break
        started = time.monotonic()
        seed_everything(args.seed * 10_007 + epoch)
        frozen = epoch <= args.freeze_epochs
        model.train()
        for name in pretrained_modules:
            module = getattr(model, name)
            module.requires_grad_(not frozen)
            if frozen:
                module.eval()  # conserva las estadísticas de BatchNorm mientras el tronco está congelado
        positions = epoch_positions[epoch]
        loader = make_loader(train_index, positions, train_transform(args.input_size), args, True, epoch, cuda)
        total_loss, seen = torch.zeros((), device=device), 0
        for images, expected, _ in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            expected = expected.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16 if cuda else torch.bfloat16, enabled=amp):
                loss = criterion(model(images), expected)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.detach() * len(images)
            seen += len(images)
        mean_loss = total_loss.item() / seen
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"Pérdida no finita en la época {epoch}")
        train_seconds = time.monotonic() - started
        logits, expected, _ = predict(model, val_loader, device)
        val = classification_metrics(expected, logits.argmax(axis=1), labels)
        record = {
            "epoch": epoch, "frozen_backbone": frozen, "train_samples": seen, "train_loss": mean_loss,
            "train_subset_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "lr_head_end": optimizer.param_groups[0]["lr"],
            "lr_backbone_end": optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else None,
            "val_f1_macro": val["f1_macro"], "val_accuracy": val["accuracy"],
            "val_f1_per_class": {label: val["per_class"][label]["f1"] for label in labels},
            "train_seconds": train_seconds, "epoch_seconds": time.monotonic() - started,
            "train_images_per_second": seen / max(train_seconds, 1e-9),
        }
        history.append(record)
        if val["f1_macro"] > best["f1"]:
            best.update({"f1": val["f1_macro"], "epoch": epoch, "val_metrics": val, "stale": 0})
            torch.save({"weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "labels": labels, "input_size": args.input_size, "input_scale": INPUT_SCALE,
                        "normalization_folded": fold, "epoch": epoch,
                        "partitions_sha256": config["partitions_sha256"], "seed": args.seed,
                        "architecture": "ddamfn", "init": args.init, "normalization": args.normalization,
                        "ddamfn_commit": config["ddamfn_upstream"]["commit"]},
                       args.run / "fp32.pt")
        else:
            best["stale"] += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "history": history, "best": best, "config": config}, args.run / "ultimo.pt")
        print(f"época {epoch:02d} | pérdida {record['train_loss']:.4f} | F1 macro val {val['f1_macro']:.4f} | "
              f"exactitud val {val['accuracy']:.4f} | {record['epoch_seconds']:.0f} s"
              f"{' | mejor' if best['epoch'] == epoch else ''}", flush=True)
        with (args.run / "historial.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            base_columns = [k for k in record if k != "val_f1_per_class"]
            writer.writerow(base_columns + [f"val_f1_{label}" for label in labels])
            for row in history:
                writer.writerow([row[k] for k in base_columns] + [row["val_f1_per_class"][label] for label in labels])

    # Test: el mejor checkpoint según la validación propia, evaluado una sola vez.
    checkpoint = torch.load(args.run / "fp32.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    model.to(device)
    test_positions = temporal_subset(test_index, args.test_stride)
    test_loader = make_loader(test_index, test_positions, eval_transform(args.input_size), args, False, 0, cuda)
    logits, expected, positions = predict(model, test_loader, device)
    predicted = logits.argmax(axis=1)
    test = classification_metrics(expected, predicted, labels)
    test.update({"split": "test (validación oficial de ABAW 8th)", "test_stride": args.test_stride,
                 "best_epoch": checkpoint["epoch"], "val_f1_macro_best": best["f1"],
                 "fp32_sha256": file_sha256(args.run / "fp32.pt"), "partitions_sha256": config["partitions_sha256"],
                 "note": "Solo fotogramas útiles (etiqueta válida y recorte disponible); ver resumen.md del inventario."})
    write_report(args.run / "fp32_test.json", test)
    write_report(args.run / "fp32_val.json", {**best["val_metrics"], "split": "validación propia",
                                              "val_stride": args.val_stride, "best_epoch": best["epoch"]})
    write_report(args.run / "entrenamiento.json", {"history": history, "best_epoch": best["epoch"],
                                                   "best_val_f1_macro": best["f1"],
                                                   "stopped_early": len(history) < args.epochs,
                                                   "finished_utc": datetime.now(timezone.utc).isoformat()})
    np.savez_compressed(args.run / "predicciones_test.npz", videos=np.asarray(test_index.videos),
                        video_index=test_index.video_index[positions], frame=test_index.frame[positions],
                        label=expected, logits=logits.astype(np.float32), predicted=predicted)
    save_confusion_figure(test, args.run / "confusion_test.png",
                          f"DDAMFN FP32 ({args.init}), test (validación oficial ABAW 8th), {len(expected)} fotogramas")
    print(f"Test FP32 (DDAMFN, {args.init}): F1 macro={test['f1_macro']:.4f}; exactitud={test['accuracy']:.4f} "
          f"(época {checkpoint['epoch']}, F1 macro val={best['f1']:.4f})")


if __name__ == "__main__":
    main()
