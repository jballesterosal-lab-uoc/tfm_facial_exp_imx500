"""Inventario de ABAW 8th (EXPR, configuración básica) y particiones por vídeo.

Lee las anotaciones de Train_Set y Validation_Set, las cruza con los recortes de cara y:
1. Cuenta, por partición y por clase, vídeos y fotogramas (sin etiqueta, no válidos, sin recorte
   y útiles = etiqueta válida + recorte disponible).
2. Separa una validación propia por vídeo de origen, con los clips numerados y las caras
   izquierda/derecha en el mismo grupo. Estratifica por clase y usa una semilla fija.
   La validación oficial queda como test.
3. Guarda particiones.json (fuente de verdad para el entrenamiento), validacion_propia.txt,
   videos.csv, inventario.json, labels.txt y resumen.md.

No necesita PyTorch. Ejemplo:
    python preparar_abaw.py --expr-root /mnt/datasets/ABAW_8th/.../EXPR_Recognition_Challenge \
        --images /mnt/datasets/ABAW_8th/.../cropped_aligned --output datos_abaw
"""

import argparse
import csv
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from abaw import (find_expr_dirs, is_zip_root, locate_video_images, no_images, open_frame, read_expr_dir,
                  root_videos, usable_frames, video_group)
from metricas import file_sha256, utf8_console, write_report

SPLIT_NAMES = {"train": "Entrenamiento (propio)", "val_propia": "Validación propia", "test": "Test (validación oficial)"}


def fmt_int(value):
    return f"{int(value):,}".replace(",", " ")


def fmt_pct(part, total):
    return "–" if total == 0 else f"{100 * part / total:.1f}".replace(".", ",") + " %"


def inspect_annotations(annotations, official_split, roots, frame_offset, labels):
    records = []
    for annotation in annotations:
        if annotation.header != labels and annotation.header != labels[:-1]:
            raise ValueError(f"Cabecera distinta en {annotation.video}: {annotation.header} frente a {labels}")
        images = locate_video_images(annotation.video, roots) if roots else None
        # Sin directorio de recortes, el vídeo no aporta fotogramas útiles.
        numbers, values = usable_frames(annotation, no_images() if roots and images is None else images, frame_offset)
        line_numbers = np.arange(annotation.n_lines) + frame_offset
        valid = annotation.labels >= 0
        record = {
            "video": annotation.video, "group": video_group(annotation.video), "official_split": official_split,
            "annotation_sha256": annotation.sha256, "n_lines": annotation.n_lines,
            "n_unlabeled": int((annotation.labels == -1).sum()), "n_invalid": int((annotation.labels == -2).sum()),
            "n_valid": int(valid.sum()), "n_usable": int(numbers.size),
            "valid_per_class": np.bincount(annotation.labels[valid], minlength=len(labels)).tolist(),
            "usable_per_class": np.bincount(values, minlength=len(labels)).tolist(),
        }
        if roots:
            if images is None:
                record.update({"images_found": False, "n_images": 0, "n_valid_without_image": record["n_valid"],
                               "n_images_outside_annotation": 0})
            else:
                has_image = np.isin(line_numbers, images.frames, assume_unique=True)
                inside = (images.frames >= frame_offset) & (images.frames < frame_offset + annotation.n_lines)
                record.update({
                    "images_found": True, "images_root_index": images.root_index,
                    "n_images": int(images.frames.size), "image_name_width": images.width,
                    "image_extension": images.extension, "images_listing_sha256": images.listing_sha256,
                    "min_image_frame": int(images.frames.min()) if images.frames.size else None,
                    "max_image_frame": int(images.frames.max()) if images.frames.size else None,
                    "n_valid_without_image": int((valid & ~has_image).sum()),
                    "n_unlabeled_with_image": int(((annotation.labels == -1) & has_image).sum()),
                    "n_images_outside_annotation": int((~inside).sum()),
                    "n_other_files": len(images.other_files),
                })
                if images.frames.size:
                    sizes = []
                    for frame in images.frames[[0, images.frames.size // 2]]:
                        with open_frame(roots, annotation.video, images, frame) as image:
                            sizes.append(f"{image.size[0]}x{image.size[1]}")
                    record["sample_image_sizes"] = sizes
        records.append(record)
    return records


def split_train_videos(records, n_splits, fold, seed, n_classes):
    """StratifiedGroupKFold sobre los fotogramas útiles; los grupos son los vídeos de origen."""
    from sklearn.model_selection import StratifiedGroupKFold

    groups = sorted({record["group"] for record in records})
    group_id = {group: i for i, group in enumerate(groups)}
    labels, members = [], []
    for record in records:
        counts = record["usable_per_class"]
        labels.append(np.repeat(np.arange(n_classes), counts))
        members.append(np.full(sum(counts), group_id[record["group"]]))
    y, group_array = np.concatenate(labels), np.concatenate(members)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(y.size), y, group_array))
    for candidate in (fold, *(i for i in range(n_splits) if i != fold)):
        train_rows, val_rows = folds[candidate]
        validation_groups = {groups[i] for i in np.unique(group_array[val_rows])}
        fraction = len(validation_groups) / len(groups)
        if not 0.10 <= fraction <= 0.20:
            continue
        if np.unique(y[train_rows]).size != n_classes or np.unique(y[val_rows]).size != n_classes:
            continue
        train = sorted(r["video"] for r in records if r["group"] not in validation_groups)
        validation = sorted(r["video"] for r in records if r["group"] in validation_groups)
        return train, validation, candidate, fraction
    raise ValueError("Ningún pliegue respeta el 10–20 % de vídeos de origen y conserva todas las clases")


def summarize(records, partitions, labels, has_images):
    by_video = {record["video"]: record for record in records}
    summary = {}
    for split, videos in partitions.items():
        rows = [by_video[video] for video in videos]
        usable = np.sum([r["usable_per_class"] for r in rows], axis=0) if rows else np.zeros(len(labels), int)
        valid = np.sum([r["valid_per_class"] for r in rows], axis=0) if rows else np.zeros(len(labels), int)
        summary[split] = {
            "n_videos": len(rows), "n_groups": len({r["group"] for r in rows}),
            "n_lines": int(sum(r["n_lines"] for r in rows)),
            "n_unlabeled": int(sum(r["n_unlabeled"] for r in rows)),
            "n_invalid": int(sum(r["n_invalid"] for r in rows)),
            "n_valid": int(sum(r["n_valid"] for r in rows)),
            "n_valid_without_image": int(sum(r.get("n_valid_without_image", 0) for r in rows)) if has_images else None,
            "n_usable": int(sum(r["n_usable"] for r in rows)),
            "n_videos_without_usable": int(sum(r["n_usable"] == 0 for r in rows)),
            "valid_per_class": dict(zip(labels, valid.tolist())),
            "usable_per_class": dict(zip(labels, usable.tolist())),
            "videos_with_class": {label: int(sum(r["usable_per_class"][i] > 0 for r in rows))
                                  for i, label in enumerate(labels)},
        }
    return summary


def markdown_summary(summary, official_train, labels, meta, warnings):
    splits = list(summary)
    lines = [
        "# Inventario de ABAW 8th, tarea EXPR (configuración básica)", "",
        f"Generado el {meta['created_utc']} por `preparar_abaw.py`. Semilla de la partición: {meta['seed']}. "
        f"Validación propia: pliegue {meta['fold']} de StratifiedGroupKFold con {meta['n_splits']} pliegues "
        f"({fmt_pct(meta['actual_val_fraction'], 1)} de los vídeos de origen elegibles de entrenamiento). "
        f"Desfase línea→fotograma: {meta['frame_offset']}.", "",
        "Fotograma **útil**: etiqueta válida (0–{}) y recorte de cara disponible. Los fotogramas con −1 "
        "(sin etiqueta), con valores no válidos o sin recorte se excluyen del entrenamiento y de la evaluación.".format(len(labels) - 1),
        "", "## Clases", "", "| Índice | Clase |", "| ---: | --- |",
    ]
    lines += [f"| {i} | {label} |" for i, label in enumerate(labels)]
    lines += ["", "## Vídeos y fotogramas por partición", "",
              "| Partición | Vídeos | Vídeos de origen | Líneas anotadas | Sin etiqueta (−1) | No válidas | "
              "Etiqueta válida | Válidas sin recorte | Útiles |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split in splits:
        s = summary[split]
        no_image = "–" if s["n_valid_without_image"] is None else fmt_int(s["n_valid_without_image"])
        lines.append(f"| {SPLIT_NAMES[split]} | {s['n_videos']} | {s['n_groups']} | {fmt_int(s['n_lines'])} | "
                     f"{fmt_int(s['n_unlabeled'])} | {fmt_int(s['n_invalid'])} | {fmt_int(s['n_valid'])} | "
                     f"{no_image} | {fmt_int(s['n_usable'])} |")
    s = official_train
    no_image = "–" if s["n_valid_without_image"] is None else fmt_int(s["n_valid_without_image"])
    lines.append(f"| Train_Set original | {s['n_videos']} | {s['n_groups']} | {fmt_int(s['n_lines'])} | "
                 f"{fmt_int(s['n_unlabeled'])} | {fmt_int(s['n_invalid'])} | {fmt_int(s['n_valid'])} | "
                 f"{no_image} | {fmt_int(s['n_usable'])} |")
    lines += ["", "## Soporte por clase (etiquetas válidas, con o sin recorte)", "",
              "| Clase | Train_Set original | Entrenamiento | Validación propia | Test |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label in labels:
        cells = [fmt_int(s["valid_per_class"][label]) for s in (official_train, *summary.values())]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Soporte por clase (fotogramas útiles)", "",
              "| Clase | " + " | ".join(SPLIT_NAMES[s] for s in splits) + " |",
              "| --- |" + " ---: |" * len(splits)]
    for label in labels:
        cells = []
        for split in splits:
            s = summary[split]
            count = s["usable_per_class"][label]
            n_videos = s["videos_with_class"][label]
            cells.append(f"{fmt_int(count)} ({fmt_pct(count, s['n_usable'])}; {n_videos} vídeo{'' if n_videos == 1 else 's'})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    total_row = " | ".join(fmt_int(summary[s]["n_usable"]) for s in splits)
    lines += [f"| **Total** | {total_row} |", ""]
    ratio_rows = []
    for split in splits:
        counts = np.array(list(summary[split]["usable_per_class"].values()))
        if counts.min() > 0:
            ratio_rows.append(f"- {SPLIT_NAMES[split]}: clase mayoritaria / minoritaria = "
                              f"{counts.max() / counts.min():.1f}".replace(".", ","))
    lines += ["Desbalance:", *ratio_rows, ""]
    if warnings:
        lines += ["## Avisos", "", *[f"- {w}" for w in warnings], ""]
    return "\n".join(lines)


def main():
    utf8_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expr-root", type=Path, help="Directorio que contiene Train_Set y Validation_Set")
    parser.add_argument("--expr-train", type=Path, help="Directorio Train_Set (si no se usa --expr-root)")
    parser.add_argument("--expr-val", type=Path, help="Directorio Validation_Set (si no se usa --expr-root)")
    parser.add_argument("--images", type=Path, nargs="*", default=[],
                        help="Raíces de recortes, en orden: directorios con un subdirectorio por vídeo o los ZIP "
                             "originales (batch1.zip, batch2.zip). Para entrenar hay que descomprimirlos")
    parser.add_argument("--frame-offset", type=int, default=1, help="Número del fotograma de la primera línea")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Fracción nominal de vídeos para validación propia")
    parser.add_argument("--fold", type=int, default=0, help="Pliegue que se toma como validación propia")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("datos_abaw"))
    args = parser.parse_args()
    if not 0.1 <= args.val_fraction <= 0.2:
        parser.error("La decisión del 21/11 fija la validación propia entre el 10 % y el 20 % de los vídeos")
    if args.expr_root:
        train_dir, val_dir = find_expr_dirs(args.expr_root)
    elif args.expr_train and args.expr_val:
        train_dir, val_dir = args.expr_train, args.expr_val
    else:
        parser.error("Indica --expr-root o bien --expr-train y --expr-val")
    for root in args.images:
        if not (root.is_dir() or is_zip_root(root)):
            parser.error(f"La raíz de recortes {root} no es un directorio ni un ZIP")
    if args.output.exists():
        raise FileExistsError(args.output)

    train_annotations, val_annotations = read_expr_dir(train_dir), read_expr_dir(val_dir)
    labels = max((annotation.header for annotation in train_annotations), key=len)
    roots = list(args.images)
    train_records = inspect_annotations(train_annotations, "Train_Set", roots, args.frame_offset, labels)
    val_records = inspect_annotations(val_annotations, "Validation_Set", roots, args.frame_offset, labels)
    group_overlap = {r["group"] for r in train_records} & {r["group"] for r in val_records}
    eligible = [r for r in train_records if r["group"] not in group_overlap]

    n_splits = round(1 / args.val_fraction)
    if not 0 <= args.fold < n_splits:
        parser.error(f"--fold debe estar entre 0 y {n_splits - 1}")
    train_videos, own_val_videos, fold, fraction = split_train_videos(
        eligible, n_splits, args.fold, args.seed, len(labels)
    )
    partitions = {"train": train_videos, "val_propia": own_val_videos,
                  "test": sorted(r["video"] for r in val_records)}
    records = eligible + val_records
    split_of = {video: split for split, videos in partitions.items() for video in videos}
    for record in records:
        record["partition"] = split_of[record["video"]]
    excluded = [r for r in train_records if r["group"] in group_overlap]
    for record in excluded:
        record["partition"] = "excluido_por_solapamiento_con_test"
    summary = summarize(records, partitions, list(labels), bool(roots))
    official_train = summarize(train_records, {"Train_Set": [r["video"] for r in train_records]},
                               labels, bool(roots))["Train_Set"]

    warnings = []
    short_headers = [a.video for a in train_annotations + val_annotations if a.header == labels[:-1]]
    if short_headers:
        warnings.append(f"Cabeceras sin la última clase ({labels[-1]}): {', '.join(short_headers)}. "
                        "Se conservan los índices de las clases declaradas.")
    if not roots:
        warnings.append("No se indicaron recortes (--images): 'útiles' cuenta solo la etiqueta válida.")
    missing = [r["video"] for r in records if roots and not r.get("images_found", True)]
    if missing:
        warnings.append(f"{len(missing)} vídeos anotados sin directorio de recortes: {', '.join(missing[:20])}")
    outside = sum(r.get("n_images_outside_annotation", 0) for r in records)
    if outside:
        warnings.append(f"{fmt_int(outside)} recortes con número de fotograma fuera del rango anotado. "
                        "Revisa --frame-offset con la documentación del dataset.")
    if any(r.get("min_image_frame") == 0 for r in records):
        warnings.append("Hay recortes con número de fotograma 0: comprueba si el desfase debería ser 0.")
    if group_overlap:
        warnings.append(f"Vídeos de origen compartidos con el test: {', '.join(sorted(group_overlap))}. "
                        "Se conserva la validación oficial completa y se excluyen del Train_Set "
                        f"los siguientes vídeos: {', '.join(r['video'] for r in excluded)}.")
    for label in labels:
        if summary["val_propia"]["usable_per_class"][label] == 0:
            warnings.append(f"La clase {label} no tiene fotogramas útiles en la validación propia.")
    sizes = Counter(size for r in records for size in r.get("sample_image_sizes", []))
    annotated = {r["video"] for r in train_records + val_records}
    image_videos = set().union(*(root_videos(root) for root in roots)) if roots else set()
    unannotated = sorted(image_videos - annotated)
    if roots:
        warnings.append(f"Información: {len(image_videos)} vídeos con recortes; {len(unannotated)} sin anotación EXPR "
                        "(no se usan en esta tarea).")

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "ABAW 8th, EXPR, configuración básica del reto: clasificación por fotograma en las "
                    "clases de la cabecera; métrica principal F1 macro sobre todas las clases.",
        "expr_train_dir": str(train_dir), "expr_val_dir": str(val_dir),
        "image_roots": [str(root) for root in roots], "frame_offset": args.frame_offset,
        "seed": args.seed, "val_fraction_requested": args.val_fraction, "actual_val_fraction": fraction,
        "n_splits": n_splits, "preferred_fold": args.fold, "fold": fold,
        "split_method": f"sklearn.model_selection.StratifiedGroupKFold(n_splits={n_splits}, shuffle=True, "
                        f"random_state={args.seed}); pliegue {fold} = validación propia; grupo = vídeo de origen "
                        "con caras izquierda/derecha y clips numerados juntos; estratificación por etiqueta útil; "
                        "primer pliegue admisible tras probar el preferido: 10–20 % y todas las clases",
        "versions": {"python": platform.python_version(), "numpy": version("numpy"),
                     "scikit-learn": version("scikit-learn"), "pillow": version("pillow")},
    }
    particiones = {
        **meta, "labels": list(labels), "partitions": partitions,
        "excluded_train_videos": [r["video"] for r in excluded],
        "annotations_sha256": {r["video"]: r["annotation_sha256"] for r in records},
        "images_listing_sha256": {r["video"]: r.get("images_listing_sha256") for r in records} if roots else None,
        "usable_frames": {r["video"]: r["n_usable"] for r in records},
    }
    args.output.mkdir(parents=True)
    write_report(args.output / "particiones.json", particiones)
    (args.output / "validacion_propia.txt").write_text(
        f"# Validación propia: {len(own_val_videos)} vídeos; semilla {args.seed}; {meta['split_method']}\n"
        + "\n".join(own_val_videos) + "\n", encoding="utf-8")
    (args.output / "labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    write_report(args.output / "inventario.json", {**meta, "labels": list(labels), "summary": summary,
                                                    "official_summary": {"Train_Set": official_train,
                                                                         "Validation_Set": summary["test"]},
                                                    "excluded_train_videos": [r["video"] for r in excluded],
                                                    "sample_image_sizes": dict(sizes), "warnings": warnings,
                                                    "image_videos_without_expr": unannotated,
                                                    "particiones_sha256": file_sha256(args.output / "particiones.json")})
    columns = ["video", "group", "official_split", "partition", "n_lines", "n_unlabeled", "n_invalid", "n_valid",
               "n_valid_without_image", "n_usable", "n_images", "n_images_outside_annotation"]
    with (args.output / "videos.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns + [f"valid_{label}" for label in labels] + [f"usable_{label}" for label in labels])
        for r in sorted(records + excluded, key=lambda item: (item["partition"], item["video"])):
            writer.writerow([r.get(c, "") for c in columns] + r["valid_per_class"] + r["usable_per_class"])
    text = markdown_summary(summary, official_train, list(labels), meta, warnings)
    if sizes:
        text += "\nTamaño de los recortes (muestra de 2 imágenes por vídeo): " + \
                ", ".join(f"{size} ({fmt_int(n)})" for size, n in sizes.most_common()) + "\n"
    (args.output / "resumen.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
