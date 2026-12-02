"""Recuento independiente (pandas, sin abaw.py) para contrastar el inventario con datos sintéticos.

Uso:
    python pruebas/crear_mock_abaw.py /tmp/mock
    python preparar_abaw.py --expr-root /tmp/mock/Annotations --images /tmp/mock/cropped_aligned --output /tmp/datos_mock
    python pruebas/verificar_conteos.py /tmp/mock /tmp/datos_mock
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
mock, out = Path(sys.argv[1]), Path(sys.argv[2])
part = json.loads((out / "particiones.json").read_text())
rows = []
for split in ("Train_Set", "Validation_Set"):
    for txt in sorted((mock / "Annotations/EXPR_Recognition_Challenge" / split).glob("*.txt")):
        raw = txt.read_text().split("\n")[1:]
        while raw and not raw[-1].strip(): raw.pop()
        lab = pd.Series(pd.to_numeric(pd.Series(raw).str.strip(), errors="coerce").values)
        d = mock / "cropped_aligned" / txt.stem
        have = {int(p.stem) for p in d.glob("*.jpg")} if d.is_dir() else set()
        frames = np.arange(1, len(lab) + 1)
        ok = lab.between(0, 7).values & np.array([f in have for f in frames], bool)
        rows.append((split, txt.stem, int(ok.sum()), np.bincount(lab.values[ok].astype(int), minlength=8)))
mine = {v: n for _, v, n, _ in rows if any(v in videos for videos in part["partitions"].values())}
assert mine == part["usable_frames"], "usable_frames difiere"
for split, vids in part["partitions"].items():
    source = "Validation_Set" if split == "test" else "Train_Set"
    c = sum(cnt for official, v, _, cnt in rows if official == source and v in vids)
    print(split, len(vids), c.tolist(), int(c.sum()))
assert set(part["excluded_train_videos"]) == {"video90_left", "100-30-1280x720-1"}
assert "video90_left" in part["partitions"]["test"]
assert "100-30-1280x720-1" not in mine
# índice de entrenamiento y muestreo temporal
from abaw import read_expr_dir, build_frame_index, temporal_subset, video_group
ann = {a.video: a for d in ("Train_Set", "Validation_Set") for a in read_expr_dir(mock / "Annotations/EXPR_Recognition_Challenge" / d)}
idx = build_frame_index(part["partitions"]["train"], ann, [mock / "cropped_aligned"], 1, part["usable_frames"])
assert all(idx.path(i).is_file() for i in range(0, len(idx), 7))
a = temporal_subset(idx, 10, seed=0, epoch=1); b = temporal_subset(idx, 10, seed=0, epoch=1); c = temporal_subset(idx, 10, seed=0, epoch=2)
print("índice", len(idx), "época1", len(a), "repetible", np.array_equal(a, b), "época2 distinta", not np.array_equal(a, c), "fija", len(temporal_subset(idx, 5)))
cover = np.concatenate([temporal_subset(idx, 10, seed=42, epoch=e) for e in range(1, 11)])
assert len(cover) == len(set(cover.tolist())) == len(idx), "las 10 primeras épocas deben cubrir cada fotograma una vez"
assert not set(part["partitions"]["train"]) & set(part["partitions"]["val_propia"])
assert video_group("video12_1") == video_group("video12_2") == "video12"
assert video_group("100-30-1280x720-1") == "100-30-1280x720"
groups = [{video_group(v) for v in videos} for videos in part["partitions"].values()]
assert sum(map(len, groups)) == len(set().union(*groups))
print("OK")
