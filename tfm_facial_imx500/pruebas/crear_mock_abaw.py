"""Crea una estructura ABAW EXPR sintética para probar los scripts. No son datos reales.

Incluye casos límite: vídeos _left/_right, un vídeo sin recortes, fotogramas sin recorte,
etiquetas -1 y líneas vacías al final."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
classes = "Neutral,Anger,Disgust,Fear,Happiness,Sadness,Surprise,Other"
probs = np.array([30, 3, 2, 1.5, 18, 10, 5, 30.0]); probs /= probs.sum()
ann = root / "Annotations" / "EXPR_Recognition_Challenge"
img = root / "cropped_aligned"
names_train = [f"{i}-30-640x480" for i in range(30)] + [
    "video10_left", "video10_right", "video11", "video12_1", "video12_2", "100-30-1280x720-1"
]
names_val = [f"{100+i}-30-1280x720" for i in range(8)] + ["video90_left", "video90_right"]
tile = np.zeros((112, 112, 3), np.uint8)
for split, names in (("Train_Set", names_train), ("Validation_Set", names_val)):
    (ann / split).mkdir(parents=True, exist_ok=True)
    for name in names:
        n = int(rng.integers(80, 200))
        labels = []
        while len(labels) < n:
            labels += [int(rng.choice(8, p=probs))] * int(rng.integers(5, 40))
        labels = np.array(labels[:n])
        labels[rng.random(n) < 0.05] = -1
        labels[:8] = np.arange(8)
        header = classes
        if name == "2-30-640x480":
            header = classes.rsplit(",", 1)[0]
            labels[labels == 7] = 6
        text = header + "\n" + "\n".join(map(str, labels)) + "\n"
        if name == "3-30-640x480":
            text += "\n\n"  # trailing blank lines
        if name == "4-30-640x480":
            text = text.replace("\n5\n", "\n9\n", 1)  # out-of-range value
        (ann / split / f"{name}.txt").write_text(text)
        if name == "video11":
            continue  # no image dir
        d = img / name; d.mkdir(parents=True, exist_ok=True)
        for k in range(1, n + 1):
            if rng.random() < 0.03:
                continue  # face not detected
            tile[:] = rng.integers(0, 255, 3, dtype=np.uint8)
            Image.fromarray(tile).save(d / f"{k:05d}.jpg", quality=70)
(ann / "Train_Set" / "video90_left.txt").write_bytes(
    (ann / "Validation_Set" / "video90_left.txt").read_bytes()
)
print("ok")
