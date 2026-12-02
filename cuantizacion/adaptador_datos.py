"""Adaptador entre los scripts de PTQ y el código del entrenamiento FP32.

No reimplementa nada: lee los datos con `load_data()` de entrenar_fp32.py (mismas
comprobaciones de huellas e inventario), submuestrea con `temporal_subset()` de
abaw.py, agrupa con `video_group()`, preprocesa con `eval_transform()` y
`load_rgb()` de modelo_facial.py y construye el modelo con `build_model()`.

Los módulos del proyecto se importan dentro de las funciones, de modo que los
scripts que solo comparan resultados (comparar_variantes.py) no cargan PyTorch.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

NOMBRES_CLASES = ["Neutral", "Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Other"]
NUM_CLASES = len(NOMBRES_CLASES)
TAM_ENTRADA = 160

# Nombres de partición de estos scripts -> claves de particiones.json
PARTICIONES = {"entrenamiento": "train", "validacion": "val_propia", "test": "test"}


@dataclass(frozen=True)
class Fotograma:
    video: str
    frame: int      # el valor de index.frame, el mismo que guarda predicciones_test.npz
    etiqueta: int
    ruta: str


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=2)
def _cargar(ruta_particiones: str, expr_root: str, raices: tuple[str, ...]):
    import entrenar_fp32
    args = SimpleNamespace(partitions=Path(ruta_particiones), expr_root=Path(expr_root),
                           expr_train=None, expr_val=None, images=[Path(r) for r in raices])
    particiones, etiquetas, indices = entrenar_fp32.load_data(args)
    if list(etiquetas) != NOMBRES_CLASES:
        raise ValueError(f"Las etiquetas de particiones.json {etiquetas} no coinciden con NOMBRES_CLASES.")
    return particiones, indices


def listar_fotogramas(ruta_particiones, expr_root, raices_imagenes, particion: str, paso: int | None = None
                      ) -> list[Fotograma]:
    """Fotogramas útiles de una partición, en el orden de entrenar_fp32.py.

    paso=None: todos los fotogramas del índice (entrenamiento, para calibrar).
    paso=k: temporal_subset(índice, k), igual que el script FP32 (validación k=5, test k=1).
    """
    from abaw import temporal_subset
    _, indices = _cargar(str(ruta_particiones), str(expr_root), tuple(str(r) for r in raices_imagenes))
    indice = indices[PARTICIONES[particion]]
    posiciones = np.arange(len(indice)) if paso is None else np.asarray(temporal_subset(indice, paso))
    videos = list(indice.videos)
    return [Fotograma(str(videos[int(indice.video_index[p])]), int(indice.frame[p]), int(indice.label[p]),
                      str(indice.path(int(p)))) for p in posiciones]


def video_origen(video: str) -> str:
    """Grupo de vídeo de origen, con la misma función que separa las particiones."""
    from abaw import video_group
    return video_group(video)


def muestrear_calibracion(fotogramas: list[Fotograma], n: int, semilla: int) -> list[Fotograma]:
    """Calibración: n fotogramas de entrenamiento repartidos por igual entre vídeos.

    No usa las etiquetas para elegir (la calibración debe reflejar la distribución
    de entrada, no equilibrar clases). Determinista para una semilla.
    """
    por_video: dict[str, list[Fotograma]] = defaultdict(list)
    for f in fotogramas:
        por_video[f.video].append(f)
    rng = np.random.default_rng(semilla)
    videos = sorted(por_video)
    colas = {v: list(rng.permutation(len(por_video[v]))) for v in videos}
    orden_videos = [videos[i] for i in rng.permutation(len(videos))]
    elegidos: list[Fotograma] = []
    while len(elegidos) < n and any(colas.values()):
        for v in orden_videos:
            if colas[v] and len(elegidos) < n:
                elegidos.append(por_video[v][colas[v].pop()])
    if len(elegidos) < n:
        raise ValueError(f"Solo hay {len(elegidos)} fotogramas para calibrar (se pidieron {n}).")
    return elegidos


# --------------------------------------------------------------------------- #
# Preprocesado: el de evaluación de entrenar_fp32.py
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _transformacion():
    from modelo_facial import eval_transform
    return eval_transform(TAM_ENTRADA)


def escala_entrada() -> float:
    from modelo_facial import INPUT_SCALE
    inversa = 1.0 / INPUT_SCALE
    if abs(inversa - round(inversa)) > 1e-9:
        raise ValueError(f"INPUT_SCALE = {INPUT_SCALE} no es 1/entero: la entrada no se puede expresar en uint8.")
    return float(INPUT_SCALE)


def entrada_modelo(ruta: str | Path) -> np.ndarray:
    """Tensor CHW float32 exactamente como lo evalúa entrenar_fp32.py."""
    from modelo_facial import load_rgb
    x = _transformacion()(load_rgb(ruta))
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return np.ascontiguousarray(x, dtype=np.float32)


def cargar_imagen_uint8(ruta: str | Path) -> np.ndarray:
    """Bytes de la entrada (HWC uint8 de 160 × 160 × 3): los que se inyectan en el sensor.

    Se obtienen de la misma transformación de evaluación y se comprueba que
    entrada / INPUT_SCALE es entera; si no lo fuera, el PC y el sensor no podrían
    recibir la misma entrada y se avisa en lugar de redondear en silencio.
    """
    x = entrada_modelo(ruta) / escala_entrada()
    u = np.rint(x)
    if np.abs(x - u).max() > 1e-3 or u.min() < 0 or u.max() > 255:
        raise ValueError(f"{ruta}: la entrada de evaluación no es uint8 × INPUT_SCALE; "
                         "el sensor no recibiría los mismos valores que el PC.")
    return np.ascontiguousarray(u.astype(np.uint8).transpose(1, 2, 0))


def uint8_a_entrada(u8: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW float32 escalado con INPUT_SCALE (igual que entrada_modelo)."""
    return np.ascontiguousarray(u8.transpose(2, 0, 1).astype(np.float32) * np.float32(escala_entrada()))


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def construir_modelo(ruta_checkpoint: str | Path):
    """Modelo FP32 con build_model() y los pesos de fp32.pt (normalización ya plegada)."""
    import torch
    from modelo_facial import INPUT_SCALE, build_model

    ck = torch.load(ruta_checkpoint, map_location="cpu", weights_only=True)
    if list(ck["labels"]) != NOMBRES_CLASES:
        raise ValueError(f"Etiquetas del checkpoint {ck['labels']} distintas de NOMBRES_CLASES.")
    if ck["input_size"] != TAM_ENTRADA or ck["input_scale"] != INPUT_SCALE:
        raise ValueError(f"El checkpoint espera {ck['input_size']} px y escala {ck['input_scale']}.")
    if not ck.get("normalization_folded", False):
        raise ValueError("El checkpoint no tiene la normalización plegada: la entrada del IMX500 sería distinta.")
    modelo = build_model(len(ck["labels"]), pretrained=False)
    modelo.load_state_dict(ck["weights"], strict=True)  # ya incluye la normalización plegada
    return modelo.float().eval()
