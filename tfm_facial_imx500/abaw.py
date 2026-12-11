"""Lectura de las anotaciones EXPR de ABAW 8th (Aff-Wild2) y de los recortes de cara.

Formato que se espera (el inventario lo comprueba fichero a fichero):
- Un fichero .txt por vídeo en Train_Set y en Validation_Set.
- La primera línea enumera las clases separadas por comas.
- Cada línea siguiente es la etiqueta de un fotograma: un entero en [0, C-1], o -1 si el
  fotograma no tiene etiqueta válida.
- La línea k (k = 0, 1, ...) tras la cabecera corresponde al fotograma k + frame_offset, y su
  recorte es <raíz de recortes>/<vídeo>/<número con ceros a la izquierda>.<ext>.
  frame_offset = 1 por defecto (línea 0 -> 00001.jpg). El inventario avisa si no encaja.

Este módulo solo usa numpy: preparar_abaw.py se puede ejecutar sin PyTorch.
"""

import hashlib
import io
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

UNLABELED = -1   # valor de la anotación para "sin etiqueta"
INVALID = -2     # marca interna: línea que no es un entero válido o fuera de rango
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SIDE_SUFFIX = re.compile(r"_(left|right)$")
CLIP_SUFFIX = re.compile(r"^(video\d+)_\d+$|^(\d+-\d+-\d+x\d+)-\d+$")


def video_group(video):
    """Agrupa caras izquierda/derecha y clips numerados del mismo vídeo."""
    base = SIDE_SUFFIX.sub("", video)
    clip = CLIP_SUFFIX.fullmatch(base)
    return (clip[1] or clip[2]) if clip else base


@dataclass
class ExprAnnotation:
    video: str
    header: tuple
    labels: np.ndarray       # int64, una por línea; INVALID para líneas no válidas
    sha256: str

    @property
    def n_lines(self):
        return int(self.labels.size)


def read_expr_file(path):
    raw = Path(path).read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()  # líneas vacías al final: no son fotogramas
    if not lines:
        raise ValueError(f"Anotación vacía: {path}")
    header = tuple(item.strip() for item in lines[0].split(","))
    if any(re.fullmatch(r"-?\d+", item) for item in header):
        raise ValueError(f"La primera línea de {path} no parece una cabecera de clases: {lines[0]!r}")
    values = np.full(len(lines) - 1, INVALID, dtype=np.int64)
    for position, line in enumerate(lines[1:]):
        text = line.strip()
        if re.fullmatch(r"-?\d+", text):
            value = int(text)
            if value == UNLABELED or 0 <= value < len(header):
                values[position] = value
    return ExprAnnotation(Path(path).stem, header, values, hashlib.sha256(raw).hexdigest())


def find_expr_dirs(root):
    """Busca Train_Set y Validation_Set (sin distinguir mayúsculas) bajo root, hasta 4 niveles."""
    root = Path(root)
    found = {"train": [], "validation": []}
    for directory, subdirs, _ in os.walk(root):
        depth = len(Path(directory).relative_to(root).parts)
        if depth >= 4:
            subdirs[:] = []
        name = Path(directory).name.lower()
        if name == "train_set":
            found["train"].append(Path(directory))
        elif name == "validation_set":
            found["validation"].append(Path(directory))
    for split, paths in found.items():
        if len(paths) != 1:
            raise ValueError(
                f"Se esperaba un único directorio {split} bajo {root} y hay {len(paths)}: "
                f"{[str(p) for p in paths]}. Indica --expr-train y --expr-val explícitamente."
            )
    return found["train"][0], found["validation"][0]


def read_expr_dir(directory):
    files = sorted(Path(directory).glob("*.txt"))
    if not files:
        raise ValueError(f"No hay ficheros .txt en {directory}")
    return [read_expr_file(path) for path in files]


@dataclass
class VideoImages:
    root_index: int                     # índice de la raíz de recortes donde está el vídeo
    frames: np.ndarray                  # números de fotograma con recorte (ordenados)
    width: int                          # ceros a la izquierda del nombre
    extension: str
    listing_sha256: str                 # huella de la lista ordenada de nombres
    other_files: list = field(default_factory=list)

    def filename(self, frame):
        return f"{int(frame):0{self.width}d}{self.extension}"


def images_from_names(names, root_index, where):
    """Construye VideoImages a partir de los nombres de fichero de un vídeo y comprueba el patrón."""
    numbered, others = {}, []
    for name in names:
        stem, extension = os.path.splitext(name)
        if extension.lower() not in IMAGE_EXTENSIONS or not stem.isdigit():
            others.append(name)  # p. ej., .DS_Store
            continue
        number = int(stem)
        if number in numbered:
            raise ValueError(f"Fotograma {number} repetido en {where}")
        numbered[number] = name
    if not numbered:
        return VideoImages(root_index, np.zeros(0, dtype=np.int64), 0, "", hashlib.sha256(b"").hexdigest(), sorted(others))
    extensions = {os.path.splitext(name)[1] for name in numbered.values()}
    if len(extensions) != 1:
        raise ValueError(f"Extensiones mezcladas en {where}: {sorted(extensions)}")
    extension = extensions.pop()
    width = min(len(os.path.splitext(name)[0]) for name in numbered.values())
    for number, name in numbered.items():
        if name != f"{number:0{width}d}{extension}":
            raise ValueError(f"Nombre fuera de patrón en {where}: {name}")
    names = sorted(numbered.values())
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    frames = np.asarray(sorted(numbered), dtype=np.int64)
    return VideoImages(root_index, frames, width, extension, digest, sorted(others))


def list_video_images(folder, root_index):
    """Lista los recortes de un directorio de vídeo."""
    with os.scandir(folder) as entries:
        names = [entry.name for entry in entries if entry.is_file()]
    return images_from_names(names, root_index, folder)


# Raíces en ZIP (p. ej., cropped_aligned/batch1.zip): solo para el inventario, sin descomprimir.
# Estructura esperada dentro del ZIP: <carpeta>/<vídeo>/<fotograma>.jpg; se ignora __MACOSX/.
_ZIP_LISTINGS, _ZIP_HANDLES = {}, {}


def is_zip_root(root):
    return Path(root).suffix.lower() == ".zip" and Path(root).is_file()


def zip_listing(root):
    """{vídeo: (carpeta interna, [nombres])} leído del directorio central del ZIP (una vez por ZIP)."""
    key = str(root)
    if key not in _ZIP_LISTINGS:
        videos = {}
        with zipfile.ZipFile(root) as archive:
            for name in archive.namelist():
                parts = name.split("/")
                if len(parts) != 3 or parts[0] == "__MACOSX" or not parts[2]:
                    continue
                prefix, files = videos.setdefault(parts[1], (parts[0], []))
                if prefix != parts[0]:
                    raise ValueError(f"El vídeo {parts[1]} aparece bajo dos carpetas en {root}")
                files.append(parts[2])
        _ZIP_LISTINGS[key] = videos
    return _ZIP_LISTINGS[key]


def root_videos(root):
    """Nombres de los vídeos con recortes en una raíz (directorio o ZIP)."""
    if is_zip_root(root):
        return set(zip_listing(root))
    return {entry.name for entry in os.scandir(root) if entry.is_dir() and entry.name != "__MACOSX"}


def open_frame(roots, video, info, frame):
    """Abre el recorte de un fotograma como imagen PIL (raíz en directorio o en ZIP)."""
    from PIL import Image

    root = roots[info.root_index]
    if is_zip_root(root):
        key = str(root)
        if key not in _ZIP_HANDLES:
            _ZIP_HANDLES[key] = zipfile.ZipFile(root)
        prefix = zip_listing(root)[video][0]
        return Image.open(io.BytesIO(_ZIP_HANDLES[key].read(f"{prefix}/{video}/{info.filename(frame)}")))
    return Image.open(Path(root) / video / info.filename(frame))


def no_images():
    """Marcador para un vídeo anotado cuyo directorio de recortes no existe."""
    return VideoImages(-1, np.zeros(0, dtype=np.int64), 0, "", hashlib.sha256(b"").hexdigest())


def locate_video_images(video, roots):
    """Busca el vídeo en las raíces de recortes (directorios o ZIP), en orden. Devuelve None si no está."""
    matches = [index for index, root in enumerate(roots)
               if (video in zip_listing(root) if is_zip_root(root) else (Path(root) / video).is_dir())]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"El vídeo {video} aparece en varias raíces de recortes: {[str(roots[i]) for i in matches]}")
    root = roots[matches[0]]
    if is_zip_root(root):
        return images_from_names(zip_listing(root)[video][1], matches[0], f"{root}:{video}")
    return list_video_images(Path(root) / video, matches[0])


def usable_frames(annotation, images, frame_offset):
    """Fotogramas con etiqueta válida y recorte disponible: (números de fotograma, etiquetas)."""
    numbers = np.arange(annotation.n_lines, dtype=np.int64) + frame_offset
    valid = annotation.labels >= 0
    if images is not None:
        valid &= np.isin(numbers, images.frames, assume_unique=True)
    return numbers[valid], annotation.labels[valid]


@dataclass
class FrameIndex:
    """Índice plano de fotogramas de una partición (sin cadenas por fotograma)."""
    videos: list
    images: list            # VideoImages por vídeo
    roots: list
    video_index: np.ndarray  # int32
    frame: np.ndarray        # int64
    label: np.ndarray        # int64

    def __len__(self):
        return int(self.label.size)

    def path(self, position):
        video = int(self.video_index[position])
        info = self.images[video]
        return Path(self.roots[info.root_index]) / self.videos[video] / info.filename(self.frame[position])


def build_frame_index(videos, annotations_by_video, roots, frame_offset, expected_usable=None, expected_listings=None):
    """Construye el índice y verifica los recuentos y listados guardados en el inventario."""
    zipped = [str(root) for root in roots if is_zip_root(root)]
    if zipped:
        raise ValueError(f"El entrenamiento necesita los recortes descomprimidos; ZIP indicados: {zipped}")
    images, video_index, frames, labels = [], [], [], []
    for position, video in enumerate(videos):
        info = locate_video_images(video, roots)
        actual_listing = info.listing_sha256 if info is not None else None
        if expected_listings is not None and actual_listing != expected_listings[video]:
            raise ValueError(f"{video}: el listado de recortes no coincide con el inventario")
        if info is None:
            if expected_usable is None or int(expected_usable[video]) != 0:
                raise FileNotFoundError(f"No se encuentran los recortes de {video}")
            info = no_images()  # ya registrado en el inventario como vídeo sin recortes
        numbers, values = usable_frames(annotations_by_video[video], info, frame_offset)
        if expected_usable is not None and int(numbers.size) != int(expected_usable[video]):
            raise ValueError(
                f"{video}: {numbers.size} fotogramas útiles; particiones.json registra {expected_usable[video]}. "
                "Los datos o el desfase de fotogramas no coinciden con los del inventario."
            )
        images.append(info)
        video_index.append(np.full(numbers.size, position, dtype=np.int32))
        frames.append(numbers)
        labels.append(values)
    return FrameIndex(list(videos), images, [Path(root) for root in roots],
                      np.concatenate(video_index) if video_index else np.zeros(0, np.int32),
                      np.concatenate(frames) if frames else np.zeros(0, np.int64),
                      np.concatenate(labels) if labels else np.zeros(0, np.int64))


def temporal_subset(index, stride, seed=None, epoch=None):
    """Posiciones del índice que se conservan al tomar 1 de cada `stride` fotogramas de cada vídeo.

    Con seed y epoch (épocas numeradas desde 1), cada vídeo recorre las `stride` fases en un orden
    sorteado con la semilla: las épocas 1..stride son disjuntas y juntas cubren todos los fotogramas;
    a partir de ahí el ciclo se repite. Sin seed, la fase es 0 en todos los vídeos (subconjunto fijo
    para validación).
    """
    if stride < 1:
        raise ValueError("stride debe ser >= 1")
    if stride == 1:
        return np.arange(len(index))
    if seed is None:
        phases = np.zeros(len(index.videos), dtype=np.int64)
    else:
        if epoch is None or epoch < 1:
            raise ValueError("epoch debe ser >= 1 cuando se indica seed")
        orders = np.argsort(np.random.default_rng(int(seed)).random((len(index.videos), stride)), axis=1)
        phases = orders[:, (int(epoch) - 1) % stride]
    return np.flatnonzero(index.frame % stride == phases[index.video_index])
