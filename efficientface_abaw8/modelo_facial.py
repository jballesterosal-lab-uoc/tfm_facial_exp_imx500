"""Modelo y preprocesado comunes al entrenamiento FP32, la prueba de conversión y la PTQ.

- `build_model` es la misma función que en modelo.py del piloto (MobileNetV2 de torchvision con
  la última capa lineal sustituida por una de N salidas).
- La entrada del modelo es u / 256, con u el valor uint8 de cada canal RGB. Es exactamente la
  rejilla de la entrada compilada del piloto (uint8, escala 1/256, desplazamiento 0, sin media ni
  desviación). Así, los bytes que se inyecten en el sensor reproducen sin redondeo la entrada FP32.
  (El piloto entrenaba con u / 255 y medía aparte la referencia `onnx_injected_input`.)
- `fold_input_normalization` adapta los pesos ImageNet a esa entrada sin añadir operaciones al grafo.
  Se aplica una sola vez, al crear el modelo para entrenar. Los checkpoints ya la incorporan:
  no se vuelve a aplicar al cargar un checkpoint para cuantizar o evaluar.
"""

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

INPUT_SCALE = 1 / 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)   # normalización de los pesos IMAGENET1K_V1 de torchvision
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(num_classes, pretrained=False):
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    model.classifier[-1] = nn.Linear(model.last_channel, num_classes)
    return model


def fold_input_normalization(model, mean=IMAGENET_MEAN, std=IMAGENET_STD, input_scale=INPUT_SCALE):
    """Ajusta conv + BN iniciales para que la red reciba x = u·s en lugar de x_n = (u/255 − μ)/σ.

    x_n = g·x + o, con g = 1/(255·s·σ) y o = −μ/σ por canal de entrada. La convolución absorbe g;
    el término constante Σ W·o se compensa en la media móvil de la BatchNorm siguiente. Es exacto
    salvo en los píxeles del borde afectados por el relleno de ceros (comprobado numéricamente).
    """
    conv, batch_norm = model.features[0][0], model.features[0][1]
    if conv.bias is not None or not isinstance(batch_norm, nn.BatchNorm2d):
        raise ValueError("Se esperaba Conv2d sin sesgo seguida de BatchNorm2d")
    with torch.no_grad():
        std_t = torch.tensor(std, dtype=conv.weight.dtype)
        gain = 1.0 / (255.0 * input_scale * std_t)
        offset = -torch.tensor(mean, dtype=conv.weight.dtype) / std_t
        shift = (conv.weight * offset.view(1, -1, 1, 1)).sum(dim=(1, 2, 3))
        conv.weight.mul_(gain.view(1, -1, 1, 1))
        batch_norm.running_mean.sub_(shift)
    return model


class ToScaledTensor:
    """PIL RGB -> tensor float u/256 (CHW), la misma rejilla que la entrada compilada."""

    def __call__(self, image):
        return transforms.functional.pil_to_tensor(image).float().mul_(INPUT_SCALE)


def eval_transform(input_size):
    # Se redimensiona en PIL (uint8) antes de escalar: los bytes resultantes son los que se inyectan.
    return transforms.Compose([
        transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR,
                          antialias=True),
        ToScaledTensor(),
    ])


def train_transform(input_size):
    return transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0), ratio=(0.9, 1.1),
                                     interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ToScaledTensor(),
    ])


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")
