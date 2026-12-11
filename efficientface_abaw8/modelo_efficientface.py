"""EfficientFace (Zhao, Liu y Zhou, AAAI 2021) adaptado a EXPR de ABAW 8th y a la cadena del IMX500.

Derivado de models/EfficientFace.py y models/modulator.py de
https://github.com/zengqunzhao/EfficientFace (commit 8d195375fb6a, 16/05/2024).
Copyright (c) 2021 Zengqun (Zeke) Zhao. Licencia MIT: ver LICENSE_EfficientFace.txt.
Los dos ficheros originales, sin cambios, están en referencia_original/models/.
comprobar_efficientface.py verifica que, con los mismos pesos y a 224 x 224, esta versión
da la misma salida que el original.

Cambios respecto al original. Ninguno altera los parámetros ni la función calculada, salvo la cabeza:
1. Resolución de entrada configurable (múltiplo de 16). El original corta el mapa de 56 x 56
   (entrada de 224) en cuatro parches fijos de 28 x 28 con índices escritos a mano. Aquí el mapa
   se parte por la mitad en alto y en ancho con torch.chunk. A 224 los parches son los mismos.
2. Atención de canal con convoluciones 1 x 1 y BatchNorm2d sobre el tensor medio [N, C, 1, 1].
   El original usa avg_pool2d con núcleo igual al tamaño del tensor, view, Linear + BatchNorm1d
   y expand_as. Es la misma operación con los mismos parámetros y nombres: los pesos Linear del
   original se cargan cambiando su forma a [out, in, 1, 1]. Se eliminan así las formas que dependen
   del tensor, que dificultan el trazado con torch.fx que usa MCT, y la BatchNorm1d suelta, que
   ahora sigue a una convolución.
3. Atención espacial y modulador sin expand_as: [N, C, 1, 1] x [N, 1, H, W] se difunde a [N, C, H, W].
4. Pooling global con adaptive_avg_pool2d + flatten (como MobileNetV2 de TorchVision) en lugar de
   x.mean([2, 3]). channel_shuffle sin `.data` (igual que ShuffleNetV2 de TorchVision).
5. Cabeza de N clases (8 en ABAW 8th). Al cargar pesos externos la capa fc nunca se reutiliza:
   sus clases o su orden no coinciden con los de ABAW (p. ej., AffectNet-8 tiene Contempt y no Other).

Pesos iniciales (`load_initial_weights`):
- "imagenet": ShuffleNetV2 1.0x de TorchVision (IMAGENET1K_V1). EfficientFace usa ese tronco con
  29 canales en conv1 en lugar de 24 (116 = 4 x 29 para la convolución por grupos de la rama local).
  Se copian todos los tensores del tronco; en los cinco que dependen de esos 24 canales se copian los
  24 primeros, los 5 filtros nuevos de conv1 conservan la inicialización por defecto y los pesos que
  los leen en el primer bloque de stage2 empiezan a cero. Así, al empezar, conv1 (en sus 24 primeros
  canales) y stage2 calculan lo mismo que ShuffleNetV2 de ImageNet. La rama local, el modulador y
  la cabeza empiezan sin pesos previos.
- "efficientface": checkpoint publicado por los autores (Pretrained_EfficientFace.tar, preentrenado
  en MS-Celeb-1M, o uno de los entrenados en RAF-DB, AffectNet o CAER-S). Se carga todo salvo fc.
- "scratch": sin pesos previos.
"""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from metricas import file_sha256
from modelo_facial import IMAGENET_MEAN, IMAGENET_STD, INPUT_SCALE

UPSTREAM_REPOSITORY = "https://github.com/zengqunzhao/EfficientFace"
UPSTREAM_COMMIT = "8d195375fb6afe98e6e1e27f06ec6cc71eedfd18"
STAGES_REPEATS = (4, 8, 4)
STAGES_OUT_CHANNELS = (29, 116, 232, 464, 1024)

# Media y desviación por canal (sobre u/255) con las que se entrenaron los pesos de cada origen.
# rafdb y affectnet: main.py y test&vis/test.py del repositorio original.
NORMALIZATIONS = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "rafdb": ((0.57535914, 0.44928582, 0.40079932), (0.20735591, 0.18981615, 0.18132027)),
    "affectnet": ((0.55391484, 0.43522123, 0.3821877), (0.24837189, 0.21625527, 0.20221159)),
}
DEFAULT_NORMALIZATION = {"imagenet": "imagenet", "efficientface": "rafdb", "scratch": "none"}


def depthwise_conv(i, o, kernel_size, stride=1, padding=0, bias=False):
    return nn.Conv2d(i, o, kernel_size, stride, padding, bias=bias, groups=i)


def channel_shuffle(x, groups):
    batchsize, num_channels, height, width = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(batchsize, -1, height, width)


def check_input_size(input_size):
    """La rama local parte en cuatro el mapa de entrada/4; cada mitad debe ser par para que su salida
    tenga el mismo tamaño que la de stage2. Eso exige una entrada múltiplo de 16."""
    if input_size < 32 or input_size % 16:
        raise ValueError(f"EfficientFace necesita una entrada múltiplo de 16 (p. ej., 112, 160 o 224); "
                         f"se ha pedido {input_size}")


class LocalFeatureExtractor(nn.Module):
    """Rama local: cuatro parches (cuadrantes) del mapa tras conv1 + maxpool, cada uno con dos
    convoluciones por grupos. Mismos nombres de capas que el original."""

    def __init__(self, inplanes, planes):
        super().__init__()
        if planes % inplanes:
            raise ValueError("planes debe ser múltiplo de inplanes (convolución por grupos)")
        self.relu = nn.ReLU()
        for i in range(1, 5):
            setattr(self, f"conv{i}_1", depthwise_conv(inplanes, planes, kernel_size=3, stride=2, padding=1))
            setattr(self, f"bn{i}_1", nn.BatchNorm2d(planes))
            setattr(self, f"conv{i}_2", depthwise_conv(planes, planes, kernel_size=3, stride=1, padding=1))
            setattr(self, f"bn{i}_2", nn.BatchNorm2d(planes))

    def _branch(self, i, patch):
        out = self.relu(getattr(self, f"bn{i}_1")(getattr(self, f"conv{i}_1")(patch)))
        return self.relu(getattr(self, f"bn{i}_2")(getattr(self, f"conv{i}_2")(out)))

    def forward(self, x):
        top, bottom = torch.chunk(x, 2, dim=2)
        patch_11, patch_12 = torch.chunk(top, 2, dim=3)      # fila 1: izquierda, derecha
        patch_21, patch_22 = torch.chunk(bottom, 2, dim=3)   # fila 2: izquierda, derecha
        out_1 = self._branch(1, patch_11)
        out_2 = self._branch(2, patch_21)
        out_3 = self._branch(3, patch_12)
        out_4 = self._branch(4, patch_22)
        left = torch.cat([out_1, out_2], dim=2)
        right = torch.cat([out_3, out_4], dim=2)
        return torch.cat([left, right], dim=3)


class InvertedResidual(nn.Module):
    """Bloque de ShuffleNetV2, sin cambios (mismo código que TorchVision y que el original)."""

    def __init__(self, inp, oup, stride):
        super().__init__()
        if not (1 <= stride <= 3):
            raise ValueError("illegal stride value")
        self.stride = stride
        branch_features = oup // 2
        assert (self.stride != 1) or (inp == branch_features << 1)
        if self.stride > 1:
            self.branch1 = nn.Sequential(
                depthwise_conv(inp, inp, kernel_size=3, stride=self.stride, padding=1),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(branch_features),
                nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if (self.stride > 1) else branch_features,
                      branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True),
            depthwise_conv(branch_features, branch_features, kernel_size=3, stride=self.stride, padding=1),
            nn.BatchNorm2d(branch_features),
            nn.Conv2d(branch_features, branch_features, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(branch_features),
            nn.ReLU(inplace=True))

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return channel_shuffle(out, 2)


class Channel(nn.Module):
    """Atención de canal. Equivale a Flatten + Linear + BatchNorm1d + ReLU + Linear del original
    aplicado al promedio global, escrita con convoluciones 1 x 1 sobre [N, C, 1, 1]."""

    def __init__(self, gate_channel, reduction_ratio=16, num_layers=1):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate_c = nn.Sequential()
        gate_channels = [gate_channel] + [gate_channel // reduction_ratio] * num_layers + [gate_channel]
        for i in range(len(gate_channels) - 2):
            self.gate_c.add_module(f"gate_c_fc_{i}", nn.Conv2d(gate_channels[i], gate_channels[i + 1], kernel_size=1))
            self.gate_c.add_module(f"gate_c_bn_{i + 1}", nn.BatchNorm2d(gate_channels[i + 1]))
            self.gate_c.add_module(f"gate_c_relu_{i + 1}", nn.ReLU())
        self.gate_c.add_module("gate_c_fc_final", nn.Conv2d(gate_channels[-2], gate_channels[-1], kernel_size=1))

    def forward(self, in_tensor):
        return self.gate_c(self.pool(in_tensor))  # [N, C, 1, 1]


class Spatial(nn.Module):
    """Atención espacial del original, sin expand_as (devuelve [N, 1, H, W])."""

    def __init__(self, gate_channel, reduction_ratio=16, dilation_conv_num=2, dilation_val=4):
        super().__init__()
        reduced = gate_channel // reduction_ratio
        self.gate_s = nn.Sequential()
        self.gate_s.add_module("gate_s_conv_reduce0", nn.Conv2d(gate_channel, reduced, kernel_size=1))
        self.gate_s.add_module("gate_s_bn_reduce0", nn.BatchNorm2d(reduced))
        self.gate_s.add_module("gate_s_relu_reduce0", nn.ReLU())
        for i in range(dilation_conv_num):
            self.gate_s.add_module(f"gate_s_conv_di_{i}", nn.Conv2d(reduced, reduced, kernel_size=3,
                                                                    padding=dilation_val, dilation=dilation_val))
            self.gate_s.add_module(f"gate_s_bn_di_{i}", nn.BatchNorm2d(reduced))
            self.gate_s.add_module(f"gate_s_relu_di_{i}", nn.ReLU())
        self.gate_s.add_module("gate_s_conv_final", nn.Conv2d(reduced, 1, kernel_size=1))

    def forward(self, in_tensor):
        return self.gate_s(in_tensor)


class Modulator(nn.Module):
    def __init__(self, gate_channel):
        super().__init__()
        self.channel_att = Channel(gate_channel)
        self.spatial_att = Spatial(gate_channel)

    def forward(self, in_tensor):
        att = torch.sigmoid(self.channel_att(in_tensor) * self.spatial_att(in_tensor))
        return att * in_tensor


class EfficientFace(nn.Module):

    def __init__(self, num_classes=7, input_size=224, stages_repeats=STAGES_REPEATS,
                 stages_out_channels=STAGES_OUT_CHANNELS):
        super().__init__()
        check_input_size(input_size)
        if len(stages_repeats) != 3:
            raise ValueError("expected stages_repeats as list of 3 positive ints")
        if len(stages_out_channels) != 5:
            raise ValueError("expected stages_out_channels as list of 5 positive ints")
        self.input_size = input_size  # solo informativo; forward no lo usa
        self._stage_out_channels = list(stages_out_channels)

        input_channels = 3
        output_channels = self._stage_out_channels[0]
        self.conv1 = nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, 2, 1, bias=False),
                                   nn.BatchNorm2d(output_channels),
                                   nn.ReLU(inplace=True))
        input_channels = output_channels
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        stage_names = [f"stage{i}" for i in [2, 3, 4]]
        for name, repeats, output_channels in zip(stage_names, stages_repeats, self._stage_out_channels[1:]):
            seq = [InvertedResidual(input_channels, output_channels, 2)]
            for _ in range(repeats - 1):
                seq.append(InvertedResidual(output_channels, output_channels, 1))
            setattr(self, name, nn.Sequential(*seq))
            input_channels = output_channels

        self.local = LocalFeatureExtractor(self._stage_out_channels[0], self._stage_out_channels[1])
        self.modulator = Modulator(self._stage_out_channels[1])

        output_channels = self._stage_out_channels[-1]
        self.conv5 = nn.Sequential(nn.Conv2d(input_channels, output_channels, 1, 1, 0, bias=False),
                                   nn.BatchNorm2d(output_channels),
                                   nn.ReLU(inplace=True))
        self.fc = nn.Linear(output_channels, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.modulator(self.stage2(x)) + self.local(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return self.fc(x)


def build_efficientface(num_classes, input_size):
    """Modelo sin pesos previos. Para evaluar o cuantizar: build_efficientface(...) y después
    load_state_dict(checkpoint["weights"]) (la normalización ya va plegada en el checkpoint)."""
    return EfficientFace(num_classes=num_classes, input_size=input_size)


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def copy_weights(model, source, new_modules=(), allow_partial=False):
    """Copia el diccionario `source` en el modelo y devuelve un informe.

    - Se ignoran las claves del origen que pertenecen a `new_modules` (módulos de primer nivel que
      empiezan sin pesos previos).
    - Las claves del modelo fuera de `new_modules` deben estar todas en el origen, y las del origen
      deben existir en el modelo: así se detecta un fichero equivocado.
    - Linear [out, in] -> Conv 1 x 1 [out, in, 1, 1] (atención de canal del original).
    - Con allow_partial, un tensor más pequeño que el de destino se copia en su esquina inicial; los
      canales de entrada sobrantes de las convoluciones se ponen a cero.
    """
    target = model.state_dict()  # comparte memoria con los parámetros y buffers del modelo
    report = {"loaded": 0, "reshaped": [], "partial": [], "skipped": []}

    def is_new(key):
        return key.split(".", 1)[0] in new_modules

    with torch.no_grad():
        for key, value in source.items():
            if is_new(key):
                report["skipped"].append(key)
                continue
            if key not in target:
                raise KeyError(f"El tensor {key} del origen no existe en EfficientFace: ¿fichero equivocado?")
            dest = target[key]
            value = value.to(dtype=dest.dtype)
            if value.shape == dest.shape:
                dest.copy_(value)
                report["loaded"] += 1
            elif (value.dim() == 2 and dest.dim() == 4 and tuple(dest.shape[2:]) == (1, 1)
                  and tuple(dest.shape[:2]) == tuple(value.shape)):
                dest.copy_(value.reshape(dest.shape))
                report["reshaped"].append(key)
            elif allow_partial and value.dim() == dest.dim() and all(s <= d for s, d in zip(value.shape, dest.shape)):
                if dest.dim() == 4 and dest.shape[1] > value.shape[1]:
                    dest[:, value.shape[1]:].zero_()
                dest[tuple(slice(0, s) for s in value.shape)].copy_(value)
                report["partial"].append(f"{key}: {list(value.shape)} -> {list(dest.shape)}")
            else:
                raise ValueError(f"Forma incompatible en {key}: {list(value.shape)} -> {list(dest.shape)}")
    # num_batches_tracked solo cuenta los pasos de BatchNorm (no interviene con momentum fijo) y falta
    # en algunos ficheros antiguos; se tolera su ausencia, como hace load_state_dict de PyTorch.
    missing = [key for key in target if key not in source and not is_new(key)
               and not key.endswith("num_batches_tracked")]
    if missing:
        raise ValueError(f"Al origen le faltan {len(missing)} tensores del modelo, p. ej. {missing[:5]}")
    model.load_state_dict(target)
    return report


def _strip_data_parallel(state):
    return {(key[len("module."):] if key.startswith("module.") else key): value for key, value in state.items()}


def load_initial_weights(model, init, weights_path=None):
    """Carga los pesos iniciales según `init` y devuelve un informe para config.json.

    new_modules: módulos de primer nivel que empiezan sin pesos previos. El entrenamiento los ajusta
    con --lr-head y no los congela; el resto es el tronco preentrenado (--lr-backbone).
    """
    names = [name for name, _ in model.named_children()]
    if init == "scratch":
        return {"init": init, "source": None, "source_sha256": None, "new_modules": names}
    if init == "imagenet":
        from torchvision.models import ShuffleNet_V2_X1_0_Weights

        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1
        source = weights.get_state_dict(progress=True, check_hash=True)
        cached = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(weights.url)
        info = {"source": f"torchvision ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 ({weights.url})",
                "source_sha256": file_sha256(cached) if cached.is_file() else None}
        new_modules = ["local", "modulator", "fc"]
        report = copy_weights(model, source, new_modules, allow_partial=True)
    elif init == "efficientface":
        if weights_path is None:
            raise ValueError("--init efficientface necesita --init-weights")
        weights_path = Path(weights_path)
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception as error:  # no se usa weights_only=False con ficheros descargados
            raise ValueError(f"No se puede leer {weights_path} con weights_only=True: {error}") from error
        source = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        info = {"source": f"checkpoint de los autores: {weights_path.name}", "source_sha256": file_sha256(weights_path)}
        new_modules = ["fc"]
        report = copy_weights(model, _strip_data_parallel(source), new_modules, allow_partial=False)
    else:
        raise ValueError(f"init desconocido: {init}")
    return {"init": init, **info, "new_modules": new_modules, **report}


def fold_input_normalization(model, mean, std, input_scale=INPUT_SCALE):
    """Igual que modelo_facial.fold_input_normalization, aplicado a conv1 de EfficientFace.

    Ajusta conv + BN iniciales para que la red reciba x = u·s en lugar de x_n = (u/255 − μ)/σ:
    x_n = g·x + o, con g = 1/(255·s·σ) y o = −μ/σ por canal. La convolución absorbe g y el término
    constante Σ W·o se compensa en la media móvil de la BatchNorm. Es exacto salvo en los píxeles del
    borde afectados por el relleno de ceros (comprobar_efficientface.py lo verifica).
    """
    conv, batch_norm = model.conv1[0], model.conv1[1]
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
