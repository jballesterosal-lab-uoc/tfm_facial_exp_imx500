"""DDAMFN (Zhang et al., 2023) para la cadena del TFM: carga segura, adaptación para torch.fx/MCT y plegado.

El código de DDAMFN no se copia aquí porque no tiene licencia publicada. Se importa de un clon local de
https://github.com/simon20010923/DDAMFN (carpeta DDAMFN++, red troncal MixedFeatureNet), que queda fuera
del repositorio del TFM. Este módulo solo añade:

- `adaptar()`: reescribe, solo en las instancias que se le pasan, tres bloques que impiden el trazado
  simbólico de torch.fx (lo usa MCT) o que pueden no estar admitidos por el conversor del IMX500:
    * CoordAtt de MixedFeatureNet y de las cabezas: sin `x.size()`, `cat`, `split`, `permute` ni
      `expand`. Exacto en evaluación: conv1, bn1 (con estadísticas fijas) y h_swish actúan punto a
      punto, así que aplicarlos por separado a las dos ramas equivale a concatenarlas, y el producto
      con difusión equivale a `expand`. En entrenamiento se usa el código original, porque la BatchNorm
      calcula entonces sus estadísticas sobre las dos ramas juntas.
    * MDConv: `torch.split` indexado en lugar de iterar sobre el resultado. Exacto en los dos modos.
    * AdaptiveAvgPool2d((None, 1)) y ((1, None)) → AvgPool2d con el núcleo de la dimensión que
      promedian. Exacto para una entrada de tamaño fijo.
  Opciones (todas exactas; sirven para probar qué operadores acepta el conversor):
    * prelu="descompuesta": PReLU(x) = (1 − a)·relu(x) + a·x, con dos convoluciones 1 × 1 en profundidad.
    * hswish="nn": h_swish propia → nn.Hardswish (misma función, un solo operador).
    * cabeza="nearest": en las cabezas, la rama de alto se replica a lo ancho con Upsample (vecino más
      próximo) antes del producto, para que ningún producto tenga difusión en los dos operandos.
- `ClasificadorDDAMFN`: DDAMNet sin los módulos que su forward no usa (bn, flatten), con los mismos nombres de
  parámetros y una sola salida (logits). Es el modelo que se entrena, se guarda y se cuantiza. El máximo entre cabezas se expresa
  como torch.maximum (`maximo="max"`; el original usa torch.max(a, b), la misma operación elemento a
  elemento) o como a + relu(b − a) (`maximo="relu"`), que es la misma función con operadores básicos.
- `plegar_normalizacion()`: igual que en las otras arquitecturas, para recibir u/256 en lugar de la
  normalización de ImageNet sobre u/255.

DDAMFN exige una entrada de 112 × 112: la convolución final en profundidad de 7 × 7 necesita mapas de 7 × 7.

Uso en el TFM:
- Entrenamiento (entrenar_fp32_ddamfn.py): `construir_clasificador()` con el código original (PReLU, máximo
  entre cabezas); `adaptar()` no se aplica.
- PTQ y conversor: `preparar_para_imx500()` aplica la versión «estandar» de la prueba de viabilidad del
  14/12/2026 (el conversor 3.18.2 rechaza PReLU: «[USOP] unsupported ops: PRelu»). Es exacta en FP32.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

TAMANO_ENTRADA = 112
IMAGENET_MEAN = (0.485, 0.456, 0.406)   # normalización de los pesos publicados (affectnet8_test.py)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SCALE = 1 / 256                   # misma rejilla que la entrada compilada del piloto

REPOSITORIO_ORIGINAL = "https://github.com/simon20010923/DDAMFN"
NORMALIZATIONS = {"imagenet": (IMAGENET_MEAN, IMAGENET_STD)}
DEFAULT_NORMALIZATION = {"affectnet8": "imagenet", "scratch": "none"}
VARIANTE_IMX500 = dict(prelu="descompuesta", hswish="nn", cabeza="nearest", maximo="relu")
OPCIONES = {"prelu": ("nativa", "descompuesta"), "hswish": ("original", "nn"), "cabeza": ("difusion", "nearest")}
_ORIGINALES: dict = {}


# --------------------------------------------------------------------------- #
# Código y pesos de terceros
# --------------------------------------------------------------------------- #
def cargar_codigo_ddamfn(repo: Path):
    """Importa networks.DDAM y networks.MixedFeatureNet del clon local (carpeta DDAMFN++)."""
    carpeta = Path(repo).expanduser().resolve() / "DDAMFN++"
    if not (carpeta / "networks" / "DDAM.py").is_file():
        raise FileNotFoundError(f"No encuentro {carpeta}/networks/DDAM.py: ¿has clonado DDAMFN en {repo}?")
    if str(carpeta) not in sys.path:
        sys.path.insert(0, str(carpeta))
    from networks import DDAM, MixedFeatureNet  # noqa: E402  (código de terceros, sin licencia publicada)
    _instalar_reescrituras(DDAM, MixedFeatureNet)
    return DDAM, MixedFeatureNet


def sha256(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def info_codigo_ddamfn(repo: Path) -> dict:
    """Commit del clon y huellas de los ficheros de DDAMFN que se importan (para config.json)."""
    import subprocess
    raiz = Path(repo).expanduser().resolve()
    try:
        commit = subprocess.run(["git", "-C", str(raiz), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    redes = raiz / "DDAMFN++" / "networks"
    return {"repositorio": REPOSITORIO_ORIGINAL, "commit": commit,
            "sha256": {nombre: sha256(redes / nombre) for nombre in ("DDAM.py", "MixedFeatureNet.py")}}


def leer_pesos(ruta: Path) -> dict:
    """state_dict de un checkpoint publicado (clave model_state_dict), sin ejecutar código.

    weights_only=True solo admite tensores y contenedores básicos: un pickle con otras clases falla
    en lugar de ejecutarse. MFN_msceleb.pth (modelo completo serializado) no se carga nunca.
    """
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    estado = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else None
    if not isinstance(estado, dict) or not all(torch.is_tensor(v) for v in estado.values()):
        raise ValueError(f"{ruta}: no contiene un state_dict")
    return {k.removeprefix("module."): v for k, v in estado.items()}


def clases_del_checkpoint(estado: dict) -> int:
    return int(estado["fc.weight"].shape[0])


def construir_ddamnet(DDAM, num_clases: int):
    # pretrained=False: la versión publicada cargaría MFN_msceleb.pth con pickle completo.
    return DDAM.DDAMNet(num_class=num_clases, num_head=2, pretrained=False)


# --------------------------------------------------------------------------- #
# Reescrituras (se activan por instancia con el atributo _fx)
# --------------------------------------------------------------------------- #
def _coordatt_mfn(self, x):
    if self.training or not getattr(self, "_fx", False):
        return _ORIGINALES["mfn_coordatt"](self, x)
    y_h = self.relu(self.bn1(self.conv1(self.pool_h(x))))      # (n, mip, h, 1)
    y_w = self.relu(self.bn1(self.conv1(self.pool_w(x))))      # (n, mip, 1, w)
    return x * torch.sigmoid(self.conv3(y_w)) * torch.sigmoid(self.conv2(y_h))   # identity * x_w * x_h


def _coordatt_cabeza(self, x):
    if self.training or not getattr(self, "_fx", False):
        return _ORIGINALES["cabeza_coordatt"](self, x)
    y_h = self.relu(self.bn1(self.conv1(self.Linear_h(x))))    # (n, mip, h, 1)
    y_w = self.relu(self.bn1(self.conv1(self.Linear_w(x))))    # (n, mip, 1, w)
    a_h = torch.sigmoid(self.conv2(y_h))
    a_w = torch.sigmoid(self.conv3(y_w))
    ampliar = getattr(self, "ampliar_h", None)
    if ampliar is not None:
        a_h = ampliar(a_h)                                      # (n, c, h, w)
    return a_w * a_h


def _mdconv(self, x):
    if not getattr(self, "_fx", False):
        return _ORIGINALES["mdconv"](self, x)
    if self.num_groups == 1:
        return self.mixed_depthwise_conv[0](x)
    partes = torch.split(x, self.split_channels, dim=1)
    return torch.cat([conv(partes[i]) for i, conv in enumerate(self.mixed_depthwise_conv)], dim=1)


def _instalar_reescrituras(DDAM, MixedFeatureNet) -> None:
    if _ORIGINALES:
        return
    _ORIGINALES["mfn_coordatt"] = MixedFeatureNet.CoordAtt.forward
    _ORIGINALES["cabeza_coordatt"] = DDAM.CoordAtt.forward
    _ORIGINALES["mdconv"] = MixedFeatureNet.MDConv.forward
    MixedFeatureNet.CoordAtt.forward = _coordatt_mfn
    DDAM.CoordAtt.forward = _coordatt_cabeza
    MixedFeatureNet.MDConv.forward = _mdconv


class PReLUDescompuesta(nn.Module):
    """PReLU por canal como (1 − a)·relu(x) + a·x, con dos convoluciones 1 × 1 en profundidad."""

    def __init__(self, prelu: nn.PReLU):
        super().__init__()
        a = prelu.weight.detach().clone().flatten()
        c = a.numel()
        if c == 1:
            raise ValueError("PReLU con un solo parámetro: no se conoce el número de canales")
        opciones = {"device": a.device, "dtype": a.dtype}   # mismo dispositivo que el modelo (CPU o GPU)
        self.positiva = nn.Conv2d(c, c, 1, groups=c, bias=False, **opciones)
        self.lineal = nn.Conv2d(c, c, 1, groups=c, bias=False, **opciones)
        with torch.no_grad():
            self.positiva.weight.copy_((1 - a).view(c, 1, 1, 1))
            self.lineal.weight.copy_(a.view(c, 1, 1, 1))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.positiva(self.relu(x)) + self.lineal(x)


def _sustituir(modelo: nn.Module, tipos, fabrica) -> int:
    n = 0
    for padre in list(modelo.modules()):
        for nombre, hijo in list(padre.named_children()):
            if isinstance(hijo, tipos):
                setattr(padre, nombre, fabrica(hijo))
                n += 1
    return n


def _formas_de_entrada(modelo: nn.Module, tipo, tamano: int) -> dict:
    formas, ganchos = {}, []
    for m in modelo.modules():
        if isinstance(m, tipo):
            ganchos.append(m.register_forward_pre_hook(
                lambda mod, ent: formas.__setitem__(id(mod), tuple(ent[0].shape[2:]))))
    estaba = modelo.training
    modelo.eval()
    try:
        with torch.no_grad():
            modelo(torch.zeros(1, 3, tamano, tamano, device=next(modelo.parameters()).device))
    finally:
        modelo.train(estaba)
        for g in ganchos:
            g.remove()
    return formas


def adaptar(red: nn.Module, DDAM, MixedFeatureNet, prelu="nativa", hswish="original", cabeza="difusion",
            tamano: int = TAMANO_ENTRADA) -> dict:
    """Activa las reescrituras en `red` (DDAMNet o ClasificadorDDAMFN) y aplica las opciones."""
    for clave, valor in (("prelu", prelu), ("hswish", hswish), ("cabeza", cabeza)):
        if valor not in OPCIONES[clave]:
            raise ValueError(f"{clave}={valor!r}: opciones {OPCIONES[clave]}")
    formas_mfn = _formas_de_entrada(red, MixedFeatureNet.CoordAtt, tamano)
    formas_cabeza = _formas_de_entrada(red, DDAM.CoordAtt, tamano)
    cambios = {"coordatt_mfn": 0, "coordatt_cabeza": 0, "mdconv": 0, "pooling_fijo": 0}
    for m in list(red.modules()):
        if isinstance(m, MixedFeatureNet.CoordAtt):
            h, w = formas_mfn[id(m)]
            m.pool_h = nn.AvgPool2d(kernel_size=(1, w))        # (None, 1): promedia la anchura
            m.pool_w = nn.AvgPool2d(kernel_size=(h, 1))        # (1, None): promedia la altura
            m._fx = True
            cambios["coordatt_mfn"] += 1
            cambios["pooling_fijo"] += 2
        elif isinstance(m, DDAM.CoordAtt):
            m._fx = True
            if cabeza == "nearest":
                h, w = formas_cabeza[id(m)]
                m.ampliar_h = nn.Upsample(scale_factor=(1.0, float(w)), mode="nearest")
            cambios["coordatt_cabeza"] += 1
        elif isinstance(m, MixedFeatureNet.MDConv):
            m._fx = True
            cambios["mdconv"] += 1
    if hswish == "nn":
        cambios["hswish_a_nn"] = _sustituir(red, (MixedFeatureNet.h_swish, DDAM.h_swish), lambda _: nn.Hardswish())
    if prelu == "descompuesta":
        cambios["prelu_descompuesta"] = _sustituir(red, nn.PReLU, PReLUDescompuesta)
    return cambios


class ClasificadorDDAMFN(nn.Module):
    """DDAMNet con salida única (logits), para el entrenamiento, MCT y el conversor.

    Toma los módulos de DDAMNet (features, cat_head0, cat_head1, Linear, fc) sin copiarlos, así que sus
    parámetros conservan los nombres originales. Se omiten bn y flatten, que DDAMNet.forward no usa.
    """

    def __init__(self, red: nn.Module, maximo: str = "max"):
        super().__init__()
        if maximo not in ("max", "relu"):
            raise ValueError("maximo debe ser 'max' o 'relu'")
        self.features = red.features
        self.num_head = int(red.num_head)
        for i in range(self.num_head):
            setattr(self, f"cat_head{i}", getattr(red, f"cat_head{i}"))
        self.Linear = red.Linear
        self.fc = red.fc
        self.maximo = maximo

    def forward(self, x):
        f = self.features(x)
        y = self.cat_head0(f)
        for i in range(1, self.num_head):
            h = getattr(self, f"cat_head{i}")(f)
            y = torch.maximum(y, h) if self.maximo == "max" else y + F.relu(h - y)
        y = self.Linear(f * y)
        return self.fc(torch.flatten(y, 1))


def construir_clasificador(DDAM, num_clases: int, init: str, pesos: Path | None = None):
    """Modelo para entrenar y su informe de inicialización (como load_initial_weights de EfficientFace).

    affectnet8: DDAMNet con los pesos publicados (state_dict, weights_only=True, strict) y una capa final
    nueva de `num_clases` salidas: las clases de AffectNet-8 (con Contempt) no son las de ABAW (con Other).
    scratch: inicialización por defecto de PyTorch en todos los módulos.
    new_modules: módulos de primer nivel sin pesos previos (--lr-head, sin congelar).
    """
    if init == "affectnet8":
        if pesos is None:
            raise ValueError("--init affectnet8 necesita --init-weights")
        estado = leer_pesos(pesos)
        red = construir_ddamnet(DDAM, clases_del_checkpoint(estado))
        red.load_state_dict(estado, strict=True)
        red.fc = nn.Linear(red.fc.in_features, num_clases)
        modelo = ClasificadorDDAMFN(red)
        return modelo, {"init": init, "source": f"checkpoint publicado: {Path(pesos).name}",
                        "source_sha256": sha256(pesos), "new_modules": ["fc"]}
    if init == "scratch":
        modelo = ClasificadorDDAMFN(construir_ddamnet(DDAM, num_clases))
        return modelo, {"init": init, "source": None, "source_sha256": None,
                        "new_modules": [name for name, _ in modelo.named_children()]}
    raise ValueError(f"init desconocido: {init}")


def contar_parametros(modelo: nn.Module, MixedFeatureNet=None, DDAM=None) -> dict:
    """Parámetros totales y usados. No se usan: bn y prelu de cada MDConv (su forward no los aplica) y
    CoordAtt.Linear de las cabezas. «usados» se cuenta igual que en EfficientFace y MobileNetV2 (todos los
    parámetros del forward, incluidas las BatchNorm)."""
    sin_uso = set()
    for m in modelo.modules():
        if MixedFeatureNet is not None and isinstance(m, MixedFeatureNet.MDConv):
            sin_uso.update(id(p) for p in list(m.bn.parameters()) + list(m.prelu.parameters()))
        if DDAM is not None and isinstance(m, DDAM.CoordAtt):
            sin_uso.update(id(p) for p in m.Linear.parameters())
    total = sum(p.numel() for p in modelo.parameters())
    return {"total": int(total), "usados": int(sum(p.numel() for p in modelo.parameters() if id(p) not in sin_uso))}


def preparar_para_imx500(modelo: ClasificadorDDAMFN, DDAM, MixedFeatureNet) -> dict:
    """Versión del grafo que acepta el conversor (VARIANTE_IMX500), exacta en FP32. Para PTQ y sensor."""
    opciones = {k: v for k, v in VARIANTE_IMX500.items() if k != "maximo"}
    cambios = adaptar(modelo, DDAM, MixedFeatureNet, **opciones)
    modelo.maximo = VARIANTE_IMX500["maximo"]
    return cambios


def plegar_normalizacion(clasificador: ClasificadorDDAMFN, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                         input_scale=INPUT_SCALE) -> None:
    """Igual que modelo_facial.fold_input_normalization, aplicado a conv1 de MixedFeatureNet.

    x_n = g·x + o, con g = 1/(255·s·σ) y o = −μ/σ por canal: la convolución absorbe g y el término
    constante Σ W·o se compensa en la media móvil de la BatchNorm. Exacto salvo en los píxeles del
    borde afectados por el relleno de ceros (prueba_conversion_ddamfn.py lo mide).
    """
    bloque = clasificador.features[0]
    conv, bn = bloque.conv, bloque.bn
    if conv.bias is not None or not isinstance(bn, nn.BatchNorm2d):
        raise ValueError("Se esperaba Conv2d sin sesgo seguida de BatchNorm2d")
    with torch.no_grad():
        std_t = torch.tensor(std, dtype=conv.weight.dtype)
        gain = 1.0 / (255.0 * input_scale * std_t)
        offset = -torch.tensor(mean, dtype=conv.weight.dtype) / std_t
        shift = (conv.weight * offset.view(1, -1, 1, 1)).sum(dim=(1, 2, 3))
        conv.weight.mul_(gain.view(1, -1, 1, 1))
        bn.running_mean.sub_(shift)
