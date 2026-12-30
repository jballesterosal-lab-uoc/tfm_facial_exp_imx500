#!/usr/bin/env python3
"""Cuantización post-entrenamiento del clasificador EXPR (ABAW 8th) con varias rutas de MCT.

Para cada semilla de calibración y cada variante:
  1. Cuantiza el modelo FP32 con MCT y el perfil del IMX500 (TPC 4.0).
  2. Exporta el ONNX (formato MCTQ) que consume el conversor del IMX500.
  3. Evalúa el modelo cuantizado simulado en PyTorch sobre la validación propia y el test.
  4. Guarda predicciones (con vídeo y fotograma), métricas, anchos de bit y memoria teórica de pesos.

Antes de cuantizar, comprueba que el adaptador reproduce el resultado FP32 del
informe (F1 macro de test 0,2412) y, si se indica, los logits de predicciones_test.npz.

Rutas (todas son post-entrenamiento; ninguna reentrena con etiquetas):
  ptq_mse      PTQ W8A8, umbrales por MSE (valores por defecto de MCT; config. del piloto)
  ptq_minmax   PTQ W8A8, umbrales min/max (NOCLIPPING) en pesos y activaciones
  ptq_kl       PTQ W8A8, umbrales de activaciones por divergencia KL
  gptq         PTQ W8A8 + GPTQ (ajuste de pesos por gradiente contra el modelo FP32, sin etiquetas)
  mp_w75       precisión mixta de pesos con el 75 % de la memoria de pesos a 8 bits
  mp_w50       precisión mixta de pesos con el 50 %
  mp_w50_gptq  precisión mixta al 50 % + GPTQ
  mp_wNN[_gptq] cualquier otro objetivo (p. ej. mp_w25_gptq), para explorar menos bits. Con tres cifras, en tanto
               por mil: mp_w375 = 37,5 % (3 bits de media), mp_w625 = 62,5 % (5) y mp_w875 = 87,5 % (7)
  ptq_wN       precisión única: todos los pesos a N bits (2-8) con un perfil propio derivado del TPC del IMX500
               (perfil_precision_unica); activaciones a 8 bits. Solo simulación en PyTorch: el IMX500 no admite
               pesos de 3, 5, 6 ni 7 bits

Escrito según la API documentada de MCT 2.6.0 (el proyecto usa 2.5.1) y sin ejecutar todavía:
haz primero la prueba de humo de la guía.
Si alguna llamada falla, compárala con la del piloto (misma versión instalada).
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.metadata as md
import json
import os
import platform
import random
import re
import shlex
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import adaptador_datos as ad
from metricas_ptq import comparar_predicciones, metricas

VARIANTES = {
    "ptq_mse": dict(metodo="ptq", act="MSE", pesos="MSE", mp=None,
                    descripcion="PTQ W8A8, umbrales MSE (por defecto)"),
    "ptq_minmax": dict(metodo="ptq", act="NOCLIPPING", pesos="NOCLIPPING", mp=None,
                       descripcion="PTQ W8A8, umbrales min/max"),
    "ptq_kl": dict(metodo="ptq", act="KL", pesos="MSE", mp=None,
                   descripcion="PTQ W8A8, activaciones por KL"),
    "gptq": dict(metodo="gptq", act="MSE", pesos="MSE", mp=None,
                 descripcion="GPTQ W8A8"),
    "mp_w75": dict(metodo="ptq", act="MSE", pesos="MSE", mp=0.75,
                   descripcion="Precisión mixta de pesos, 75 % de W8"),
    "mp_w50": dict(metodo="ptq", act="MSE", pesos="MSE", mp=0.50,
                   descripcion="Precisión mixta de pesos, 50 % de W8"),
    "mp_w50_gptq": dict(metodo="gptq", act="MSE", pesos="MSE", mp=0.50,
                        descripcion="Precisión mixta 50 % + GPTQ"),
}


def definir_variante(nombre: str) -> dict:
    """Variante por nombre. Además de las fijas, acepta mp_w<porcentaje>[_gptq] (p. ej. mp_w25_gptq)
    y ptq_w<bits> (precisión única con perfil propio, 2-8 bits)."""
    if nombre in VARIANTES:
        return VARIANTES[nombre]
    m = re.fullmatch(r"ptq_w([2-8])", nombre)
    if m:
        n = int(m.group(1))
        return dict(metodo="ptq", act="MSE", pesos="MSE", mp=None, bits_unica=n,
                    descripcion=f"PTQ W{n}A8 de precisión única, umbrales MSE (perfil propio)")
    m = re.fullmatch(r"mp_w(\d{1,2}|\d{2}[1-9])(_gptq)?", nombre)  # tres cifras: tanto por mil (mp_w375 = 37,5 %)
    if not m or int(m.group(1)) == 0:
        raise ValueError(f"Variante desconocida: {nombre}. Usa {list(VARIANTES)}, mp_w<1-99>[_gptq], "
                         "mp_w<tanto por mil de 3 cifras>[_gptq] (p. ej. mp_w375) o ptq_w<2-8>.")
    fraccion, gptq = int(m.group(1)) / (1000 if len(m.group(1)) == 3 else 100), bool(m.group(2))
    pct = f"{100 * fraccion:g}".replace(".", ",")
    return dict(metodo="gptq" if gptq else "ptq", act="MSE", pesos="MSE", mp=fraccion,
                descripcion=f"Precisión mixta de pesos, {pct} % de W8" + (" + GPTQ" if gptq else ""))


PAQUETES = ["torch", "torchvision", "model-compression-toolkit", "mct-quantizers", "edge-mdt-tpc",
            "onnx", "onnxruntime", "onnxruntime-extensions", "imx500-converter", "numpy", "pillow"]


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def guardar_json(ruta: Path, obj) -> None:
    ruta.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def liberar_memoria() -> None:
    """Recoge ya la memoria que MCT deja sin usar. No cambia ningún cálculo.

    En mp_w75_gptq de DDAMFN (29 y 30/12/2026) seguían ocupados unos 21 GB entre RAM y swap al empezar la evaluación, y
    el sistema mató el proceso las dos veces; en las demás variantes bajaban a 9-15 GB en ese punto (memoria_*.log).
    Causa probable, sin comprobar: objetos con referencias circulares, que Python solo libera cuando pasa su recolector
    completo, algo que depende de cuántos objetos se hayan creado.
    """
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fijar_semillas(semilla: int) -> None:
    import torch
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def configurar_determinismo() -> None:
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Igual que la evaluación FP32 del informe: FP32 estricto, sin TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def entorno() -> dict:
    import torch
    versiones = {}
    for p in PAQUETES:
        try:
            versiones[p] = md.version(p)
        except md.PackageNotFoundError:
            versiones[p] = None
    return {
        "python": sys.version,
        "plataforma": platform.platform(),
        "paquetes": versiones,
        "cuda_disponible": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "comando": " ".join(shlex.quote(a) for a in sys.argv),
    }


def recorrer_bits(obj, clave: str, encontrados: set) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == clave and isinstance(v, (int, float)):
                encontrados.add(int(v))
            recorrer_bits(v, clave, encontrados)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            recorrer_bits(v, clave, encontrados)


def obtener_tpc(version: str):
    """Perfil del IMX500. Intenta la firma actual de MCT, luego edgemdt_tpc y por último la antigua."""
    import model_compression_toolkit as mct
    try:
        return mct.get_target_platform_capabilities(tpc_version=version, device_type="imx500"), \
            "mct.get_target_platform_capabilities(tpc_version, device_type)"
    except TypeError:
        pass
    try:
        from edgemdt_tpc import get_target_platform_capabilities
        return get_target_platform_capabilities(tpc_version=version, device_type="imx500"), "edgemdt_tpc"
    except ImportError:
        pass
    return mct.get_target_platform_capabilities("pytorch", "imx500", target_platform_version="v" + version.split(".")[0]), \
        "mct.get_target_platform_capabilities('pytorch', 'imx500', version) [firma antigua]"


def volcar_tpc(tpc, ruta: Path) -> dict:
    """Guarda el TPC y resume los anchos de bit que admite (para no afirmarlos de memoria)."""
    datos = None
    for metodo in ("model_dump", "dict"):
        if hasattr(tpc, metodo):
            try:
                datos = getattr(tpc, metodo)(mode="json") if metodo == "model_dump" else getattr(tpc, metodo)()
                break
            except Exception:
                datos = None
    if datos is None:
        datos = {"repr": repr(tpc)}
    guardar_json(ruta, datos)
    bits_pesos, bits_act = set(), set()
    recorrer_bits(datos, "weights_n_bits", bits_pesos)
    recorrer_bits(datos, "activation_n_bits", bits_act)
    return {"bits_pesos": sorted(bits_pesos), "bits_activaciones": sorted(bits_act)}


def perfil_precision_unica(tpc, bits: int):
    """Copia del TPC en la que todos los pesos que se cuantizan van a `bits` bits.

    Sin precisión mixta, MCT 2.5.1 crea un solo candidato por nodo a partir de base_config
    (core/common/quantization/set_node_quantization_config.py), así que basta con cambiar ahí weights_n_bits. Todo lo
    demás (método simétrico por canal, activaciones a 8 bits, sesgos sin cuantizar, fusiones) queda como en el
    original. Si el TPC ya ofrece ese ancho (2, 4 y 8), se usa su propia configuración, con su simd_size.
    Los objetos del esquema son inmutables: se copian con model_copy y el TPC recibido no cambia.
    """
    def bits_nucleo(cfg):
        return {c.weights_n_bits for c in cfg.attr_weights_configs_mapping.values() if c.enable_weights_quantization}

    operadores, cambiados = [], []
    for op in tpc.operator_set:
        qco = getattr(op, "qc_options", None)
        base = getattr(qco, "base_config", None)
        if base is None or not bits_nucleo(base):
            operadores.append(op)
            continue
        nativas = [c for c in qco.quantization_configurations
                   if bits_nucleo(c) == {bits} and c.activation_n_bits == base.activation_n_bits]
        nueva = nativas[0] if nativas else base.model_copy(update={"attr_weights_configs_mapping": {
            nombre: (c.model_copy(update={"weights_n_bits": bits}) if c.enable_weights_quantization else c)
            for nombre, c in base.attr_weights_configs_mapping.items()}})
        opciones = type(qco)(quantization_configurations=(nueva,), base_config=nueva)
        operadores.append(op.model_copy(update={"qc_options": opciones}))
        cambiados.append(str(getattr(op.name, "value", op.name)))
    if not cambiados:
        raise ValueError("El TPC no tiene operadores con pesos cuantizados: el esquema no es el esperado.")
    return tpc.model_copy(update={"operator_set": tuple(operadores)}), cambiados


def niveles_por_canal(q, t) -> int | None:
    """Máximo de valores distintos por canal de salida (eje 0) tras aplicar el cuantizador q al peso t.

    Comprueba los bits en los valores de los pesos, no en el num_bits declarado: con N bits no puede pasar de 2^N.
    """
    import torch
    try:
        with torch.no_grad():
            v = q(t.detach()).flatten(1).sort(dim=1).values
            return int((v[:, 1:] != v[:, :-1]).sum(dim=1).max()) + 1
    except Exception:  # es solo una comprobación: no debe detener la variante
        return None


def resumen_bits(qmodelo) -> dict:
    """Anchos de bit y memoria teórica de pesos del modelo cuantizado por MCT.

    Busca por duck typing los envoltorios de mct_quantizers: módulos con
    `weights_quantizers` (pesos cuantizados) y con `activation_holder_quantizer`.
    Los sesgos y otros parámetros no cuantizados se cuentan aparte.
    """
    import torch
    param_por_bits: Counter = Counter()
    act_por_bits: Counter = Counter()
    capas = []
    ids_cuantizados = set()
    for nombre, mod in qmodelo.named_modules():
        cuant = getattr(mod, "weights_quantizers", None)
        if isinstance(cuant, dict) and cuant:
            for attr, q in cuant.items():
                t = getattr(mod, attr, None)
                if not isinstance(t, torch.Tensor):
                    t = getattr(getattr(mod, "layer", None), attr, None)
                bits = getattr(q, "num_bits", None)
                n = int(t.numel()) if isinstance(t, torch.Tensor) else 0
                if isinstance(t, torch.Tensor):
                    ids_cuantizados.add(id(t))
                param_por_bits[bits] += n
                capas.append({"capa": nombre, "atributo": attr, "bits": bits, "n_parametros": n,
                              "niveles_max_canal": niveles_por_canal(q, t) if isinstance(t, torch.Tensor) else None})
        aq = getattr(mod, "activation_holder_quantizer", None)
        if aq is not None:
            act_por_bits[getattr(aq, "num_bits", None)] += 1
    otros = sum(p.numel() for p in qmodelo.parameters() if id(p) not in ids_cuantizados)
    bytes_pesos = sum(n * b / 8 for b, n in param_por_bits.items() if b is not None)
    orden = lambda par: (par[0] is None, par[0] if par[0] is not None else 0)
    return {
        "parametros_por_bits": {str(b): n for b, n in sorted(param_por_bits.items(), key=orden)},
        "bytes_pesos_teoricos": bytes_pesos,
        "parametros_no_cuantizados": int(otros),
        "activaciones_por_bits": {str(b): n for b, n in sorted(act_por_bits.items(), key=orden)},
        "capas": capas,
    }


def info_mct(qinfo) -> dict:
    """Extrae de la información que devuelve MCT lo que sea serializable."""
    salida = {}
    for attr in ("final_resource_utilization", "mixed_precision_cfg"):
        valor = getattr(qinfo, attr, None)
        if valor is None:
            continue
        if hasattr(valor, "__dict__"):
            salida[attr] = {k: v for k, v in vars(valor).items() if not k.startswith("_")}
        else:
            salida[attr] = valor
    return salida


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
class DatasetFotogramas:
    """Dataset de estilo mapa (DataLoader solo necesita __len__ y __getitem__).

    Se define a nivel de módulo para que se pueda serializar si los workers no usan fork.
    """

    def __init__(self, fotogramas: list[ad.Fotograma]):
        self.fotogramas = fotogramas

    def __len__(self):
        return len(self.fotogramas)

    def __getitem__(self, i):
        f = self.fotogramas[i]
        return ad.entrada_modelo(f.ruta), f.etiqueta, i  # eval_transform de modelo_facial.py


def predecir(modelo, fotogramas, dispositivo, lote: int, trabajadores: int, canales_ultimo: bool = False
             ) -> np.ndarray:
    """Logits en FP32 estricto. canales_ultimo=True reproduce la evaluación de entrenar_fp32.py
    (modelo y entradas en channels_last); se usa solo para el modelo FP32."""
    import torch
    formato = torch.channels_last if canales_ultimo else torch.contiguous_format
    cargador = torch.utils.data.DataLoader(DatasetFotogramas(fotogramas), batch_size=lote, shuffle=False,
                                           num_workers=trabajadores, pin_memory=dispositivo.startswith("cuda"))
    logits = np.empty((len(fotogramas), ad.NUM_CLASES), dtype=np.float32)
    modelo = modelo.to(dispositivo, memory_format=formato).eval() if canales_ultimo else modelo.to(dispositivo).eval()
    with torch.no_grad():
        for x, _, idx in cargador:
            salida = modelo(x.to(dispositivo, non_blocking=True, memory_format=formato))
            if isinstance(salida, (list, tuple)):
                salida = salida[0]
            logits[idx.numpy()] = salida.float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Logits no finitos en la evaluación")
    return logits


def guardar_predicciones(ruta: Path, fotogramas, logits: np.ndarray) -> None:
    np.savez_compressed(
        ruta,
        logits=logits,
        pred=logits.argmax(1).astype(np.int16),
        etiqueta=np.array([f.etiqueta for f in fotogramas], dtype=np.int16),
        video=np.array([f.video for f in fotogramas]),
        frame=np.array([f.frame for f in fotogramas], dtype=np.int64),
        grupo=np.array([ad.video_origen(f.video) for f in fotogramas]),  # vídeo de origen (bootstrap)
    )


def generador_representativo(entradas: np.ndarray, lote: int):
    """Función sin argumentos que MCT llama cada vez que necesita recorrer la calibración."""
    def gen():
        for i in range(0, len(entradas), lote):
            yield [entradas[i:i + lote]]
    return gen


# --------------------------------------------------------------------------- #
# Comprobación FP32
# --------------------------------------------------------------------------- #
def comprobar_fp32(args, fot_test, logits_test, m_test) -> dict:
    """El adaptador debe reproducir el test FP32 de entrenar_fp32.py fotograma a fotograma.

    predicciones_test.npz (entrenar_fp32.py) guarda: videos (lista de vídeos), video_index
    y frame (por fotograma), label, logits y predicted.
    """
    resultado = {"f1_test": m_test["f1_macro"], "f1_test_esperado": args.f1_test_esperado,
                 "f1_coincide": round(m_test["f1_macro"], 4) == round(args.f1_test_esperado, 4)}
    if args.pred_fp32:
        ref = np.load(args.pred_fp32, allow_pickle=False)
        faltan = {"videos", "video_index", "frame", "label", "logits"} - set(ref.files)
        if faltan:
            raise SystemExit(f"{args.pred_fp32} no tiene el formato de entrenar_fp32.py (faltan {sorted(faltan)}).")
        videos_ref = np.asarray(ref["videos"]).astype(str)[ref["video_index"]]
        pos = {(v, int(fr)): i for i, (v, fr) in enumerate(zip(videos_ref, ref["frame"]))}
        if len(pos) != len(fot_test) or len(ref["logits"]) != len(fot_test):
            raise SystemExit(f"El npz tiene {len(ref['logits'])} fotogramas y el adaptador {len(fot_test)}.")
        try:
            orden = np.array([pos[(f.video, f.frame)] for f in fot_test])
        except KeyError as e:
            raise SystemExit(f"El fotograma {e} del adaptador no está en el npz: las particiones no coinciden.")
        ref_logits = ref["logits"][orden]
        dif = np.abs(ref_logits - logits_test)
        resultado.update({
            "mismo_orden_que_npz": bool(np.array_equal(orden, np.arange(len(orden)))),
            "etiquetas_coinciden": bool(np.array_equal(ref["label"][orden], [f.etiqueta for f in fot_test])),
            "max_abs_dif_logits": float(dif.max()),
            "concordancia_pred": float(np.mean(ref_logits.argmax(1) == logits_test.argmax(1))),
        })
        resultado["logits_coinciden"] = bool(dif.max() <= args.tolerancia_logits)
    resultado["ok"] = bool(resultado["f1_coincide"] and resultado.get("logits_coinciden", True)
                           and resultado.get("etiquetas_coinciden", True))
    return resultado


# --------------------------------------------------------------------------- #
# Cuantización
# --------------------------------------------------------------------------- #
def cuantizar(variante: dict, modelo_fp32, repr_gen, tpc, args) -> tuple:
    import model_compression_toolkit as mct
    E = mct.core.QuantizationErrorMethod
    qc = mct.core.QuantizationConfig(
        activation_error_method=getattr(E, variante["act"]),
        weights_error_method=getattr(E, variante["pesos"]),
        z_threshold=args.z_threshold,
    )
    info = {"config_cuantizacion": {"act": variante["act"], "pesos": variante["pesos"], "z_threshold": args.z_threshold}}
    objetivo = None
    if variante["mp"] is not None:
        mpc = mct.core.MixedPrecisionQuantizationConfig(num_of_images=args.mp_imagenes)
        core = mct.core.CoreConfig(quantization_config=qc, mixed_precision_config=mpc)
        ru = mct.core.pytorch_resource_utilization_data(copy.deepcopy(modelo_fp32), repr_gen,
                                                        core_config=core, target_platform_capabilities=tpc)
        objetivo = mct.core.ResourceUtilization(weights_memory=ru.weights_memory * variante["mp"])
        info["ru_max_bytes_pesos"] = float(ru.weights_memory)
        info["objetivo_bytes_pesos"] = float(ru.weights_memory * variante["mp"])
    else:
        core = mct.core.CoreConfig(quantization_config=qc)

    modelo = copy.deepcopy(modelo_fp32)
    t0 = time.perf_counter()
    if variante["metodo"] == "gptq":
        extra_config, extra_datos = {}, {}
        if args.gptq_lote and args.gptq_lote != args.lote_calib:
            # Mismas imágenes en el mismo orden, en lotes menores, solo para GPTQ (ajuste y hessiano). La calibración y
            # la sensibilidad siguen con --lote-calib. Con el lote por defecto, la llamada es la de siempre.
            entradas = np.concatenate([lote[0] for lote in repr_gen()])
            extra_datos["gptq_representative_data_gen"] = generador_representativo(entradas, args.gptq_lote)
            extra_config["hessian_batch_size"] = args.gptq_lote
        gcfg = mct.gptq.get_pytorch_gptq_config(n_epochs=args.gptq_epocas, **extra_config)
        info["gptq_epocas"] = args.gptq_epocas
        info["gptq_lote"] = args.gptq_lote or args.lote_calib
        qmodelo, qinfo = mct.gptq.pytorch_gradient_post_training_quantization(
            modelo, repr_gen, target_resource_utilization=objetivo, core_config=core,
            gptq_config=gcfg, target_platform_capabilities=tpc, **extra_datos)
    else:
        qmodelo, qinfo = mct.ptq.pytorch_post_training_quantization(
            modelo, repr_gen, target_resource_utilization=objetivo, core_config=core,
            target_platform_capabilities=tpc)
    info["segundos_cuantizacion"] = round(time.perf_counter() - t0, 1)
    info["mct"] = info_mct(qinfo)
    return qmodelo, info


def exportar_onnx(qmodelo, entrada_ejemplo: np.ndarray, ruta: Path) -> None:
    import model_compression_toolkit as mct

    def un_lote():
        yield [entrada_ejemplo[:1]]

    mct.exporter.pytorch_export_model(model=qmodelo, save_model_path=str(ruta), repr_dataset=un_lote)


def verificar_onnx(ruta_onnx: Path, fotogramas, logits_torch: np.ndarray, n: int) -> dict:
    """Compara el ONNX (ONNX Runtime + mct_quantizers) con la simulación en PyTorch en n fotogramas."""
    import mct_quantizers as mctq
    import onnxruntime as ort
    sesion = ort.InferenceSession(str(ruta_onnx), mctq.get_ort_session_options(), providers=["CPUExecutionProvider"])
    nombre_entrada = sesion.get_inputs()[0].name
    indices = np.linspace(0, len(fotogramas) - 1, num=min(n, len(fotogramas)), dtype=int)
    salidas = []
    for i in indices:
        x = ad.uint8_a_entrada(ad.cargar_imagen_uint8(fotogramas[i].ruta))[None]
        salidas.append(sesion.run(None, {nombre_entrada: x})[0][0])
    salidas = np.stack(salidas)
    ref = logits_torch[indices]
    return {
        "n": int(len(indices)),
        "concordancia_pred": float(np.mean(salidas.argmax(1) == ref.argmax(1))),
        "max_abs_dif_logits": float(np.abs(salidas - ref).max()),
    }


def convertir(plantilla: str, ruta_onnx: Path, carpeta: Path) -> dict:
    salida = carpeta / "conversor"
    cmd = plantilla.format(onnx=shlex.quote(str(ruta_onnx)), salida=shlex.quote(str(salida)))
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    (carpeta / "conversor.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    return {"comando": cmd, "codigo_salida": proc.returncode, "segundos": round(time.perf_counter() - t0, 1),
            "archivos": sorted(str(p.relative_to(carpeta)) for p in salida.rglob("*")) if salida.exists() else []}


# --------------------------------------------------------------------------- #
# Principal
# --------------------------------------------------------------------------- #
def argumentos():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--sha256-checkpoint", default=None, help="SHA-256 esperado de fp32.pt (se comprueba si se da)")
    p.add_argument("--partitions", required=True, type=Path)
    p.add_argument("--expr-root", required=True, type=Path)
    p.add_argument("--images", required=True, nargs="+", type=Path, help="mismas raíces y orden que en el inventario")
    p.add_argument("--pred-fp32", type=Path, default=None, help="predicciones_test.npz de la ejecución FP32")
    p.add_argument("--f1-test-esperado", type=float, default=0.2412)
    p.add_argument("--tolerancia-logits", type=float, default=1e-4)
    p.add_argument("--forzar", action="store_true", help="continuar aunque falle la comprobación FP32")
    p.add_argument("--run", type=Path, default=None, help="carpeta de salida")
    p.add_argument("--variantes", nargs="+", default=list(VARIANTES),
                   help=f"{', '.join(VARIANTES)}, mp_w<porcentaje>[_gptq] (p. ej. mp_w25 mp_w25_gptq) o "
                        "ptq_w<bits> (precisión única, 2-8)")
    p.add_argument("--semillas-calib", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--n-calib", type=int, default=1024)
    p.add_argument("--lote-calib", type=int, default=32)
    p.add_argument("--z-threshold", type=float, default=16.0, help="igual que en el piloto")
    p.add_argument("--gptq-epocas", type=int, default=10)
    p.add_argument("--gptq-lote", type=int, default=None,
                   help="lote de GPTQ, para el ajuste y el hessiano (por defecto, --lote-calib). Un lote menor necesita "
                        "menos memoria de GPU, pero da más pasos por época: hay que declararlo")
    p.add_argument("--mp-imagenes", type=int, default=64, help="imágenes para la sensibilidad de precisión mixta")
    p.add_argument("--tpc-version", default="4.0")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--lote-eval", type=int, default=256)
    p.add_argument("--lote-eval-cuantizado", type=int, default=None,
                   help="lote para evaluar el modelo cuantizado (por defecto, --lote-eval). El modelo de MCT guarda "
                        "la salida de todos sus nodos durante la inferencia: DDAMFN no cabe en la GPU con 256")
    p.add_argument("--paso-validacion", type=int, default=5, help="el --val-stride del entrenamiento")
    p.add_argument("--verificar-onnx", type=int, default=256, help="fotogramas de test para comparar ONNX y PyTorch (0 = no)")
    p.add_argument("--convertir-cmd", default=None,
                   help="plantilla del conversor, p. ej. \"imxconv-pt -i {onnx} -o {salida}\" (solo semilla principal)")
    p.add_argument("--limite-fotogramas", type=int, default=0, help="solo para pruebas rápidas: recorta val y test")
    args = p.parse_args()
    for v in args.variantes:
        definir_variante(v)  # falla pronto si el nombre no es válido
    return args


def main() -> None:
    args = argumentos()
    import torch

    configurar_determinismo()
    fijar_semillas(42)
    run = args.run or Path("resultados") / f"ptq_{datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir(parents=True, exist_ok=True)
    # Si se reanuda o amplía una ejecución con el mismo --run, no se pisa el registro anterior.
    sufijo = "" if not (run / "config.json").exists() else f"_{datetime.now():%Y%m%d_%H%M%S}"
    guardar_json(run / f"config{sufijo}.json", {**vars(args), "variantes_def": {v: definir_variante(v) for v in args.variantes}})
    guardar_json(run / f"entorno{sufijo}.json", entorno())

    # Checkpoint
    huella = sha256(args.checkpoint)
    if args.sha256_checkpoint and huella != args.sha256_checkpoint.lower():
        raise SystemExit(f"SHA-256 del checkpoint {huella} ≠ esperado {args.sha256_checkpoint}")
    modelo_fp32 = ad.construir_modelo(args.checkpoint)

    # Fotogramas
    # Mismas particiones, comprobaciones y submuestreos que entrenar_fp32.py.
    fot_train = ad.listar_fotogramas(args.partitions, args.expr_root, args.images, "entrenamiento")
    fot_val = ad.listar_fotogramas(args.partitions, args.expr_root, args.images, "validacion", args.paso_validacion)
    fot_test = ad.listar_fotogramas(args.partitions, args.expr_root, args.images, "test", 1)
    if args.limite_fotogramas:
        recorte = lambda lst: [lst[i] for i in np.linspace(0, len(lst) - 1, args.limite_fotogramas, dtype=int)]
        fot_val, fot_test = recorte(fot_val), recorte(fot_test)
    resumen_datos = {
        nombre: {"fotogramas": len(lst), "videos": len({f.video for f in lst}),
                 "por_clase": dict(Counter(ad.NOMBRES_CLASES[f.etiqueta] for f in lst))}
        for nombre, lst in (("entrenamiento", fot_train), ("validacion", fot_val), ("test", fot_test))
    }
    guardar_json(run / "datos_resumen.json", resumen_datos)
    print(json.dumps({k: (v["fotogramas"], v["videos"]) for k, v in resumen_datos.items()}), flush=True)

    # FP32: reproducción y referencia
    (run / "fp32").mkdir(exist_ok=True)
    ruta_resumen = run / "resumen_ejecucion.json"
    resumen = json.loads(ruta_resumen.read_text(encoding="utf-8")) if ruta_resumen.exists() else {"ejecuciones": {}}
    if resumen.get("checkpoint_sha256", huella) != huella:
        raise SystemExit("Esta carpeta --run se creó con otro checkpoint: usa una carpeta nueva.")
    resumen["checkpoint_sha256"] = huella
    for nombre, fot in (("val", fot_val), ("test", fot_test)):
        logits = predecir(modelo_fp32, fot, args.device, args.lote_eval, args.workers, canales_ultimo=True)
        guardar_predicciones(run / "fp32" / f"pred_{nombre}.npz", fot, logits)
        m = metricas(np.array([f.etiqueta for f in fot]), logits.argmax(1), ad.NUM_CLASES, ad.NOMBRES_CLASES)
        guardar_json(run / "fp32" / f"metricas_{nombre}.json", m)
        print(f"FP32 {nombre}: F1 macro {m['f1_macro']:.4f} · exactitud {m['exactitud']:.4f} · n={m['n']}", flush=True)
        if nombre == "test":
            logits_test_fp32, m_test_fp32 = logits, m
    if args.limite_fotogramas:
        print("AVISO: --limite-fotogramas activo; se omite la comprobación FP32. Solo sirve para probar la cadena.",
              flush=True)
    else:
        if len(fot_val) != 18262:
            print(f"AVISO: la validación tiene {len(fot_val)} fotogramas (informe: 18.262). "
                  "¿Mismo --paso-validacion que --val-stride en el entrenamiento?", flush=True)
        chequeo = comprobar_fp32(args, fot_test, logits_test_fp32, m_test_fp32)
        guardar_json(run / "fp32" / "comprobacion.json", chequeo)
        print("Comprobación FP32:", json.dumps(chequeo, ensure_ascii=False), flush=True)
        if not chequeo["ok"] and not args.forzar:
            raise SystemExit("El adaptador no reproduce el FP32 del informe. Corrige adaptador_datos.py "
                             "(o usa --forzar sabiendo que la comparación no será válida).")

    # Perfil del IMX500
    tpc, via_tpc = obtener_tpc(args.tpc_version)
    bits_tpc = volcar_tpc(tpc, run / f"tpc_imx500_{args.tpc_version}.json")
    print(f"TPC {args.tpc_version} ({via_tpc}): {bits_tpc}", flush=True)
    resumen.update({"tpc_via": via_tpc, "tpc_bits": bits_tpc})

    for k_semilla, semilla in enumerate(args.semillas_calib):
        calib = ad.muestrear_calibracion(fot_train, args.n_calib, semilla)
        guardar_json(run / f"calib_s{semilla}.json",
                     [{"video": f.video, "frame": f.frame, "ruta": f.ruta} for f in calib])
        entradas = np.stack([ad.uint8_a_entrada(ad.cargar_imagen_uint8(f.ruta)) for f in calib])
        repr_gen = generador_representativo(entradas, args.lote_calib)

        for nombre_var in args.variantes:
            variante = definir_variante(nombre_var)
            clave = f"{nombre_var}_s{semilla}"
            carpeta = run / clave
            carpeta.mkdir(exist_ok=True)
            print(f"\n=== {clave}: {variante['descripcion']} ===", flush=True)
            registro = {"variante": nombre_var, "semilla_calib": semilla, **variante}
            try:
                tpc_variante = tpc
                if variante.get("bits_unica"):
                    tpc_variante, registro["operadores_perfil_propio"] = perfil_precision_unica(tpc, variante["bits_unica"])
                    volcar_tpc(tpc_variante, carpeta / "tpc_precision_unica.json")
                fijar_semillas(semilla)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                qmodelo, info = cuantizar(variante, modelo_fp32, repr_gen, tpc_variante, args)
                registro.update(info)
                if torch.cuda.is_available():
                    registro["gpu_pico_mib_cuantizacion"] = round(torch.cuda.max_memory_allocated() / 2**20)
                registro["bits"] = resumen_bits(qmodelo)
                liberar_memoria()

                ruta_onnx = carpeta / "modelo.onnx"
                hay_onnx = True
                try:
                    exportar_onnx(qmodelo, entradas, ruta_onnx)
                    registro["onnx_bytes"] = ruta_onnx.stat().st_size
                    registro["onnx_sha256"] = sha256(ruta_onnx)
                except Exception as e:
                    if not variante.get("bits_unica"):
                        raise
                    # Precisión única: el resultado es la simulación en PyTorch; el ONNX no hace falta
                    hay_onnx = False
                    registro["onnx_error"] = f"{type(e).__name__}: {e}"
                    print(f"AVISO en {clave}: sin ONNX ({registro['onnx_error'][:200]})", flush=True)

                liberar_memoria()   # la exportación también deja objetos grandes
                lote_q = args.lote_eval_cuantizado or args.lote_eval
                registro["lote_eval_cuantizado"] = lote_q
                for nombre, fot in (("val", fot_val), ("test", fot_test)):
                    # Tiempo y pico de memoria de GPU de la evaluación (no cambian los resultados)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_eval = time.perf_counter()
                    logits = predecir(qmodelo, fot, args.device, lote_q, args.workers)
                    registro[f"segundos_eval_{nombre}"] = round(time.perf_counter() - t_eval, 1)
                    if torch.cuda.is_available():
                        registro[f"gpu_pico_mib_eval_{nombre}"] = round(torch.cuda.max_memory_allocated() / 2**20)
                    guardar_predicciones(carpeta / f"pred_{nombre}.npz", fot, logits)
                    y = np.array([f.etiqueta for f in fot])
                    m = metricas(y, logits.argmax(1), ad.NUM_CLASES, ad.NOMBRES_CLASES)
                    guardar_json(carpeta / f"metricas_{nombre}.json", m)
                    registro[f"f1_{nombre}"] = m["f1_macro"]
                    if nombre == "test":
                        registro["vs_fp32_test"] = comparar_predicciones(y, logits_test_fp32.argmax(1), logits.argmax(1))
                        if args.verificar_onnx and hay_onnx:
                            t_ort = time.perf_counter()
                            registro["onnx_vs_torch"] = verificar_onnx(ruta_onnx, fot, logits, args.verificar_onnx)
                            registro["onnx_vs_torch"]["segundos"] = round(time.perf_counter() - t_ort, 1)
                    print(f"{clave} {nombre}: F1 macro {m['f1_macro']:.4f} · exactitud {m['exactitud']:.4f}", flush=True)

                if args.convertir_cmd and k_semilla == 0 and hay_onnx:
                    registro["conversor"] = convertir(args.convertir_cmd, ruta_onnx, carpeta)
                registro["estado"] = "ok"
            except Exception as e:  # una variante fallida no detiene el resto
                registro["estado"] = "error"
                registro["error"] = f"{type(e).__name__}: {e}"
                (carpeta / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"ERROR en {clave}: {registro['error']}", flush=True)
            finally:
                guardar_json(carpeta / "info_cuantizacion.json", registro)
                resumen["ejecuciones"][clave] = {k: v for k, v in registro.items() if k != "bits"} | {
                    "bytes_pesos_teoricos": registro.get("bits", {}).get("bytes_pesos_teoricos")}
                guardar_json(run / "resumen_ejecucion.json", resumen)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print(f"\nTerminado. Resultados en {run}", flush=True)


if __name__ == "__main__":
    main()
