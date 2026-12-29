"""Comprueba las variantes de precisión única (ptq_w<bits>, perfil propio de MCT) de una carpeta de PTQ.

Para cada ptq_w<N>_s<calibración> de la carpeta:
  - todos los pesos cuantizados están a N bits, y las activaciones, como en el control ptq_mse (a 8 bits en
    MobileNetV2 y EfficientFace; en DDAMFN, MCT deja además unas 60 a 16 bits);
  - los pesos cuantizados tienen como máximo 2^N valores distintos por canal (los valores, no lo que declara MCT);
  - se cuantizan las mismas capas y el mismo número de parámetros que en el control ptq_mse;
  - ptq_w8 da exactamente los mismos logits que ptq_mse: el perfil propio solo cambia el ancho de bit;
  - los logits cambian respecto a ptq_mse cuando N < 8.
Informa además (sin exigir nada) de la exportación a ONNX, de la concordancia ONNX-PyTorch y del conversor.
Los F1 de una prueba con --limite-fotogramas no son resultados.

Uso: python comprobar_bits.py resultados/ptq/prueba_bits_efficientface_s42
Código de salida: 0 si todas las comprobaciones pasan; 1 si alguna falla o no se puede hacer.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def leer(carpeta):
    info = json.loads((carpeta / "info_cuantizacion.json").read_text(encoding="utf-8"))
    ruta = carpeta / "pred_test.npz"
    logits = np.load(ruta)["logits"] if ruta.exists() else None
    return info, logits


def capas(info):
    return [(c["capa"], c["atributo"], c["n_parametros"]) for c in info["bits"]["capas"]]


def comprobar(bits, info, logits, control):
    """Lista de (comprobación, True | False | None, detalle). None: no se ha podido comprobar."""
    if info.get("estado") != "ok":
        return [("termina sin errores", False, info.get("error", "sin estado")[:300])]
    b = info["bits"]
    niveles = [c.get("niveles_max_canal") for c in b["capas"]]
    maximo = None if not niveles or None in niveles else max(niveles)
    filas = [
        (f"pesos a {bits} bits", set(b["parametros_por_bits"]) == {str(bits)}, b["parametros_por_bits"]),
        (f"como máximo {2 ** bits} niveles por canal", None if maximo is None else maximo <= 2 ** bits,
         "no se han podido contar" if maximo is None else f"máximo medido: {maximo}"),
    ]
    if control is None:
        return filas + [("comparación con ptq_mse", None, "falta el control ptq_mse en la carpeta")]
    info_c, logits_c = control
    act, act_c = b["activaciones_por_bits"], info_c["bits"]["activaciones_por_bits"]
    filas.append(("mismas activaciones que ptq_mse", act == act_c, f"{act}; control, {act_c}"))
    filas.append(("mismas capas que ptq_mse", capas(info) == capas(info_c),
                  f"{len(capas(info))} capas; control, {len(capas(info_c))}"))
    dif = float(np.abs(logits - logits_c).max())
    iguales = float(np.mean(logits.argmax(1) == logits_c.argmax(1)))
    detalle = f"diferencia máxima {dif:.3g}; misma predicción en el {100 * iguales:.1f} %"
    if bits == 8:
        filas.append(("logits idénticos a ptq_mse", dif == 0.0, detalle))
    else:
        filas.append(("logits distintos de ptq_mse", dif > 0.0, detalle))
    return filas


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    variantes = []
    for c in run.iterdir():
        m = re.fullmatch(r"ptq_w([2-8])_s(\d+)", c.name)
        if m and (c / "info_cuantizacion.json").exists():
            variantes.append((int(m.group(2)), -int(m.group(1)), c))
    if not variantes:
        raise SystemExit(f"No hay variantes ptq_w<bits> terminadas en {run}")
    todo_ok = True
    print(f"\n=== Comprobación del perfil propio: {run} ===")
    for semilla, menos_bits, carpeta in sorted(variantes):
        ruta_c = run / f"ptq_mse_s{semilla}"
        control = None
        if (ruta_c / "info_cuantizacion.json").exists():
            control = leer(ruta_c)
            if control[0].get("estado") != "ok":
                control = None
        info, logits = leer(carpeta)
        print(f"\n{carpeta.name}")
        for nombre, ok, detalle in comprobar(-menos_bits, info, logits, control):
            todo_ok &= ok is True
            print(f"  [{'OK' if ok else 'SIN DATO' if ok is None else 'FALLO'}] {nombre}: {detalle}")
        if info.get("estado") == "ok":
            onnx = info.get("onnx_vs_torch")
            conv = info.get("conversor")
            print("  ONNX: " + (f"error ({info['onnx_error'][:200]})" if "onnx_error" in info else "exportado")
                  + (f"; concordancia con PyTorch {100 * onnx['concordancia_pred']:.1f} %" if onnx else ""))
            print("  Conversor: " + ("no ejecutado" if not conv else
                                     f"código {conv['codigo_salida']} (ver {carpeta.name}/conversor.log)"))
            print(f"  Pesos: {info['bits']['bytes_pesos_teoricos']:,.0f} bytes teóricos · MCT "
                  f"{info['segundos_cuantizacion']:.0f} s · F1 val {info['f1_val']:.4f} · test {info['f1_test']:.4f}")
    print("\nTODO CORRECTO" if todo_ok else "\nHAY COMPROBACIONES SIN PASAR")
    sys.exit(0 if todo_ok else 1)


if __name__ == "__main__":
    main()
