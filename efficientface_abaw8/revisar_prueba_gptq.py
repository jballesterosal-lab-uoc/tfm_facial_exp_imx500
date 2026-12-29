"""Decide si un lote de GPTQ cabe en la GPU y estima el tiempo de la fase gptq de lanzar_mixta.sh (29/12/2026).

Código de salida: 0, cabe; 10, no cabe (falta de memoria de GPU o pico por encima del límite); 1, otro fallo.
La estimación suma, para cada variante, el tiempo medido de la misma variante sin GPTQ y 10 épocas más el hessiano de
la prueba. Es una estimación, no un resultado.
"""
import argparse
import json
import re
import sys
from pathlib import Path

EPOCAS = 10
BASES = {"gptq": "ptq_mse", "mp_w50_gptq": "mp_w50", "mp_w75_gptq": "mp_w50", "mp_w375_gptq": "mp_w375"}
# mp_w75 calculó la sensibilidad, que ya está guardada: su tiempo no sirve de base


def leer(carpeta: Path) -> dict:
    return json.loads((carpeta / "info_cuantizacion.json").read_text(encoding="utf-8"))


def segundos_por_epoca(registro: str) -> float | None:
    """Duración de la época única de la prueba, según la barra de progreso de MCT."""
    t = re.findall(r"GPTQ optimization: 100%[^\[]*\[(?:(\d+):)?(\d+):(\d+)<", registro)
    if not t:
        return None
    h, m, s = t[-1]
    return int(h or 0) * 3600 + int(m) * 60 + int(s)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prueba", type=Path)
    p.add_argument("completa", type=Path, help="carpeta con las variantes sin GPTQ ya terminadas")
    p.add_argument("--gpu-max", type=int, required=True, help="pico admisible, en MiB")
    p.add_argument("--horas-max", type=float, required=True)
    p.add_argument("--salida", type=Path, required=True)
    a = p.parse_args()
    try:
        info = leer(a.prueba / "gptq_s42")
    except (OSError, ValueError):
        print(f"No hay resultado en {a.prueba}: el proceso se cortó (¿falta de RAM?). Mira su ejecucion.log y memoria_*.log")
        return 1
    lote = info.get("gptq_lote", a.prueba.name.removeprefix("lote"))
    if info.get("estado") != "ok":
        error = str(info.get("error", ""))
        sin_memoria = "out of memory" in error.lower()
        print(f"Lote {lote}: {'sin memoria de GPU' if sin_memoria else error[:300]}")
        return 10 if sin_memoria else 1
    pico = info.get("gpu_pico_mib_cuantizacion")
    if pico is None:
        print("La prueba no registró el pico de memoria de la GPU")
        return 1
    if pico > a.gpu_max:
        print(f"Lote {lote}: pico de {pico} MiB, por encima de {a.gpu_max}: se prueba uno menor")
        return 10
    registro = (a.prueba / "ejecucion.log").read_text(encoding="utf-8", errors="replace")
    epoca = segundos_por_epoca(registro)
    lineas = [f"Lote {lote}: cabe, con un pico de {pico} MiB en la GPU"]
    base_mct = leer(a.completa / "ptq_mse_s42")["segundos_cuantizacion"]
    otros = max(info["segundos_cuantizacion"] - base_mct - (epoca or 0), 0)   # hessiano y preparación de GPTQ
    if epoca is None:
        lineas.append("No se ha podido leer la duración de la época en ejecucion.log: sin estimación")
    else:
        total = 0.0
        for v, base in BASES.items():
            b = leer(a.completa / f"{base}_s42")
            s = (b["segundos_cuantizacion"] + b["segundos_eval_val"] + b["segundos_eval_test"]
                 + (b.get("conversor") or {}).get("segundos", 0) + EPOCAS * epoca + otros)
            total += s
            lineas.append(f"  {v}: unas {s / 3600:.1f} h (acumulado, {total / 3600:.1f} h)")
        lineas.append(f"Época de GPTQ: {epoca} s; hessiano y preparación: {otros:.0f} s. No incluye la evaluación FP32 "
                      "previa de cada variante (unos minutos)")
        if total / 3600 > a.horas_max:
            lineas.append(f"AVISO: supera el tope de {a.horas_max:g} h; las últimas variantes no llegarían a empezar")
    texto = "\n".join(lineas)
    print(texto)
    a.salida.write_text(texto + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
