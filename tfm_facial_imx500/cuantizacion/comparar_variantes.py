#!/usr/bin/env python3
"""Compara FP32 con las variantes cuantizadas que genera cuantizar_variantes.py.

Para la validación propia y el test, y para cada ejecución (variante × semilla de calibración):
  - F1 macro, exactitud y F1 por clase.
  - ΔF1 macro emparejado frente a FP32 (mismos fotogramas) con IC del 95 % por
    bootstrap de vídeos de origen (los fotogramas de un vídeo no son independientes).
  - Concordancia top-1 con FP32 y cambios de acierto en ambos sentidos.
  - Memoria teórica de pesos, anchos de bit y tamaño del ONNX.
  - Memoria del informe del conversor, si se aporta en un CSV.

La variante candidata para el sensor se elige con la VALIDACIÓN, nunca con el test.

Salida: comparacion_<split>.csv, comparacion_<split>_agregada.csv,
f1_por_clase_<split>.csv, comparacion.md y delta_f1_test.png/.pdf.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import adaptador_datos as ad
from metricas_ptq import bootstrap_delta_f1, comparar_predicciones, metricas

COLOR_W8 = "#257de0"     # categórico 1 (azul): todos los pesos a 8 bits
COLOR_MIXTA = "#00b894"  # categórico 3 (aguamarina): precisión mixta de pesos
TINTA = "#191919"
ORDEN = ["ptq_mse", "ptq_minmax", "ptq_kl", "gptq", "mp_w75", "mp_w50", "mp_w50_gptq"]
TINTA_SECUNDARIA = "#666666"
REJILLA = "#e5e5e5"


def cargar_pred(ruta: Path) -> dict:
    with np.load(ruta, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def fmt(x, dec=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{dec}f}"


def leer_memoria_conversor(ruta: Path | None) -> dict:
    """CSV con columnas ejecucion,memoria_mb,porcentaje (copiadas del informe del conversor)."""
    if ruta is None or not ruta.exists():
        return {}
    with open(ruta, newline="", encoding="utf-8") as f:
        return {fila["ejecucion"]: fila for fila in csv.DictReader(f)}


def resumen_bits(info: dict) -> tuple[str, str]:
    bits = info.get("bits", {})
    pesos = ", ".join(f"{b} b: {n / 1e6:.2f} M" for b, n in bits.get("parametros_por_bits", {}).items())
    act = ", ".join(f"{b} b: {n}" for b, n in bits.get("activaciones_por_bits", {}).items())
    return pesos, act


def evaluar_split(run: Path, split: str, n_boot: int, memoria: dict) -> tuple[list, dict]:
    ref = cargar_pred(run / "fp32" / f"pred_{split}.npz")
    y, p_ref = ref["etiqueta"].astype(np.int64), ref["pred"].astype(np.int64)
    grupos = ref["grupo"] if "grupo" in ref else np.array([ad.video_origen(str(v)) for v in ref["video"]])
    m_ref = metricas(y, p_ref, ad.NUM_CLASES, ad.NOMBRES_CLASES)

    filas = []
    n_param_total = None
    for carpeta in sorted(p for p in run.iterdir() if p.is_dir() and (p / "info_cuantizacion.json").exists()):
        info = json.loads((carpeta / "info_cuantizacion.json").read_text(encoding="utf-8"))
        ruta_pred = carpeta / f"pred_{split}.npz"
        if info.get("estado") != "ok" or not ruta_pred.exists():
            filas.append({"ejecucion": carpeta.name, "variante": info.get("variante"),
                          "semilla": info.get("semilla_calib"), "estado": info.get("estado", "incompleta"),
                          "error": info.get("error", "")})
            continue
        var = cargar_pred(ruta_pred)
        if not (np.array_equal(var["video"], ref["video"]) and np.array_equal(var["frame"], ref["frame"])):
            raise SystemExit(f"{carpeta.name}: los fotogramas de {split} no coinciden con los de FP32.")
        p_var = var["pred"].astype(np.int64)
        m = metricas(y, p_var, ad.NUM_CLASES, ad.NOMBRES_CLASES)
        bs = bootstrap_delta_f1(y, p_ref, p_var, grupos, ad.NUM_CLASES, n_boot=n_boot)
        comp = comparar_predicciones(y, p_ref, p_var)
        bits = info.get("bits", {})
        if n_param_total is None and bits:
            n_param_total = sum(bits.get("parametros_por_bits", {}).values()) + bits.get("parametros_no_cuantizados", 0)
        pesos_txt, act_txt = resumen_bits(info)
        mem = memoria.get(carpeta.name, {})
        fila = {
            "ejecucion": carpeta.name, "variante": info["variante"], "semilla": info["semilla_calib"],
            "estado": "ok", "metodo": info.get("metodo"), "mp": info.get("mp"),
            "descripcion": info.get("descripcion"),
            "f1_macro": m["f1_macro"], "exactitud": m["exactitud"],
            "delta_f1": bs["delta_f1_macro"], "ic95_inf": bs["ic95_inf"], "ic95_sup": bs["ic95_sup"],
            "concordancia": comp["concordancia"], "fp32_bien_var_mal": comp["ref_bien_var_mal"],
            "fp32_mal_var_bien": comp["ref_mal_var_bien"],
            "bytes_pesos_teoricos": bits.get("bytes_pesos_teoricos"),
            "parametros_por_bits": pesos_txt, "activaciones_por_bits": act_txt,
            "onnx_bytes": info.get("onnx_bytes"),
            "onnx_vs_torch_concordancia": (info.get("onnx_vs_torch") or {}).get("concordancia_pred"),
            "memoria_conversor_mb": mem.get("memoria_mb"), "memoria_conversor_pct": mem.get("porcentaje"),
            "segundos_cuantizacion": info.get("segundos_cuantizacion"),
        }
        for clase, d in m["por_clase"].items():
            fila[f"f1_{clase}"] = d["f1"]
        filas.append(fila)

    fp32 = {"f1_macro": m_ref["f1_macro"], "exactitud": m_ref["exactitud"], "n": m_ref["n"],
            "n_grupos": len(np.unique(grupos)),
            "bytes_pesos_fp32": 4 * n_param_total if n_param_total else None,
            "por_clase": {c: d["f1"] for c, d in m_ref["por_clase"].items()}}
    return filas, fp32


def ordenar_variantes(nombres) -> list:
    unicos = list(dict.fromkeys(nombres))
    return sorted(unicos, key=lambda v: (ORDEN.index(v) if v in ORDEN else len(ORDEN), v))


def agregar(filas: list) -> list:
    ok = [f for f in filas if f["estado"] == "ok"]
    variantes = ordenar_variantes(f["variante"] for f in ok)
    salida = []
    for v in variantes:
        grupo = sorted((f for f in ok if f["variante"] == v), key=lambda f: f["semilla"])
        def media(c):
            vals = [f[c] for f in grupo if f.get(c) is not None]
            return float(np.mean(vals)) if vals else None
        def dt(c):
            vals = [f[c] for f in grupo if f.get(c) is not None]
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        principal = grupo[0]
        salida.append({
            "variante": v, "descripcion": principal["descripcion"], "metodo": principal["metodo"],
            "mp": principal["mp"], "n_semillas": len(grupo),
            "f1_media": media("f1_macro"), "f1_dt": dt("f1_macro"),
            "delta_media": media("delta_f1"), "delta_dt": dt("delta_f1"),
            "ic95_semilla_principal": f"[{principal['ic95_inf']:+.4f}, {principal['ic95_sup']:+.4f}]",
            "concordancia_media": media("concordancia"),
            "bytes_pesos_media": media("bytes_pesos_teoricos"),
            "parametros_por_bits_principal": principal["parametros_por_bits"],
            "activaciones_por_bits_principal": principal["activaciones_por_bits"],
            "memoria_conversor_mb_principal": principal["memoria_conversor_mb"],
        })
    return salida


def escribir_csv(ruta: Path, filas: list) -> None:
    if not filas:
        return
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)


def figura_delta(filas: list, fp32: dict, ruta_base: Path) -> None:
    """Gráfico de intervalos: ΔF1 macro (test) por ejecución, con su IC del 95 % por bootstrap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D

    ok = [f for f in filas if f["estado"] == "ok"]
    if not ok:
        return
    variantes = ordenar_variantes(f["variante"] for f in ok)
    alto = 0.55 * len(variantes) + 1.6
    fig, ax = plt.subplots(figsize=(7.2, alto), dpi=200)
    etiquetas = []
    for i, v in enumerate(variantes):
        grupo = sorted((f for f in ok if f["variante"] == v), key=lambda f: f["semilla"])
        mb = np.mean([f["bytes_pesos_teoricos"] for f in grupo]) / 1e6
        etiquetas.append(f"{v}  ·  {mb:.2f} MB".replace(".", ","))
        color = COLOR_MIXTA if grupo[0]["mp"] else COLOR_W8
        marcador = "s" if grupo[0]["metodo"] == "gptq" else "o"
        desplazamientos = np.linspace(-0.18, 0.18, len(grupo)) if len(grupo) > 1 else [0.0]
        for f, d in zip(grupo, desplazamientos):
            yy = i + d
            ax.plot([f["ic95_inf"], f["ic95_sup"]], [yy, yy], color=color, lw=1.5, solid_capstyle="round", zorder=2)
            ax.plot(f["delta_f1"], yy, marker=marcador, ms=7, color=color, mec="white", mew=1.5, zorder=3)
    ax.axvline(0, color=TINTA_SECUNDARIA, lw=1, zorder=1)
    ax.set_yticks(range(len(variantes)), etiquetas, color=TINTA, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("ΔF1 macro frente a FP32 (test), IC 95 % por bootstrap de vídeos", color=TINTA, fontsize=9)
    ax.tick_params(axis="x", colors=TINTA_SECUNDARIA, labelsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.3f}".replace(".", ",").replace("+0,000", "0")))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=REJILLA, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color(REJILLA)
    ax.set_title(f"F1 macro FP32 = {fp32['f1_macro']:.4f}".replace(".", ",") +
                 "  ·  cada marca es una semilla de calibración", color=TINTA_SECUNDARIA, fontsize=8, loc="left")
    leyenda = [
        Line2D([], [], color=COLOR_W8, marker="o", lw=1.5, ms=7, mec="white", label="Pesos a 8 bits · PTQ"),
        Line2D([], [], color=COLOR_W8, marker="s", lw=1.5, ms=7, mec="white", label="Pesos a 8 bits · GPTQ"),
        Line2D([], [], color=COLOR_MIXTA, marker="o", lw=1.5, ms=7, mec="white", label="Precisión mixta · PTQ"),
        Line2D([], [], color=COLOR_MIXTA, marker="s", lw=1.5, ms=7, mec="white", label="Precisión mixta · GPTQ"),
    ]
    ax.legend(handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, -0.14 if len(variantes) > 3 else -0.3),
              ncol=2, frameon=False, fontsize=8, labelcolor=TINTA)
    fig.tight_layout()
    fig.savefig(ruta_base.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(ruta_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def tabla_md(agregada: list, fp32: dict, split: str) -> str:
    lineas = [
        f"### {'Validación propia' if split == 'val' else 'Test del TFM'} "
        f"(n = {fp32['n']:,} fotogramas".replace(",", ".") + f", {fp32['n_grupos']} vídeos de origen)",
        "",
        f"FP32: F1 macro {fmt(fp32['f1_macro'])} · exactitud {fmt(fp32['exactitud'])}",
        "",
        "| Variante | Semillas | F1 macro (media ± DT) | ΔF1 (media ± DT) | IC 95 % ΔF1 (semilla principal) "
        "| Concordancia con FP32 | Pesos teóricos (MB) | Bits de pesos (principal) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in agregada:
        mb = a["bytes_pesos_media"] / 1e6 if a["bytes_pesos_media"] else None
        lineas.append(
            f"| {a['variante']} | {a['n_semillas']} | {fmt(a['f1_media'])} ± {fmt(a['f1_dt'])} "
            f"| {fmt(a['delta_media'])} ± {fmt(a['delta_dt'])} | {a['ic95_semilla_principal']} "
            f"| {fmt(a['concordancia_media'] * 100 if a['concordancia_media'] is not None else None, 2)} % "
            f"| {fmt(mb, 3)} | {a['parametros_por_bits_principal']} |")
    return "\n".join(lineas)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, type=Path, help="carpeta creada por cuantizar_variantes.py")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--memoria-conversor", type=Path, default=None,
                   help="CSV ejecucion,memoria_mb,porcentaje con los datos del informe del conversor")
    args = p.parse_args()

    memoria = leer_memoria_conversor(args.memoria_conversor)
    partes_md = ["# Comparación FP32 frente a variantes cuantizadas", ""]
    agregadas = {}
    for split in ("val", "test"):
        if not (args.run / "fp32" / f"pred_{split}.npz").exists():
            continue
        filas, fp32 = evaluar_split(args.run, split, args.n_boot, memoria)
        agregada = agregar(filas)
        agregadas[split] = agregada
        escribir_csv(args.run / f"comparacion_{split}.csv", filas)
        escribir_csv(args.run / f"comparacion_{split}_agregada.csv", agregada)
        por_clase = [{"modelo": "fp32", **fp32["por_clase"]}] + [
            {"modelo": f["ejecucion"], **{c: f[f"f1_{c}"] for c in ad.NOMBRES_CLASES}}
            for f in filas if f["estado"] == "ok"]
        escribir_csv(args.run / f"f1_por_clase_{split}.csv", por_clase)
        partes_md += [tabla_md(agregada, fp32, split), ""]
        fallidas = [f for f in filas if f["estado"] != "ok"]
        if fallidas:
            partes_md += ["Ejecuciones no completadas: " +
                          "; ".join(f"{f['ejecucion']} ({f['estado']}: {f.get('error', '')})" for f in fallidas), ""]
        if split == "test":
            figura_delta(filas, fp32, args.run / "delta_f1_test")

    if "val" in agregadas and agregadas["val"]:
        candidata = max(agregadas["val"], key=lambda a: a["f1_media"])
        base = next((a for a in agregadas["val"] if a["variante"] == "ptq_mse"), None)
        texto = (f"Variante con mayor F1 macro medio en VALIDACIÓN: **{candidata['variante']}** "
                 f"({fmt(candidata['f1_media'])} ± {fmt(candidata['f1_dt'])}).")
        if base and candidata["variante"] != "ptq_mse":
            ventaja = candidata["f1_media"] - base["f1_media"]
            ruido = max(candidata["f1_dt"] or 0, base["f1_dt"] or 0)
            texto += (f" Ventaja sobre ptq_mse: {ventaja:+.4f}; DT entre semillas: {ruido:.4f}. "
                      + ("La ventaja supera la variabilidad de la calibración."
                         if ventaja > ruido else "La ventaja no supera la variabilidad de la calibración."))
        partes_md += ["## Selección para el sensor (con validación, no con test)", "", texto, ""]

    (args.run / "comparacion.md").write_text("\n".join(partes_md), encoding="utf-8")
    print("\n".join(partes_md))


if __name__ == "__main__":
    main()
