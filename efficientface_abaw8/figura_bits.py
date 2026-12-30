"""Figura y tablas del barrido de bits: F1 macro y memoria en el IMX500 frente a los bits medios por peso.

Estudio añadido el 17/12/2026 a petición del tutor, descriptivo: semilla 42, calibración 42, época 10. Lee las
carpetas <modelo>_s42_e10 de la PTQ y no cuantiza ni evalúa nada. Curvas:
  precisión única   ptq_mse (8 bits) y ptq_w<N> (perfil propio)
  precisión mixta   mp_w<fracción>; su punto de 8 bits es también ptq_mse
  mixta con GPTQ    gptq (8 bits) y mp_w<fracción>_gptq
ptq_minmax y ptq_kl no entran: cambian los umbrales, no los bits.
- Eje X: bits medios reales por peso (parámetros por ancho de info_cuantizacion.json), no el objetivo pedido.
- ΔF1 = F1(variante) − F1(FP32) con los mismos fotogramas; IC 95 % por bootstrap de vídeos de origen, con la función
  de comparar_variantes_pareado.py (10.000 réplicas, semilla 42), sin corregir por el número de comparaciones.
- Memoria: «Memory Usage» del informe del conversor (sus MB son MiB). Una variante sin informe no se ha podido
  convertir: es una simulación en el PC, no desplegable (marcador hueco).
Las variantes que falten se omiten en la figura y salen como pendientes en las tablas: al completar el barrido, basta repetirlo.

Uso (desde efficientface_abaw8):
    python figura_bits.py [--output resultados/barrido_bits]
Genera en la carpeta de salida: barrido_bits.pdf y .png, barrido_bits.csv, tablas_barrido_bits.md y .tex.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from comparar_variantes_pareado import comparar

HERE = Path(__file__).resolve().parent
MODELOS = (("MobileNetV2", HERE / "resultados/ptq/mobilenetv2_s42_e10"),
           ("EfficientFace", HERE / "resultados/ptq/efficientface_s42_e10"),
           ("DDAMFN (AffectNet-8)", HERE.parent / "ddamfn_abaw8/resultados/ptq/ddamfn_affectnet8_s42_e10"))
LIMITE_B = 8_388_480          # total de memoria según el desglose de imx500-package («L2 Memory Details»)
CURVAS = {"unica": "Precisión única", "mixta": "Precisión mixta", "gptq": "Precisión mixta con GPTQ"}
# Colores distintos de los de las arquitecturas en el resto del capítulo (azul, naranja y verde azulado)
CORTO = {"unica": "Única", "mixta": "Mixta", "gptq": "Mixta con GPTQ"}      # para la tabla de LaTeX
# (color, marcador, desplazamiento en el eje X para que no se tapen los puntos que coinciden)
ESTILO = {"unica": ("#6a4ce2", "o", -0.15), "mixta": ("#ec4647", "s", 0.0), "gptq": ("#f2a600", "^", 0.15)}
GRID, NEUTRO, W = "#e6e6e6", "#666666", 6.5
NOMINALES = {"unica": (8, 7, 6, 5, 4, 3, 2), "mixta": (7, 6, 5, 4, 3), "gptq": (8, 6, 4, 3)}


def clasificar(nombre):
    """(curva, bits pedidos) de una variante, o None si no es del barrido."""
    if nombre in ("ptq_mse", "gptq"):
        return ("unica" if nombre == "ptq_mse" else "gptq"), 8
    m = re.fullmatch(r"ptq_w(\d)", nombre)
    if m:
        return "unica", int(m.group(1))
    m = re.fullmatch(r"mp_w(\d{2,3})(_gptq)?", nombre)
    if m:
        bits = 8 * int(m.group(1)) / 10 ** len(m.group(1))
        return ("gptq" if m.group(2) else "mixta"), int(bits) if bits == int(bits) else bits
    return None


def memoria_mib(carpeta):
    informes = list((carpeta / "conversor").glob("*MemoryReport.json"))
    if not informes:
        return None
    r = json.loads(informes[0].read_text(encoding="utf-8"))["Memory Report"]
    if not r["Fit In Chip"]:
        return None
    valor, unidad = re.fullmatch(r"([\d.]+)\s*(KB|MB)", r["Memory Usage"]).groups()
    return float(valor) / (1024 if unidad == "KB" else 1)


def uso_pct(carpeta):
    """Porcentaje entero de memoria que indica el informe del conversor (redondea hacia arriba)."""
    informes = list((carpeta / "conversor").glob("*MemoryReport.json"))
    if not informes:
        return None
    return int(json.loads(informes[0].read_text(encoding="utf-8"))["Memory Report"]["Memory Utilization"].rstrip("%"))


def leer():
    filas = []
    for modelo, run in MODELOS:
        res = {p: comparar(run, p, "ptq_mse", 42, 10_000, 42) for p in ("val", "test")}
        for v, t in res["test"]["variantes"].items():
            clase = clasificar(v)
            info = json.loads((run / f"{v}_s42" / "info_cuantizacion.json").read_text(encoding="utf-8"))
            if clase is None or info.get("estado") != "ok":
                continue
            por_bits = {int(b): n for b, n in info["bits"]["parametros_por_bits"].items()}
            val = res["val"]["variantes"][v]
            filas.append({
                "modelo": modelo, "curva": clase[0], "bits_pedidos": clase[1], "variante": v,
                "bits_reales": sum(b * n for b, n in por_bits.items()) / sum(por_bits.values()),
                "f1_fp32_test": res["test"]["f1_fp32"], "f1_test": t["f1"], "delta_test": t["delta_fp32"],
                "ic_inf_test": t["ic95_delta_fp32"][0], "ic_sup_test": t["ic95_delta_fp32"][1],
                "exactitud_test": t["exactitud"], "concordancia_fp32_test": t["concordancia_fp32"],
                "f1_fp32_val": res["val"]["f1_fp32"], "f1_val": val["f1"], "delta_val": val["delta_fp32"],
                "ic_inf_val": val["ic95_delta_fp32"][0], "ic_sup_val": val["ic95_delta_fp32"][1],
                "memoria_mib": memoria_mib(run / f"{v}_s42"), "uso_pct": uso_pct(run / f"{v}_s42")})
    orden = {c: i for i, c in enumerate(CURVAS)}
    return sorted(filas, key=lambda f: ([m for m, _ in MODELOS].index(f["modelo"]), orden[f["curva"]], -f["bits_pedidos"]))


def num(x, d=4, signo=False):
    if round(x, d) == 0:
        x, signo = 0.0, False       # sin signo cuando redondea a cero
    return (f"{x:+.{d}f}" if signo else f"{x:.{d}f}").replace(".", ",").replace("-", "−")


def excluye_cero(f):
    return f["ic_inf_test"] > 0 or f["ic_sup_test"] < 0


# ---------------------------------------------------------------- Figura
def figura(filas, salida):
    for f in Path("/usr/share/texmf/fonts/opentype/public/lm").glob("lmroman10-*.otf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": ["Latin Modern Roman", "DejaVu Serif"], "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": NEUTRO,
        "axes.labelcolor": "#191919", "xtick.color": NEUTRO, "ytick.color": NEUTRO, "text.color": "#191919",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 3})
    fig, ejes = plt.subplots(2, 3, figsize=(W, 4.9), sharex=True, sharey="row", height_ratios=(1.75, 1))
    for (modelo, _), (arriba, abajo) in zip(MODELOS, ejes.T):
        propias = [f for f in filas if f["modelo"] == modelo]
        ocho = next(f for f in propias if f["variante"] == "ptq_mse")
        for curva, (color, marca, dx) in ESTILO.items():
            puntos = sorted((f for f in propias if f["curva"] == curva), key=lambda f: f["bits_reales"])
            linea = puntos + ([ocho] if curva == "mixta" and puntos else [])   # 8 bits: el mismo modelo que la única
            for ax, campo in ((arriba, "delta_test"), (abajo, "memoria_mib")):
                con_dato = [f for f in linea if f[campo] is not None]
                if len(con_dato) >= 3:      # con uno o dos puntos no se dibuja una curva
                    ax.plot([f["bits_reales"] + dx for f in con_dato], [f[campo] for f in con_dato], color=color,
                            linewidth=1.4, solid_capstyle="round", zorder=3)
                for f in puntos:
                    if f[campo] is None:
                        continue
                    x = f["bits_reales"] + dx
                    if ax is arriba:
                        ax.plot([x, x], [f["ic_inf_test"], f["ic_sup_test"]], color=color, linewidth=1.0, alpha=0.55, zorder=2)
                    desplegable = f["memoria_mib"] is not None
                    ax.plot(x, f[campo], marca, markersize=5.6, zorder=4, color=color if desplegable else "white",
                            markeredgecolor="white" if desplegable else color, markeredgewidth=0.8 if desplegable else 1.2)
        arriba.axhline(0, color="#999999", linewidth=0.8, zorder=1)
        arriba.set_title(f"{modelo}\nF1 macro FP32: {num(ocho['f1_fp32_test'])}", loc="left", linespacing=1.35)
        if not any(f["curva"] == "mixta" for f in propias):
            arriba.text(0.97, 0.04, "Precisión mixta: en cálculo", transform=arriba.transAxes, ha="right", fontsize=7, color=NEUTRO)
        abajo.axhline(LIMITE_B / 2**20, color=NEUTRO, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        abajo.set_xlabel("Bits medios por peso")
        abajo.set_xticks(range(2, 9))
        abajo.set_xlim(1.6, 8.4)
        for ax in (arriba, abajo):
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=2.5, width=0.6)
    ejes[0, 0].set_ylabel("ΔF1 macro frente a FP32 (prueba)")
    ejes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v, 2)))
    ejes[1, 0].set_ylabel("Memoria (MiB)")
    ejes[1, 0].set_ylim(0, 9.6)
    ejes[1, 0].set_yticks([0, 2, 4, 6, 8])
    ejes[1, 0].text(1.7, 8.3, f"Límite: {LIMITE_B:,} B".replace(",", "."), fontsize=7, color=NEUTRO)
    marcas = [Line2D([], [], color=c, marker=m, markersize=5.6, markeredgecolor="white", linewidth=1.4, label=CURVAS[k])
              for k, (c, m, _) in ESTILO.items()]
    marcas += [Line2D([], [], color=NEUTRO, marker="o", markerfacecolor="white", markersize=5.6, markeredgewidth=1.2,
                      linestyle="none", label="No desplegable (solo simulación)"),
               Line2D([], [], color=NEUTRO, marker="|", markersize=9, linestyle="none", label="IC 95 % por vídeos")]
    fig.legend(handles=marcas, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.53, -0.005), columnspacing=1.6)
    fig.align_ylabels(ejes[:, 0])
    fig.tight_layout(rect=(0, 0.085, 1, 1), w_pad=1.0, h_pad=0.8)
    fig.savefig(salida / "barrido_bits.pdf")
    fig.savefig(salida / "barrido_bits.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- Tablas
def tablas(filas, salida):
    with open(salida / "barrido_bits.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    por = {(f["modelo"], f["curva"], f["bits_pedidos"]): f for f in filas}
    fp32 = {f["modelo"]: f["f1_fp32_test"] for f in filas}
    nombres = [m for m, _ in MODELOS]

    md = ["# Barrido de bits (semilla 42, calibración 42, prueba completa)", "",
          "ΔF1 macro frente a FP32 [IC 95 % por bootstrap de vídeos de origen, 10.000 réplicas, sin corregir por el número "
          "de comparaciones]. En negrita, los IC que excluyen el 0. Los bits son el objetivo pedido; los reales están en la "
          "segunda tabla y en barrido_bits.csv. Estudio descriptivo, con una sola semilla de entrenamiento.", "",
          "| Curva | Bits | " + " | ".join(f"{m} (FP32: {num(fp32[m])})" for m in nombres) + " |", "|---|---|" + "---|" * 3]
    tex = ["% Generado por figura_bits.py. [BORRADOR IA]: revisar los pies antes de usarlos.",
           "\\begin{figure}[htbp]", "\\centering", "\\includegraphics[width=\\textwidth]{figuras/barrido_bits.pdf}",
           "\\caption{\\bia{Cambio del F1 macro de prueba frente a FP32 (arriba) y memoria total en el IMX500 según el "
           "conversor (abajo), en función de los bits medios por peso. Semilla 42. Las barras son IC del 95\\,\\% por "
           "bootstrap de vídeos de origen. Los marcadores huecos son configuraciones que el IMX500 no admite, evaluadas "
           "solo mediante cuantización simulada. A 8 bits, la precisión mixta coincide con la única. Las curvas están "
           "ligeramente desplazadas en horizontal para que no se tapen.}}", "\\label{f:barrido-bits}", "\\end{figure}", "",
           "\\begin{table}[htbp]", "\\centering", "\\footnotesize",
           "\\caption{\\bia{Cambio del F1 macro de prueba frente a FP32 según los bits por peso (semilla 42), con IC del "
           "95\\,\\% por vídeos sin corregir por el número de comparaciones. En negrita, los intervalos que excluyen el 0}}",
           "\\label{t:barrido-bits}", "\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
           "\\textbf{Precisión} & \\textbf{Bits} & " + " & ".join(f"\\textbf{{{m}}}" for m in nombres) + "\\\\",
           "& & " + " & ".join(f"(FP32: {num(fp32[m])})" for m in nombres) + "\\\\", "\\midrule"]
    for i, (curva, titulo) in enumerate(CURVAS.items()):
        if i:
            tex.append("\\addlinespace")
        filas_curva = [b for b in NOMINALES[curva] if curva != "gptq" or any((m, curva, b) in por for m in nombres)]
        for j, bits in enumerate(filas_curva):
            c_md, c_tex = [], []
            for m in nombres:
                f = por.get((m, curva, bits))
                if f is None:
                    c_md.append("pendiente")
                    c_tex.append("\\pend{dato}")
                    continue
                t = f"{num(f['delta_test'], signo=True)} [{num(f['ic_inf_test'], signo=True)}; {num(f['ic_sup_test'], signo=True)}]"
                c_md.append(f"**{t}**" if excluye_cero(f) else t)
                # tres decimales para que quepa en el ancho de texto (el .md lleva cuatro y el .csv, todos)
                t = f"{num(f['delta_test'], 3, True)} [{num(f['ic_inf_test'], 3, True)}; {num(f['ic_sup_test'], 3, True)}]"
                t = t.replace("−", "$-$").replace("+", "$+$")
                c_tex.append(f"\\textbf{{{t}}}" if excluye_cero(f) else t)
            md.append(f"| {titulo} | {bits} | " + " | ".join(c_md) + " |")
            tex.append(f"{CORTO[curva] if j == 0 else ''} & {bits} & " + " & ".join(c_tex) + "\\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    md += ["", "## Configuraciones desplegables en el IMX500", "",
           "Memoria total según el conversor 3.18.2 (sus MB son MiB) y porcentaje de uso que indica su informe.", "",
           "| Modelo | Variante | Bits medios reales | F1 macro (prueba) | F1 macro (validación) | Memoria (MiB) | % |",
           "|---|---|---|---|---|---|---|"]
    tex += ["\\begin{table}[htbp]", "\\centering", "\\footnotesize",
            "\\caption{\\bia{Configuraciones que el conversor admite para el IMX500: bits medios reales por peso, F1 macro "
            "(semilla 42), memoria total y porcentaje de uso según el informe del conversor}}", "\\label{t:barrido-memoria}", "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
            "\\textbf{Modelo} & \\textbf{Variante} & \\textbf{Bits} & \\textbf{F1 prueba} & \\textbf{F1 validación} & "
            "\\textbf{MiB} & \\textbf{\\%}\\\\", "\\midrule"]
    for i, m in enumerate(nombres):
        if i:
            tex.append("\\addlinespace")
        for j, f in enumerate(f for f in filas if f["modelo"] == m and f["memoria_mib"] is not None):
            datos = [num(f["bits_reales"], 2), num(f["f1_test"]), num(f["f1_val"]), num(f["memoria_mib"], 2), str(f["uso_pct"])]
            md.append(f"| {m} | {f['variante']} | " + " | ".join(datos) + " |")
            tex.append(f"{m if j == 0 else ''} & \\texttt{{{f['variante'].replace('_', chr(92) + '_')}}} & " + " & ".join(datos) + "\\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (salida / "tablas_barrido_bits.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (salida / "tablas_barrido_bits.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=HERE / "resultados" / "barrido_bits")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    filas = leer()
    figura(filas, args.output)
    tablas(filas, args.output)
    print(f"\nFigura y tablas en {args.output}")


if __name__ == "__main__":
    main()
