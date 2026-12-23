"""Tabla de los contrastes principales A–D con corrección de Holm (protocolo del 14/12/2026).

Lee los JSON que escribe comparar_modelos.py para cada contraste y aplica Holm a los p bilaterales de la
prueba t emparejada por semilla. Los IC 95 % (bootstrap de vídeos) se copian tal cual.

Uso (lo llama lanzar_contrastes.sh):
    python resumir_contrastes.py --carpeta ../ddamfn_abaw8/resultados/contrastes_A_D
"""
import argparse
import json
from pathlib import Path

CONTRASTES = {
    "A": "A_mobilenetv2_vs_efficientface",
    "B": "B_ddamfn_vs_efficientface_affectnet8",
    "C": "C_efficientface_affectnet8_vs_imagenet",
    "D": "D_ddamfn_affectnet8_vs_scratch",
}


def holm(pvalores):
    """p ajustados de Holm (procedimiento por pasos descendente), en el mismo orden que la entrada."""
    orden = sorted(range(len(pvalores)), key=lambda i: pvalores[i])
    m, previo, ajustados = len(pvalores), 0.0, [0.0] * len(pvalores)
    for rango, i in enumerate(orden):
        previo = max(previo, min(1.0, (m - rango) * pvalores[i]))
        ajustados[i] = previo
    return ajustados


def coma(x, signo=False):
    return (f"{x:+.4f}" if signo else f"{x:.4f}").replace(".", ",")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--carpeta", type=Path, required=True, help="Carpeta con los JSON de comparar_modelos.py")
    args = parser.parse_args()
    datos = {k: json.loads((args.carpeta / f"{nombre}.json").read_text(encoding="utf-8")) for k, nombre in CONTRASTES.items()}
    claves = list(datos)
    ajustados = dict(zip(claves, holm([datos[k]["prueba_t_emparejada"]["p_bilateral"] for k in claves])))

    lineas = [
        "# Contrastes principales A–D (F1 macro de test en FP32, época 10 fija)", "",
        "Protocolo fijado el 14/12/2026 (`ddamfn_abaw8/PROTOCOLO_comparacion_ampliada.md`). Diferencia = B − A, emparejada "
        "por semilla (42–46). IC 95 % por bootstrap de vídeos de origen (10.000 réplicas, semilla 42). Holm sobre los p "
        "bilaterales de la prueba t emparejada (n = 5) de los cuatro contrastes.", "",
        "| Contraste | A | B | F1 A | F1 B | Diferencia B − A | Semillas con B mejor | t | p | p Holm | IC 95 % (vídeos) | IC 95 % (vídeos y semillas) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    resumen = {}
    for k in claves:
        d = datos[k]
        t = d["prueba_t_emparejada"]
        ic_v, ic_vs = d["ic95_modelos_fijos"]["dif_f1"], d["ic95_videos_y_semillas"]["dif_f1"]
        lineas.append(
            f"| {k} | {d['modelo_a']} | {d['modelo_b']} | {coma(d['f1_a']['media'])} ± {coma(d['f1_a']['desv'])} | "
            f"{coma(d['f1_b']['media'])} ± {coma(d['f1_b']['desv'])} | {coma(d['dif_f1_b_menos_a']['media'], True)} ± "
            f"{coma(d['dif_f1_b_menos_a']['desv'])} | {d['semillas_con_b_mejor']} de {len(d['semillas'])} | "
            f"{t['t']:.2f} | {t['p_bilateral']:.2g} | {ajustados[k]:.2g} | [{coma(ic_v[0], True)}; {coma(ic_v[1], True)}] | "
            f"[{coma(ic_vs[0], True)}; {coma(ic_vs[1], True)}] |")
        resumen[k] = {"modelo_a": d["modelo_a"], "modelo_b": d["modelo_b"], "f1_a": d["f1_a"], "f1_b": d["f1_b"],
                      "dif_b_menos_a": d["dif_f1_b_menos_a"], "semillas_con_b_mejor": d["semillas_con_b_mejor"],
                      "t": t["t"], "p": t["p_bilateral"], "p_holm": ajustados[k],
                      "ic95_videos": ic_v, "ic95_videos_y_semillas": ic_vs}
    (args.carpeta / "contrastes_A_D.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    (args.carpeta / "contrastes_A_D.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n".join(lineas))


if __name__ == "__main__":
    main()
