"""cuantizar_modelo.py con la sensibilidad de la precisión mixta guardada en disco (28/12/2026).

Para repartir los bits, MCT 2.5.1 evalúa por separado cada capa con cada ancho (SensitivityEvaluation.compute_metric)
y después resuelve un programa lineal con el objetivo de memoria. Ese objetivo solo interviene en las restricciones,
no en la sensibilidad (mixed_precision_search_manager.py), así que la sensibilidad es la misma en mp_w75, mp_w50,
mp_w375… del mismo modelo. En DDAMFN son unas 1.011 evaluaciones y casi 26 h (prueba del 26-27/12/2026): repetirlas en
cada variante no es viable.

Este script no cambia ningún cálculo de MCT: guarda el resultado de cada evaluación en un archivo JSONL en cuanto lo
obtiene, y lo devuelve si se vuelve a pedir la misma. Así:
- las variantes del mismo modelo comparten las evaluaciones;
- si el proceso se corta (reinicio del PC, Ctrl+C), al relanzarlo solo se calculan las que falten.

Controles: el archivo registra de qué depende la sensibilidad (checkpoint, calibración, número de imágenes,
configuración de MCT) y no se usa con otro contexto. Además, en cada proceso se vuelven a calcular algunas de las
evaluaciones guardadas (VERIFICAR) y, si alguna difiere en más de TOLERANCIA (relativa), se detiene.

Uso: los argumentos de cuantizar_modelo.py más --cache <archivo.jsonl> [--evaluaciones N, solo para estimar lo que falta].
lanzar_mixta.sh lo llama con los argumentos de cada fase.
"""

import argparse
import dataclasses
import inspect
import json
import os
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFICAR = (1, 300, 900)   # qué aciertos de la caché se recalculan en cada proceso (1 = el primero)
TOLERANCIA = 1e-6
CADA = 10                   # cada cuántas evaluaciones nuevas se informa


class Cache:
    """Evaluaciones guardadas: una línea por evaluación; la primera línea es el contexto."""

    def __init__(self, ruta: Path, contexto: dict, total: int | None = None):
        self.ruta, self.contexto, self.total = ruta, contexto, total
        self.datos = {}
        self.con_cabecera = False
        self.aciertos = self.nuevas = self.verificadas = 0
        self.segundos = self.max_dif = 0.0
        if ruta.exists():
            self._leer()

    def _leer(self):
        lineas = self.ruta.read_bytes().split(b"\n")
        malas = 0
        cabecera = None
        for linea in lineas:
            if not linea.strip(b"\x00 \r"):
                malas += bool(linea.strip())      # bytes nulos que puede dejar un corte de corriente
                continue
            try:
                d = json.loads(linea)
            except ValueError:
                malas += 1
                continue
            if "contexto" in d:
                cabecera = cabecera or d["contexto"]
                self.con_cabecera = True
            elif {"k", "v", "tipo"} <= set(d):
                self.datos[d["k"]] = (d["v"], d["tipo"])
        if cabecera is None and self.datos:
            raise SystemExit(f"{self.ruta} tiene evaluaciones pero no su contexto: renómbralo y empieza de nuevo")
        if cabecera is not None and cabecera != self.contexto:
            distintas = [k for k in sorted(set(cabecera) | set(self.contexto)) if cabecera.get(k) != self.contexto.get(k)]
            raise SystemExit(f"{self.ruta} se calculó en otras condiciones (difieren: {', '.join(distintas)}): usa otro archivo")
        if malas:
            print(f"Caché: {malas} líneas incompletas descartadas (corte durante la escritura)", flush=True)
        print(f"Caché de sensibilidad: {len(self.datos)} evaluaciones recuperadas de {self.ruta}", flush=True)

    def _escribir(self, objeto):
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta, "ab") as f:
            if self.nuevas == 0 and f.tell() > 0:
                f.write(b"\n")                    # por si la última línea quedó a medias en un corte
            if not self.con_cabecera:
                f.write(json.dumps({"contexto": self.contexto}, ensure_ascii=False).encode("utf-8") + b"\n")
                self.con_cabecera = True
            f.write(json.dumps(objeto).encode("utf-8") + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def pedir(self, clave: str, calcular):
        import numpy as np
        if clave in self.datos:
            self.aciertos += 1
            valor, tipo = self.datos[clave]
            valor = float(valor) if tipo == "float" else np.dtype(tipo).type(valor)
            if self.aciertos in VERIFICAR:
                real = float(calcular())
                dif = abs(real - float(valor)) / max(abs(real), abs(float(valor)), 1e-30)
                self.verificadas += 1
                self.max_dif = max(self.max_dif, dif)
                print(f"Caché: evaluación {self.aciertos} recalculada; diferencia relativa {dif:.2g}", flush=True)
                if not dif <= TOLERANCIA:
                    raise SystemExit(f"La evaluación guardada ({valor}) no se reproduce ({real}): la caché no vale "
                                     f"para esta ejecución. Clave: {clave}")
            return valor
        inicio = time.perf_counter()
        valor = calcular()
        segundos = time.perf_counter() - inicio
        tipo = "float" if type(valor) is float else np.asarray(valor).dtype.name
        self._escribir({"k": clave, "v": float(valor), "tipo": tipo, "s": round(segundos, 2),
                        "t": datetime.now().isoformat(timespec="seconds")})
        self.datos[clave] = (float(valor), tipo)
        self.nuevas += 1
        self.segundos += segundos
        if self.nuevas == 1 or self.nuevas % CADA == 0:
            media = self.segundos / self.nuevas
            texto = f"Sensibilidad: {len(self.datos)}" + (f"/{self.total}" if self.total else "") + \
                    f" evaluaciones guardadas · {media:.1f} s cada una"
            if self.total:
                texto += f" · faltan unas {max(self.total - len(self.datos), 0) * media / 3600:.1f} h"
            print(texto, flush=True)
        return valor

    def resumen(self) -> str:
        return (f"Caché de sensibilidad: {self.nuevas} evaluaciones nuevas ({self.segundos / 3600:.2f} h), "
                f"{self.aciertos} reutilizadas, {self.verificadas} recalculadas como control "
                f"(diferencia relativa máxima {self.max_dif:.2g})")


def campos(config) -> dict:
    """Configuración de precisión mixta en texto, para el contexto."""
    if dataclasses.is_dataclass(config):
        return {f.name: repr(getattr(config, f.name, None)) for f in dataclasses.fields(config)}
    return {k: repr(v) for k, v in sorted(vars(config).items())}


def instalar(clase, ruta: Path, contexto: dict, total: int | None = None) -> list:
    """Envuelve __init__ y compute_metric de SensitivityEvaluation. Devuelve la lista de cachés abiertas."""
    init_original, calcular_original = clase.__init__, clase.compute_metric
    firma = inspect.signature(init_original)
    if list(inspect.signature(calcular_original).parameters) != ["self", "mp_a_cfg", "mp_w_cfg"]:
        raise SystemExit("compute_metric no tiene la firma de MCT 2.5.1: revisa cuantizar_mixta_cache.py")
    abiertas = []

    def __init__(self, *args, **kwargs):
        init_original(self, *args, **kwargs)
        dados = firma.bind(self, *args, **kwargs)
        dados.apply_defaults()
        completo = contexto | {"mp_config": campos(dados.arguments["mp_config"]),
                               "sin_activaciones_en_metrica": bool(dados.arguments["disable_activation_for_metric"])}
        self._cache_disco = Cache(ruta, completo, total)
        abiertas.append(self._cache_disco)

    def compute_metric(self, mp_a_cfg, mp_w_cfg):
        clave = json.dumps([sorted(mp_a_cfg.items()), sorted(mp_w_cfg.items())])
        return self._cache_disco.pedir(clave, lambda: calcular_original(self, mp_a_cfg, mp_w_cfg))

    clase.__init__, clase.compute_metric = __init__, compute_metric
    return abiertas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--evaluaciones", type=int, default=None)
    args, resto = p.parse_known_args()

    # Argumentos de cuantizar_modelo.py y cuantizar_variantes.py de los que depende la sensibilidad
    q = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    q.add_argument("--ejecucion", type=Path, required=True)
    q.add_argument("--regla", required=True)
    q.add_argument("--epoca-final", type=Path, default=HERE / "resultados" / "evaluacion_epoca_final")
    q.add_argument("--semillas-calib", nargs="+", type=int, required=True)
    q.add_argument("--variantes", nargs="+", required=True)
    q.add_argument("--n-calib", type=int, default=1024)
    q.add_argument("--lote-calib", type=int, default=32)
    q.add_argument("--z-threshold", type=float, default=16.0)
    q.add_argument("--mp-imagenes", type=int, default=64)
    q.add_argument("--tpc-version", default="4.0")
    a, _ = q.parse_known_args(resto)
    if len(a.semillas_calib) != 1:
        raise SystemExit("Con caché, una sola semilla de calibración por proceso: la sensibilidad depende de ella")
    if not all(v.startswith("mp_") for v in a.variantes):
        raise SystemExit("La caché solo sirve para las variantes de precisión mixta (mp_w…)")

    import cuantizar_modelo
    checkpoint, _, _ = cuantizar_modelo.checkpoint_args(a.ejecucion, a.regla, a.epoca_final)
    contexto = {"checkpoint_sha256": cuantizar_modelo.sha256(checkpoint), "semilla_calib": a.semillas_calib[0],
                "n_calib": a.n_calib, "lote_calib": a.lote_calib, "z_threshold": a.z_threshold,
                "mp_imagenes": a.mp_imagenes, "tpc": a.tpc_version, "mct": version("model-compression-toolkit"),
                "torch": version("torch")}
    from model_compression_toolkit.core.common.mixed_precision.sensitivity_eval.sensitivity_evaluation import \
        SensitivityEvaluation
    abiertas = instalar(SensitivityEvaluation, args.cache, contexto, args.evaluaciones)
    sys.argv = [str(HERE / "cuantizar_modelo.py"), *resto]
    try:
        cuantizar_modelo.main()
    finally:
        for c in abiertas:
            print(c.resumen(), flush=True)
    if not abiertas:
        raise SystemExit("MCT no ha evaluado la sensibilidad: la caché no se ha usado")


if __name__ == "__main__":
    main()
