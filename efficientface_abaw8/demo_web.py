#!/usr/bin/env python3
"""Demostración web en la Raspberry Pi: vídeo en directo y predicción del IMX500 en el navegador.

La red se ejecuta en el sensor. Este programa recoge cada fotograma con la salida de la red y los sirve en una página:
vídeo con la zona que ve la red, clase predicha, puntuación de las ocho clases, salidas por segundo e indicadores del
sensor. Desde la página se cambia de red y se mueve la zona. No guarda imágenes ni predicciones.

Es una demostración cualitativa, no una medida: el rendimiento se mide con la inyección de tensores. No hay detector de
caras. La red clasifica lo que haya en el recuadro, haya una cara o no, y espera una cara encuadrada como en los
recortes de Aff-Wild2 (las marcas de ojos y boca de la guía salen de la media de los tensores de prueba).

Uso en la Pi, con el python3 del sistema y sin otro programa usando la cámara. El archivo puede estar en
efficientface_abaw8 o en cualquier otra carpeta: busca las redes en ~/tfm_facial_exp_imx500.
    python3 demo_web.py                      # solo desde la propia Pi: http://localhost:8000
    python3 demo_web.py --red                # también desde otros equipos de la red local, como el PC que graba
    python3 demo_web.py --modelo mp_w50      # empieza con la primera red cuyo nombre contenga ese texto
Para ensayar sin cámara, en cualquier equipo con numpy y Pillow (la página avisa de que es una simulación):
    python3 demo_web.py --simular
Se cierra con Ctrl+C.

Redes: las de sensor_pi/modelos/ que tengan network.rpk (pi_sensor.sh instalar). Teclas en la página: 1-9 cambia de
red, flechas mueven la zona, + y - cambian su tamaño, E espejo, S suavizado, F pantalla completa.

Dependencias: numpy y python3-picamera2 (comprobado contra el código de la versión 0.3.39). El servidor es el de la
biblioteca estándar y la página no carga nada de internet.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import multiprocessing as mp
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
MODELOS = next((p for p in (AQUI, Path.home() / "tfm_facial_exp_imx500" / "efficientface_abaw8")
                if (p / "sensor_pi" / "modelos").is_dir()), AQUI) / "sensor_pi" / "modelos"
SENSOR = (4056, 3040)          # resolución completa del IMX500 (coordenadas de set_inference_roi_abs)
IMAGEN = (960, 720)            # vídeo que se envía a la página; no influye en lo que ve la red
ETAPA_RED = 2                  # FW_NETWORK_STAGE de Picamera2: carga de la red en el sensor
SUAVIZADO_S = 0.6              # constante de tiempo de la media exponencial de las puntuaciones
SIN_SALIDAS_S = 12             # si la red deja de responder este tiempo, se reinicia la cámara
CLASES = {"Neutral": "Neutra", "Anger": "Enfado", "Disgust": "Asco", "Fear": "Miedo", "Happiness": "Alegría",
          "Sadness": "Tristeza", "Surprise": "Sorpresa", "Other": "Otra"}
# (prefijo, red, pesos iniciales, fotogramas por segundo). DDAMFN procesa todos los fotogramas hasta 22 (30/12/2026).
REDES = [("ddamfn_affectnet8_", "DDAMFN", "AffectNet-8", 22), ("efficientface_affectnet8_", "EfficientFace", "AffectNet-8", 30),
         ("efficientface_", "EfficientFace", "ImageNet", 30), ("mobilenetv2_", "MobileNetV2", "ImageNet", 30)]
# (red, bits) -> MiB en el IMX500 según el informe del conversor 3.18.2
MEMORIA = {("DDAMFN", 8): 7.15, ("DDAMFN", 4): 4.93, ("EfficientFace", 8): 1.87, ("MobileNetV2", 8): 3.11}


# ---------------------------------------------------------------- proceso de la cámara

def zona_a_sensor(zona):
    """Zona (x, y, lado), con x e y en fracciones de la imagen y lado en fracción de la altura, a píxeles del sensor."""
    x, y, lado = zona
    l = max(16, round(lado * SENSOR[1]))
    return (min(round(x * SENSOR[0]), SENSOR[0] - l), min(round(y * SENSOR[1]), SENSOR[1] - l), l, l)


def proceso_camara(tubo, modelo, fps, zona, simular):
    """Se ejecuta en un proceso aparte: al cambiar de red o ante un fallo, se cierra y se abre otro."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C lo gestiona el servidor
    candado = threading.Lock()

    def enviar(**datos):
        with candado:
            tubo.send(datos)

    try:
        (bucle_simulado if simular else bucle_camara)(tubo, enviar, modelo, fps, zona)
    except (BrokenPipeError, EOFError, ConnectionResetError):
        pass                                       # el servidor se ha cerrado
    except Exception as e:
        try:
            enviar(tipo="error", texto=f"{type(e).__name__}: {e}")
        except OSError:
            pass


def ordenes(tubo):
    """Última zona pedida y si hay que parar."""
    zona, parar = None, False
    while tubo.poll():
        o = tubo.recv()
        zona, parar = o.get("zona", zona), parar or o.get("parar", False)
    return zona, parar


def bucle_camara(tubo, enviar, modelo, fps, zona):
    from picamera2 import Picamera2
    from picamera2.devices import IMX500

    imx500 = IMX500(str(modelo))
    picam2 = Picamera2(imx500.camera_num)
    picam2.options["quality"] = 80
    config = picam2.create_preview_configuration(main={"size": IMAGEN}, controls={"FrameRate": fps}, buffer_count=12)
    cargada = threading.Event()

    def progreso():                                # start() no vuelve hasta que la red está en el sensor
        while not cargada.wait(0.4):
            try:
                hecho, total = imx500.get_fw_upload_progress(ETAPA_RED)
            except Exception:
                return                             # sin acceso al progreso: la página muestra solo el tiempo
            if total:
                enviar(tipo="progreso", fraccion=hecho / total)

    if imx500.fw_progress != IMX500.FwProgressType.NONE:
        threading.Thread(target=progreso, daemon=True).start()
    try:
        picam2.start(config, show_preview=False)
        imx500.set_inference_roi_abs(zona_a_sensor(zona))
        while True:
            nueva, parar = ordenes(tubo)
            if parar:
                break
            if nueva:
                imx500.set_inference_roi_abs(zona_a_sensor(nueva))
            peticion = picam2.capture_request()
            try:
                metadatos = peticion.get_metadata()
                salidas = imx500.get_outputs(metadatos)
                kpi = imx500.get_kpi_info(metadatos)
                x, y, ancho, _ = imx500.get_roi_scaled(peticion)
                jpeg = io.BytesIO()
                peticion.save("main", jpeg, format="jpeg")
            finally:
                peticion.release()
            logits = None
            if salidas is not None:
                cargada.set()
                logits = [float(v) for v in np.asarray(salidas[0]).reshape(-1)]
            enviar(tipo="fotograma", jpeg=jpeg.getvalue(), logits=logits, kpi=kpi, marca=metadatos.get("SensorTimestamp"),
                   zona=(x / IMAGEN[0], y / IMAGEN[1], ancho / IMAGEN[1]))
    finally:
        cargada.set()
        picam2.stop()
        picam2.close()


def bucle_simulado(tubo, enviar, modelo, fps, zona):
    """Cara dibujada que cambia de expresión, con salidas inventadas. Solo para ensayar la página."""
    from PIL import Image, ImageDraw
    for i in range(1, 11):
        enviar(tipo="progreso", fraccion=i / 10)
        time.sleep(0.25)
    azar, t0, (ancho, alto) = np.random.default_rng(42), time.time(), IMAGEN
    while True:
        nueva, parar = ordenes(tubo)
        if parar:
            return
        zona = nueva or zona
        t = time.time() - t0
        clase = [0, 4, 6, 5, 1, 7][int(t / 4) % 6]
        img = Image.new("RGB", IMAGEN, (52, 70, 80))
        d = ImageDraw.Draw(img)
        x, y, l = zona[0] * ancho, zona[1] * alto, zona[2] * alto
        cx, cy = x + l / 2 + 6 * math.sin(t), y + l / 2
        d.ellipse((cx - .42 * l, cy - .52 * l, cx + .42 * l, cy + .52 * l), fill=(222, 184, 150))
        ojo = .055 * l if clase == 6 else .035 * l
        for s in (-1, 1):
            d.ellipse((cx + s * .16 * l - ojo, cy - .03 * l - ojo, cx + s * .16 * l + ojo, cy - .03 * l + ojo), fill=(30, 30, 30))
        boca = (cx - .15 * l, cy + .22 * l, cx + .15 * l, cy + .40 * l)
        grosor = max(2, int(.015 * l))
        if clase == 4:
            d.arc(boca, 20, 160, (120, 30, 30), grosor)
        elif clase in (5, 1):
            d.arc((boca[0], boca[1] + .08 * l, boca[2], boca[3] + .08 * l), 200, 340, (120, 30, 30), grosor)
        elif clase == 6:
            d.ellipse((cx - .05 * l, cy + .25 * l, cx + .05 * l, cy + .38 * l), fill=(120, 30, 30))
        else:
            d.line((boca[0], cy + .32 * l, boca[2], cy + .32 * l), (120, 30, 30), grosor)
        jpeg = io.BytesIO()
        img.save(jpeg, "JPEG", quality=80)
        logits = azar.normal(0, .8, 8)
        logits[clase] += 3
        enviar(tipo="fotograma", jpeg=jpeg.getvalue(), logits=[float(v) for v in logits], kpi=None,
               marca=int(time.time() * 1e9), zona=tuple(zona))
        time.sleep(max(0, 1 / fps - .008))


# ---------------------------------------------------------------- servidor

def buscar_redes(carpeta, simular):
    redes = []
    for d in sorted(p for p in carpeta.glob("*/") if (p / "network.rpk").exists() or simular):
        prefijo = next((r for r in REDES if d.name.startswith(r[0])), None)
        if prefijo is None:
            continue
        _, red, pesos, fps = prefijo
        w = re.search(r"mp_w(\d+)", d.name)
        bits = {"875": 7, "75": 6, "625": 5, "50": 4, "375": 3}.get(w[1]) if w else 8
        f1 = None
        try:                                       # F1 macro medido por inyección, si la ejecución 01 está completa
            r = json.loads((carpeta.parent / "resultados" / d.name / "resultado_sensor_01.json").read_text(encoding="utf-8"))
            f1 = r["metrics"]["f1_macro"] if r["status"] == "complete" else None
        except (OSError, KeyError, ValueError):
            pass
        etiquetas = (d / "etiquetas.txt").read_text(encoding="utf-8").split()
        redes.append({"id": d.name, "ruta": d / "network.rpk", "red": red, "pesos": pesos, "bits": bits, "fps": fps,
                      "memoria": MEMORIA.get((red, bits)), "f1": f1, "etiquetas": etiquetas})
    orden = {"DDAMFN": 0, "EfficientFace": 1, "MobileNetV2": 2}
    return sorted(redes, key=lambda r: (orden[r["red"]], r["pesos"] == "ImageNet", -(r["bits"] or 0)))


class Demo:
    """Estado compartido entre el lector de la cámara y las conexiones del navegador."""

    def __init__(self, redes, zona, fps, simular):
        self.redes, self.zona, self.fps, self.simular = redes, zona, fps, simular
        self.cond = threading.Condition()
        self.cambio = threading.Lock()             # un solo arranque o parada a la vez
        self.vuelta = 0                            # distingue la cámara actual de las anteriores
        self.proceso = self.tubo = self.red = None
        self.estado, self.texto, self.fraccion, self.desde = "parada", "", None, time.time()
        self.n_jpeg, self.jpeg, self.n_dato, self.dato = 0, None, 0, {}
        self.reinicios = 0

    def iniciar(self, red):
        with self.cambio:
            with self.cond:                        # antes de cerrar: el cierre de la red anterior no es un error
                self.vuelta += 1
                self.red, self.estado, self.texto, self.fraccion, self.desde = red, "cargando", "", None, time.time()
                self.dato, self.jpeg = {}, None
                self._avisar()
            self._cerrar()
            ctx = mp.get_context("spawn")
            self.tubo, suyo = ctx.Pipe()
            self.proceso = ctx.Process(target=proceso_camara, daemon=True,
                                       args=(suyo, red["ruta"], self.fps or red["fps"], self.zona, self.simular))
            self.proceso.start()
            suyo.close()
            threading.Thread(target=self._leer, args=(self.tubo, self.vuelta), daemon=True).start()

    def cerrar(self):
        with self.cambio:
            with self.cond:
                self.vuelta += 1
            self._cerrar()

    def _cerrar(self):
        if self.proceso is None:
            return
        self._enviar({"parar": True})
        self.proceso.join(8)
        if self.proceso.is_alive():
            self.proceso.terminate()
            self.proceso.join(3)
        if self.proceso.is_alive():
            self.proceso.kill()
            self.proceso.join(3)
        self.proceso = None

    def _enviar(self, orden):
        try:
            self.tubo.send(orden)
        except (OSError, ValueError, AttributeError):
            pass

    def mover(self, zona):
        x, y, lado = (float(v) for v in zona)
        if not all(math.isfinite(v) for v in (x, y, lado)):
            raise ValueError("zona no válida")
        lado = min(max(lado, .12), 1.0)
        ancho = lado * SENSOR[1] / SENSOR[0]
        self.zona = (min(max(x, 0), 1 - ancho), min(max(y, 0), 1 - lado), lado)
        self._enviar({"zona": self.zona})
        return self.zona

    def _avisar(self):                             # con self.cond tomado
        self.n_dato += 1
        self.n_jpeg += 1
        self.cond.notify_all()

    def _leer(self, tubo, vuelta):
        """Recibe los mensajes de la cámara y calcula puntuaciones y ritmos."""
        salidas, marcas, suave, antes, ultima = deque(), deque(), None, None, time.time()
        while True:
            try:
                hay = tubo.poll(1)
                m = tubo.recv() if hay else None
            except (EOFError, OSError):
                m = {"tipo": "error", "texto": "El proceso de la cámara se ha cerrado"}
            ahora = time.time()
            with self.cond:
                if vuelta != self.vuelta:
                    return
                if m and m["tipo"] == "error":
                    if self.estado != "error":
                        self.estado, self.texto = "error", m["texto"]
                        print("ERROR:", m["texto"], file=sys.stderr, flush=True)
                        self._avisar()
                    return
                if m and m["tipo"] == "progreso" and self.estado == "cargando":
                    self.fraccion = min(1.0, m["fraccion"])
                    self._avisar()
                if m and m["tipo"] == "fotograma":
                    self.jpeg = m["jpeg"]
                    self.n_jpeg += 1
                    if m["marca"]:
                        marcas.append(m["marca"] / 1e9)
                        while marcas[-1] - marcas[0] > 2:
                            marcas.popleft()
                    if m["logits"] is not None:
                        ultima = ahora
                        z = np.array(m["logits"])
                        p = np.exp(z - z.max())
                        p /= p.sum()
                        a = 1 - math.exp(-(ahora - antes) / SUAVIZADO_S) if antes else 1.0
                        suave, antes = p if suave is None else suave + a * (p - suave), ahora
                        salidas.append(ahora)
                        while ahora - salidas[0] > 2:
                            salidas.popleft()
                        if self.estado == "cargando":
                            print(f"{self.red['id']}: primera salida a los {ahora - self.desde:.1f} s", flush=True)
                        self.estado = "en_marcha"
                        ritmo = lambda t: round((len(t) - 1) / (t[-1] - t[0]), 1) if len(t) > 5 and t[-1] > t[0] else None
                        self.dato = {"p": p.round(4).tolist(), "suave": suave.round(4).tolist(), "salidas": ritmo(salidas),
                                     "camara": ritmo(marcas), "dnn": m["kpi"] and round(m["kpi"][0], 2),
                                     "dsp": m["kpi"] and round(m["kpi"][1], 2), "zona": m["zona"]}
                        self.n_dato += 1
                    self.cond.notify_all()
                parada = self.estado == "en_marcha" and ahora - ultima > SIN_SALIDAS_S
            if parada:                             # el 12/12 solo se recuperó reiniciando la cámara
                print(f"Sin salidas de la red en {SIN_SALIDAS_S} s: se reinicia la cámara", file=sys.stderr, flush=True)
                self.reinicios += 1
                threading.Thread(target=self.iniciar, args=(self.red,), daemon=True).start()
                return

    def resumen(self):                             # con self.cond tomado
        return {"estado": self.estado, "texto": self.texto, "fraccion": self.fraccion, "red": self.red and self.red["id"],
                "segundos": round(time.time() - self.desde, 1), "simulacion": self.simular, **self.dato}


class Pagina(BaseHTTPRequestHandler):
    demo: Demo

    def log_message(self, *a):
        pass

    def _cabeceras(self, codigo, tipo, largo=None):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")   # otra web no puede incrustar el vídeo
        if largo is not None:
            self.send_header("Content-Length", str(largo))
        self.end_headers()

    def _json(self, codigo, datos):
        cuerpo = json.dumps(datos).encode()
        self._cabeceras(codigo, "application/json", len(cuerpo))
        self.wfile.write(cuerpo)

    def do_GET(self):
        ruta = self.path.split("?")[0]
        try:
            if ruta == "/":
                publicas = [{k: v for k, v in r.items() if k != "ruta"} for r in self.demo.redes]
                html = PAGINA.replace("@@REDES@@", json.dumps(publicas).replace("<", "\\u003c")) \
                             .replace("@@CLASES@@", json.dumps(CLASES, ensure_ascii=False)) \
                             .replace("@@ZONA@@", json.dumps(self.demo.zona)).encode()
                self._cabeceras(200, "text/html; charset=utf-8", len(html))
                self.wfile.write(html)
            elif ruta == "/video":
                self._video()
            elif ruta == "/eventos":
                self._eventos()
            else:
                self._json(404, {"error": "no existe"})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _video(self):
        self._cabeceras(200, "multipart/x-mixed-replace; boundary=foto")
        visto = -1
        while True:
            with self.demo.cond:
                self.demo.cond.wait_for(lambda: self.demo.n_jpeg != visto, timeout=5)
                visto, jpeg = self.demo.n_jpeg, self.demo.jpeg
            if jpeg:
                self.wfile.write(b"--foto\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpeg), jpeg))

    def _eventos(self):
        self._cabeceras(200, "text/event-stream")
        visto = -1
        while True:
            with self.demo.cond:
                self.demo.cond.wait_for(lambda: self.demo.n_dato != visto, timeout=1)
                visto, datos = self.demo.n_dato, self.demo.resumen()
            self.wfile.write(b"data: %s\n\n" % json.dumps(datos).encode())
            self.wfile.flush()

    def do_POST(self):
        origen = self.headers.get("Origin")        # solo órdenes de la propia página
        if self.headers.get("Content-Type") != "application/json" or (origen and origen.split("//")[-1] != self.headers.get("Host")):
            return self._json(403, {"error": "petición no admitida"})
        try:
            datos = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 2000)))
            if self.path == "/zona":
                return self._json(200, {"zona": self.demo.mover(datos["zona"])})
            if self.path == "/red":
                red = next(r for r in self.demo.redes if r["id"] == datos["id"])
                with self.demo.cond:
                    ocupada = self.demo.estado == "cargando"
                if ocupada:                        # no se corta la carga de una red en el sensor
                    return self._json(409, {"error": "espera a que termine de cargar"})
                threading.Thread(target=self.demo.iniciar, args=(red,), daemon=True).start()
                return self._json(200, {"red": red["id"]})
        except (KeyError, ValueError, TypeError, StopIteration):
            return self._json(400, {"error": "petición no válida"})
        self._json(404, {"error": "no existe"})


PAGINA = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Expresiones faciales en el IMX500</title><link rel="icon" href="data:,">
<style>
:root{--fondo:#10212B;--panel:#1A303C;--linea:#2F4854;--texto:#EDF3F2;--gris:#A9BABD;--menta:#7FD1C7;--ambar:#FF9A62}
*{box-sizing:border-box;margin:0}
html,body{height:100%}
body{background:var(--fondo);color:var(--texto);font:18px/1.4 Inter,"Segoe UI",system-ui,sans-serif;display:grid;
 grid-template-rows:auto minmax(0,1fr) auto;gap:min(2.2vh,22px);padding:min(2.4vh,26px) 28px;overflow:hidden}
h1,.clase,.cifra{font-family:"Space Grotesk",Inter,"Segoe UI",system-ui,sans-serif;font-weight:600}
header{display:flex;align-items:center;gap:28px;flex-wrap:wrap}
h1{font-size:26px;white-space:nowrap}
nav{display:flex;gap:10px;flex-wrap:wrap;margin-left:auto}
button{font:inherit;color:var(--texto);background:var(--panel);border:1px solid var(--linea);border-radius:6px;padding:9px 16px;cursor:pointer}
button small{color:var(--gris);display:block;font-size:14px;line-height:1.2}
button:hover:not(:disabled){border-color:var(--menta)}
button:focus-visible{outline:3px solid var(--ambar);outline-offset:2px}
button[aria-pressed=true]{background:#0A7373;border-color:var(--menta)}
button[aria-pressed=true] small{color:#DDF1EE}
button:disabled{opacity:.55;cursor:default}
main{display:grid;grid-template-columns:minmax(0,auto) minmax(400px,1fr);gap:32px;min-height:0}
#marco{position:relative;height:100%;aspect-ratio:4/3;max-width:62vw;border-radius:8px;overflow:hidden;background:#000;align-self:start}
@media (max-aspect-ratio:3/2){#marco{height:auto;width:58vw}}
#lienzo{position:absolute;inset:0}
#lienzo.espejo{transform:scaleX(-1)}
#video,#capa{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
#capa{touch-action:none}
#zona{cursor:grab}#zona:active{cursor:grabbing}
#aviso{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px;text-align:center;
 padding:8%;background:rgba(16,33,43,.94);font-size:24px}
#aviso[hidden]{display:none}
#aviso progress{width:60%;height:12px;accent-color:var(--menta)}
#aviso p+p{font-size:18px;color:var(--gris);overflow-wrap:anywhere}
#lado{display:flex;flex-direction:column;min-height:0;gap:min(2vh,20px)}
.clase{font-size:min(9vh,5.4vw);line-height:1;color:var(--ambar)}
#sub{color:var(--gris)}
#filas{display:grid;grid-template-columns:auto minmax(60px,1fr) 4.2ch minmax(70px,.62fr);column-gap:16px;flex:1;min-height:0;align-items:center}
.fila>*{min-width:0}
.cab{color:var(--gris);font-size:14px;align-self:end}
.nombre{white-space:nowrap}.nombre small{color:var(--gris);font-size:14px;margin-left:6px}
.pista{height:min(2.6vh,22px);background:var(--panel);border-radius:3px;overflow:hidden}
.pista i{display:block;height:100%;width:100%;background:var(--menta);transform-origin:left;transform:scaleX(0)}
.gana .pista i{background:var(--ambar)}
.gana{color:var(--ambar);font-weight:600}
.fila{display:contents}
.pct{text-align:right;font-variant-numeric:tabular-nums}
canvas{width:100%;height:min(4.4vh,38px);display:block}
#datos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
#datos div{background:var(--panel);border-radius:6px;padding:10px 14px}
.cifra{font-size:min(3.6vh,30px);line-height:1.15;font-variant-numeric:tabular-nums;white-space:nowrap}
#datos span{display:block;color:var(--gris);font-size:15px;line-height:1.25}
footer{display:flex;gap:18px;align-items:center;justify-content:space-between;color:var(--gris);font-size:16px}
footer div{display:flex;gap:10px;flex:none}
footer button{padding:6px 12px}
#simula{background:var(--ambar);color:var(--fondo);font-weight:600;padding:4px 12px;border-radius:4px}
#simula[hidden]{display:none}
</style></head><body>
<header><h1>Expresiones faciales en el IMX500</h1><span id="simula" hidden>Simulación: salidas inventadas</span><nav id="redes" aria-label="Red"></nav></header>
<main>
<div id="marco">
 <div id="lienzo"><img id="video" alt="Vídeo en directo de la cámara">
 <svg id="capa" viewBox="0 0 1333.333 1000" preserveAspectRatio="xMidYMid slice" aria-label="Zona que ve la red">
  <path id="sombra" fill="rgba(16,33,43,.62)" fill-rule="evenodd"></path>
  <g id="zona"><rect id="borde" fill="transparent" stroke="#FF9A62" stroke-width="5"></rect>
  <g id="guia" fill="none" stroke="#fff" stroke-width="3" stroke-dasharray="7 7" opacity=".75"><circle id="ojo1"></circle><circle id="ojo2"></circle><path id="boca"></path></g></g>
 </svg></div>
 <div id="aviso" role="status"><p id="aviso1">Conectando con la cámara</p><progress id="barra" max="1" hidden></progress><p id="aviso2"></p><button id="otra" hidden>Reintentar</button></div>
</div>
<div id="lado">
 <div><div class="clase" id="clase">&nbsp;</div><div id="sub">&nbsp;</div></div>
 <div id="filas"></div>
 <div id="datos">
  <div><b class="cifra" id="d1">–</b><span>salidas por segundo</span></div>
  <div><b class="cifra" id="d2">–</b><span>fotogramas por segundo de la cámara</span></div>
  <div><b class="cifra" id="d3">–</b><span>de 8 MiB en el sensor</span></div>
  <div><b class="cifra" id="d4">–</b><span>F1 macro en el sensor</span></div>
 </div>
</div>
</main>
<footer><p>Clasifica la expresión visible en el recuadro, no la emoción. No se guarda ninguna imagen.</p>
<div><button id="b-zona">Centrar zona</button><button id="b-espejo" aria-pressed="true">Espejo</button><button id="b-suave" aria-pressed="true">Suavizado</button><button id="b-todo">Pantalla completa</button></div></footer>
<script>
const REDES=@@REDES@@, CLASES=@@CLASES@@, ZONA0=@@ZONA@@;
const $=id=>document.getElementById(id), W=1333.333, H=1000, ES=n=>n==null?"–":String(n).replace(".",",");
let zona=[...ZONA0], red=null, etiquetas=[], filas=[], suave=true, espejo=true, moviendo=null, historia=[], estado="";
const guardar=()=>{try{localStorage.demo=JSON.stringify({zona,espejo,suave})}catch(e){}};
// ---- zona
function pintarZona(){const [x,y,l]=zona,X=x*W,Y=y*H,L=l*H,a=(e,o)=>{for(const k in o)$(e).setAttribute(k,o[k])};
 a("sombra",{d:`M0 0H${W}V${H}H0Z M${X} ${Y}h${L}v${L}h${-L}Z`});a("borde",{x:X,y:Y,width:L,height:L});
 a("ojo1",{cx:X+.344*L,cy:Y+.469*L,r:.075*L});a("ojo2",{cx:X+.665*L,cy:Y+.469*L,r:.075*L});a("boca",{d:`M${X+.37*L} ${Y+.817*L}h${.27*L}`});}
let pendiente=null,enviando=false;
async function mandarZona(){if(enviando||!pendiente)return;enviando=true;const z=pendiente;pendiente=null;
 try{await fetch("/zona",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({zona:z})})}catch(e){}
 setTimeout(()=>{enviando=false;mandarZona()},80)}
function ponerZona(x,y,l){l=Math.min(1,Math.max(.12,l));const an=l*H/W;zona=[Math.min(1-an,Math.max(0,x)),Math.min(1-l,Math.max(0,y)),l];
 pintarZona();pendiente=zona;mandarZona();guardar()}
const escalar=k=>{const [x,y,l]=zona,n=Math.min(1,Math.max(.12,l*k));ponerZona(x+(l-n)*H/W/2,y+(l-n)/2,n)};
$("zona").addEventListener("pointerdown",e=>{moviendo={x:e.clientX,y:e.clientY,z:[...zona]};$("zona").setPointerCapture(e.pointerId)});
$("zona").addEventListener("pointermove",e=>{if(!moviendo)return;const r=$("marco").getBoundingClientRect(),dx=(e.clientX-moviendo.x)/r.width*(espejo?-1:1);
 ponerZona(moviendo.z[0]+dx,moviendo.z[1]+(e.clientY-moviendo.y)/r.height,moviendo.z[2])});
for(const t of ["pointerup","pointercancel"])$("zona").addEventListener(t,()=>moviendo=null);
$("marco").addEventListener("wheel",e=>{e.preventDefault();escalar(e.deltaY<0?1.04:1/1.04)},{passive:false});
// ---- redes
REDES.forEach((r,i)=>{const b=document.createElement("button");b.innerHTML="<span></span><small></small>";
 b.children[0].textContent=r.red+(r.bits?` · ${r.bits} bits`:"");b.children[1].textContent=r.pesos;b.title="Tecla "+(i+1);b.onclick=()=>pedir(r.id);b.dataset.id=r.id;$("redes").append(b)});
async function pedir(id){if(estado==="cargando")return;try{await fetch("/red",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id})})}catch(e){}}
$("otra").onclick=()=>pedir(red.id);
function elegir(id){red=REDES.find(r=>r.id===id);historia=[];etiquetas=red.etiquetas;$("filas").innerHTML='<span class="cab">Clase</span><span class="cab">Puntuación</span><span></span><span class="cab">Últimos 15 s</span>';
 filas=etiquetas.map(e=>{const f=document.createElement("div");f.className="fila";f.innerHTML='<div class="nombre"><span></span><small></small></div><div class="pista"><i></i></div><div class="pct"></div><canvas></canvas>';
  f.querySelector("span").textContent=CLASES[e]||e;f.querySelector("small").textContent=e;$("filas").append(f);return f});
 $("d3").textContent=red.memoria?ES(red.memoria.toFixed(2)):"–";$("d4").textContent=red.f1?ES(red.f1.toFixed(3)):"–"}
// ---- datos
const fuente=new EventSource("/eventos");
fuente.onmessage=ev=>{const d=JSON.parse(ev.data);if(!d.red)return;
 if(!red||red.id!==d.red)elegir(d.red);
 if(d.estado!==estado){estado=d.estado;if(estado==="cargando"){historia=[];$("clase").innerHTML=$("sub").innerHTML="&nbsp;";$("d1").textContent=$("d2").textContent="–";}
  if(estado==="en_marcha")$("video").src="/video?"+Date.now();}
 $("simula").hidden=!d.simulacion;
 for(const b of $("redes").children){b.setAttribute("aria-pressed",b.dataset.id===d.red);b.disabled=estado==="cargando"}
 $("aviso").hidden=estado==="en_marcha";
 if(estado==="cargando"){$("aviso1").textContent=`Cargando ${red.red} en el sensor`;$("barra").hidden=d.fraccion==null;$("barra").value=d.fraccion||0;$("aviso2").textContent=`${Math.floor(d.segundos)} s`;$("otra").hidden=true}
 if(estado==="error"){$("aviso1").textContent=/busy|acquire|did not complete/i.test(d.texto)?"Otro programa está usando la cámara":"La cámara se ha detenido";$("barra").hidden=true;$("aviso2").textContent=d.texto;$("otra").hidden=false}
 if(estado!=="en_marcha"||!d.p)return;
 const v=suave?d.suave:d.p,g=v.indexOf(Math.max(...v)),e=etiquetas[g];
 $("clase").textContent=CLASES[e]||e;$("sub").textContent=`${e}. Puntuación ${Math.round(100*v[g])} %${suave?", suavizada":""}`;
 filas.forEach((f,i)=>{f.classList.toggle("gana",i===g);f.querySelector("i").style.transform=`scaleX(${v[i]})`;f.querySelector(".pct").textContent=Math.round(100*v[i])+" %"});
 $("d1").textContent=ES(d.salidas);$("d2").textContent=ES(d.camara);
 const t=performance.now();historia.push([t,v]);while(historia.length&&t-historia[0][0]>15000)historia.shift();
};
fuente.onerror=()=>{estado="";$("aviso").hidden=false;$("aviso1").textContent="Sin conexión con la Raspberry Pi";$("aviso2").textContent="Se reintenta solo";$("barra").hidden=$("otra").hidden=true};
function trazar(){const t=performance.now();filas.forEach((f,i)=>{const c=f.lastChild,r=devicePixelRatio||1,w=c.clientWidth*r,h=c.clientHeight*r;if(c.width!==w||c.height!==h){c.width=w;c.height=h}
 const x=c.getContext("2d");x.clearRect(0,0,w,h);if(historia.length<2)return;x.beginPath();for(const [q,v] of historia)x.lineTo(w*(1-(t-q)/15000),h-2*r-(h-4*r)*v[i]);
 x.strokeStyle=f.classList.contains("gana")?"#FF9A62":"#7FD1C7";x.lineWidth=2*r;x.stroke()});requestAnimationFrame(trazar)}
// ---- botones y teclas
const marcar=()=>{$("lienzo").classList.toggle("espejo",espejo);$("b-espejo").setAttribute("aria-pressed",espejo);$("b-suave").setAttribute("aria-pressed",suave);guardar()};
$("b-espejo").onclick=()=>{espejo=!espejo;marcar()};$("b-suave").onclick=()=>{suave=!suave;historia=[];marcar()};
$("b-zona").onclick=()=>ponerZona(...ZONA0);$("b-todo").onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const k=e.key.toLowerCase(),p=.01,m={arrowleft:[espejo?p:-p,0],arrowright:[espejo?-p:p,0],arrowup:[0,-p],arrowdown:[0,p]}[k];
 if(m){e.preventDefault();ponerZona(zona[0]+m[0],zona[1]+m[1],zona[2])}else if(k==="+")escalar(1.04);else if(k==="-")escalar(1/1.04);
 else if(k==="e")$("b-espejo").click();else if(k==="s")$("b-suave").click();else if(k==="f")$("b-todo").click();else if(REDES[k-1])pedir(REDES[k-1].id)});
try{const g=JSON.parse(localStorage.demo||"null");if(g){espejo=g.espejo;suave=g.suave;ponerZona(...g.zona)}}catch(e){}
marcar();pintarZona();trazar();
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelos", type=Path, default=MODELOS, help="carpeta con una subcarpeta por red")
    p.add_argument("--modelo", default="", help="texto del nombre de la red con la que se empieza")
    p.add_argument("--fps", type=float, default=None, help="fotogramas por segundo (por defecto, 22 en DDAMFN y 30 en las demás)")
    p.add_argument("--puerto", type=int, default=8000)
    p.add_argument("--red", action="store_true", help="permite abrir la página desde otros equipos de la red local")
    p.add_argument("--simular", action="store_true", help="sin cámara, con una cara dibujada y salidas inventadas")
    a = p.parse_args()

    redes = buscar_redes(a.modelos, a.simular)
    if not redes:
        sys.exit(f"No hay ninguna red con network.rpk en {a.modelos}. En la Pi: bash pi_sensor.sh instalar")
    primera = next((r for r in redes if a.modelo in r["id"]), None)
    if primera is None:
        sys.exit(f"Ninguna red contiene «{a.modelo}». Hay: {', '.join(r['id'] for r in redes)}")

    lado = .62                                     # zona inicial: cuadrado centrado
    demo = Demo(redes, ((1 - lado * SENSOR[1] / SENSOR[0]) / 2, (1 - lado) / 2, lado), a.fps, a.simular)
    Pagina.demo = demo
    ThreadingHTTPServer.daemon_threads = True
    try:
        servidor = ThreadingHTTPServer(("0.0.0.0" if a.red else "127.0.0.1", a.puerto), Pagina)
    except OSError as e:
        sys.exit(f"No se puede usar el puerto {a.puerto} ({e}). Prueba con --puerto {a.puerto + 1}")
    print(f"Página en la propia Pi: http://localhost:{a.puerto}")
    if a.red:
        try:
            ips = [i for i in subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split() if ":" not in i]
        except OSError:
            ips = []
        print("Desde otro equipo de la red:", " o ".join(f"http://{i}:{a.puerto}" for i in ips) or "usa la IP de este equipo")
        print("Mientras esté en marcha, cualquiera de esa red puede ver el vídeo.")
    print("Ctrl+C para cerrar", flush=True)
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # al cerrar la terminal también se libera la cámara
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    threading.Thread(target=demo.iniciar, args=(primera,), daemon=True).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando la cámara…", flush=True)
    finally:
        demo.cerrar()
        servidor.server_close()


if __name__ == "__main__":
    main()
