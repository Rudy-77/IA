"""Reconozco personas en tiempo real con la CNN ya entrenada (no reentreno).

Haar solo detecta y recorta el rostro; quien dice el nombre es la CNN.

Uso (desde la carpeta caras):
    python tiempo_real_caras.py                 # webcam
    python tiempo_real_caras.py video.mp4       # archivo de video
    python tiempo_real_caras.py 0 --umbral 0.8
    python tiempo_real_caras.py 0 --modelo resultados/c2_lr0.1_prep/modelo.keras
ESC para salir.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("fuente", nargs="?", default="0", help="0 para la webcam o ruta de video")
p.add_argument("--umbral", type=float, default=0.7,
               help="debajo de esta probabilidad muestro 'desconocido'")
p.add_argument("--modelo", default=None, help="por defecto modelo_caras.keras")
a = p.parse_args()

import tensorflow as tf

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, ".."))
from comun import TAM_CARA as TAM, preparar_cara

ruta_modelo = a.modelo or os.path.join(BASE, "modelo_caras.keras")
model = tf.keras.models.load_model(ruta_modelo)
# Busco cómo se entrenó: modelo_caras.json o el config.json de su carpeta de resultados.
config = {}
for ruta in (os.path.splitext(ruta_modelo)[0] + ".json",
             os.path.join(os.path.dirname(ruta_modelo), "config.json")):
    if os.path.exists(ruta):
        with open(ruta) as f:
            config = json.load(f)
        break
usa_prep = config.get("prep", False)
personas = config.get("clases")
if not personas:
    with open(os.path.join(BASE, "clases_caras.txt")) as f:
        personas = [l.strip() for l in f if l.strip()]
print(f"modelo: {ruta_modelo} | prep: {usa_prep} | clases: {personas}")
cascade = cv2.CascadeClassifier(os.path.join(BASE, "..", "haarcascade_frontalface_alt.xml"))
if cascade.empty():
    raise SystemExit("No encontré haarcascade_frontalface_alt.xml en Proyecto2_CNN/")

fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
cap = cv2.VideoCapture(fuente)
if not cap.isOpened():
    raise SystemExit(f"No pude abrir la fuente: {a.fuente}")

fallos = 0
while True:
    ret, frame = cap.read()
    if not ret:
        # La cámara de macOS tarda en arrancar, así que tolero lecturas fallidas.
        if isinstance(fuente, int) and fallos < 60:
            fallos += 1
            cv2.waitKey(50)
            continue
        break
    fallos = 0

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = cascade.detectMultiScale(gris, 1.2, 5, minSize=(60, 60))
    if len(rostros) > 0:
        # Preparo los recortes igual que en el dataset: gris, 40x40, prep si aplica, entre 255.
        lote = []
        for x, y, w, h in rostros:
            cara = cv2.resize(gris[y:y + h, x:x + w], (TAM, TAM), interpolation=cv2.INTER_AREA)
            lote.append(preparar_cara(cara) if usa_prep else cara)
        lote = np.array(lote)
        probs = model(lote[..., np.newaxis].astype("float32") / 255., training=False).numpy()
        for (x, y, w, h), pr in zip(rostros, probs):
            i = int(np.argmax(pr))
            if pr[i] >= a.umbral:
                texto, color = f"{personas[i]} {pr[i]:.0%}", (0, 255, 0)
            else:
                texto, color = f"desconocido {pr[i]:.0%}", (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, texto, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("CNN caras (ESC para salir)", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
