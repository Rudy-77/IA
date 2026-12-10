"""Reconozco personas en tiempo real con la CNN ya entrenada (no reentreno).

Haar solo detecta y recorta el rostro; quien dice el nombre es la CNN.

Uso (desde la carpeta caras):
    python tiempo_real_caras.py                 # webcam
    python tiempo_real_caras.py video.mp4       # archivo de video
    python tiempo_real_caras.py 0 --umbral 0.8
ESC para salir.
"""
import argparse
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("fuente", nargs="?", default="0", help="0 para la webcam o ruta de video")
p.add_argument("--umbral", type=float, default=0.7,
               help="debajo de esta probabilidad muestro 'desconocido'")
a = p.parse_args()

import tensorflow as tf

BASE = os.path.dirname(os.path.abspath(__file__))
TAM = 40
model = tf.keras.models.load_model(os.path.join(BASE, "modelo_caras.keras"))
with open(os.path.join(BASE, "clases_caras.txt")) as f:
    personas = [l.strip() for l in f if l.strip()]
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
        # Preparo los recortes igual que en el dataset: gris, 40x40, entre 255.
        lote = np.array([cv2.resize(gris[y:y + h, x:x + w], (TAM, TAM),
                                    interpolation=cv2.INTER_AREA) for x, y, w, h in rostros])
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
