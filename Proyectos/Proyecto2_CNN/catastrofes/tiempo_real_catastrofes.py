"""Reconozco catástrofes en tiempo real con la CNN ya entrenada (no reentreno).

La CNN ve la escena completa: redimensiono todo el frame a 28x21 a color.

Uso (desde la carpeta catastrofes):
    python tiempo_real_catastrofes.py video.mp4
    python tiempo_real_catastrofes.py 0                  # webcam
    python tiempo_real_catastrofes.py video.mp4 --umbral 0.6 --suavizado 15
    python tiempo_real_catastrofes.py video.mp4 --modelo resultados/<name>/modelo.keras
ESC para salir.
"""
import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("fuente", nargs="?", default="0", help="0 para la webcam o ruta de video")
p.add_argument("--umbral", type=float, default=0.5,
               help="debajo de esta probabilidad muestro 'desconocido'")
p.add_argument("--suavizado", type=int, default=15,
               help="promedio las probabilidades de los últimos N frames (1 = sin promedio)")
p.add_argument("--modelo", default=None, help="por defecto modelo_catastrofes.keras")
a = p.parse_args()

import tensorflow as tf

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, ".."))
from comun import preparar_escena

model = tf.keras.models.load_model(a.modelo or os.path.join(BASE, "modelo_catastrofes.keras"))
with open(os.path.join(BASE, "clases_catastrofes.txt")) as f:
    clases = [l.strip() for l in f if l.strip()]

fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
cap = cv2.VideoCapture(fuente)
if not cap.isOpened():
    raise SystemExit(f"No pude abrir la fuente: {a.fuente}")

ultimas = deque(maxlen=max(a.suavizado, 1))
fallos = 0
while True:
    ret, frame = cap.read()
    if not ret:
        if isinstance(fuente, int) and fallos < 60:
            fallos += 1
            cv2.waitKey(50)
            continue
        break
    fallos = 0

    # Mismo preprocesado que el entrenamiento: frame completo a 28x21 en BGR.
    x = preparar_escena(frame)
    pr = model(x[np.newaxis].astype("float32") / 255., training=False).numpy()[0]
    # Promedio unos frames para que la etiqueta no brinque en cada cuadro.
    ultimas.append(pr)
    pr = np.mean(ultimas, axis=0)
    i = int(np.argmax(pr))
    if pr[i] >= a.umbral:
        texto, color = f"{clases[i]} {pr[i]:.0%}", (0, 255, 0)
    else:
        texto, color = f"desconocido ({clases[i]} {pr[i]:.0%})", (0, 0, 255)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 45), (0, 0, 0), -1)
    cv2.putText(frame, texto, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.imshow("CNN catastrofes (ESC para salir)", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
