"""Extraigo rostros de un video para el dataset extra.

Guardo como máximo un rostro cada N frames (N >= 30). Si en el frame que toca
Haar no detecta cara, sigo con los siguientes y guardo el primero que la
tenga, así nunca quedan dos imágenes a menos de N frames.

Uso:
    python extraer_rostros.py ../../Rostros/videos/pau.mp4 pau
    python extraer_rostros.py ../../Rostros/videos/tony2.mp4 tony --n 30
"""
import argparse
import os

import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
HAAR = os.path.join(BASE, "..", "haarcascade_frontalface_alt.xml")

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("persona")
p.add_argument("--n", type=int, default=30, help="frames mínimos entre imágenes")
p.add_argument("--tam", type=int, default=40)
p.add_argument("--salida", default=os.path.join(BASE, "dataset_extra"))
a = p.parse_args()
assert a.n >= 30, "N debe ser al menos 30"

cascade = cv2.CascadeClassifier(HAAR)
if cascade.empty():
    raise SystemExit(f"No encontré {HAAR}")

carpeta = os.path.join(a.salida, a.persona)
os.makedirs(carpeta, exist_ok=True)
nombre = os.path.splitext(os.path.basename(a.video))[0]

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"No pude abrir {a.video}")

frame_num, ultimo, guardadas = -1, -a.n, 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    if frame_num - ultimo < a.n:
        continue
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lado = min(gris.shape[:2])
    rostros = cascade.detectMultiScale(gris, 1.1, 5, minSize=(lado // 8, lado // 8))
    if len(rostros) == 0:
        continue
    # Si hay varias caras me quedo con la más grande para no mezclar personas.
    x, y, w, h = max(rostros, key=lambda r: r[2] * r[3])
    roi = cv2.resize(gris[y:y + h, x:x + w], (a.tam, a.tam), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(carpeta, f"{nombre}_{frame_num:06d}.png"), roi)
    ultimo = frame_num
    guardadas += 1

cap.release()
print(f"{a.video}: {frame_num + 1} frames, {guardadas} rostros en {carpeta}")
