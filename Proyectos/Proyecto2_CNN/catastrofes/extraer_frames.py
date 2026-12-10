"""Extraigo frames completos de los videos de catástrofes para el dataset.

Guardo un frame cada N (N >= 30), redimensionado completo (sin recortar) a
color. El nombre <clase>_<video>_<frame>.png me deja separar por video al entrenar.

Uso (desde la carpeta catastrofes):
    python extraer_frames.py videos dataset_videos --n 30
Espera videos/<clase>/<id>.mp4 y escribe dataset/<clase>/.
"""
import argparse
import os

import cv2

p = argparse.ArgumentParser()
p.add_argument("videos")
p.add_argument("salida")
p.add_argument("--n", type=int, default=30, help="frames entre imágenes")
p.add_argument("--ancho", type=int, default=28)
p.add_argument("--alto", type=int, default=21)
p.add_argument("--max-por-video", type=int, default=300,
               help="tope por video para que uno largo no domine su clase")
a = p.parse_args()
assert a.n >= 30, "N debe ser al menos 30"
assert a.ancho <= 40 and a.alto <= 40, "el máximo es 40x40"

for clase in sorted(d for d in os.listdir(a.videos) if os.path.isdir(os.path.join(a.videos, d))):
    destino = os.path.join(a.salida, clase)
    os.makedirs(destino, exist_ok=True)
    total, n_videos = 0, 0
    for f in sorted(os.listdir(os.path.join(a.videos, clase))):
        vid, ext = os.path.splitext(f)
        if ext.lower() not in (".mp4", ".webm", ".mkv", ".mov"):
            continue
        cap = cv2.VideoCapture(os.path.join(a.videos, clase, f))
        # Si el video es largo abro el paso para cubrirlo completo sin pasar el tope.
        paso = max(a.n, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // a.max_por_video)
        frame_num, guardadas = -1, 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_num += 1
            if frame_num % paso:
                continue
            im = cv2.resize(frame, (a.ancho, a.alto), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(destino, f"{clase}_{vid}_{frame_num:06d}.png"), im)
            guardadas += 1
        cap.release()
        if guardadas == 0:
            print(f"  no pude leer {f}")
        total += guardadas
        n_videos += guardadas > 0
    print(f"{clase}: {total} imágenes de {n_videos} videos")
