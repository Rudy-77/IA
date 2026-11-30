"""Completo cada clase hasta --meta imágenes con aumento de datos sencillo:
giro horizontal, brillo/contraste, zoom con recorte, rotación y desplazamiento
pequeños. Cuento lo que ya hay en todas las --fuentes y solo genero lo que falta
en --salida/<clase>/aug_<n>__<original>.png, así sé de qué imagen salió cada
una y no mezclo copias de una misma foto entre entrenamiento y prueba.
Si lo vuelvo a correr no duplica.

Uso:
    python aumentar.py --fuentes caras/dataset caras/dataset_extra --salida caras/dataset_extra --meta 5000
"""
import argparse
import os
import re

import cv2
import numpy as np

EXT = re.compile(r"\.(jpg|jpeg|png|bmp|tiff)$", re.I)

p = argparse.ArgumentParser()
p.add_argument("--fuentes", nargs="+", required=True)
p.add_argument("--salida", required=True)
p.add_argument("--meta", type=int, default=5000)
p.add_argument("--rotacion", type=float, default=10, help="grados máximos")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
rng = np.random.default_rng(a.seed)


def aumentar(im):
    h, w = im.shape[:2]
    if rng.random() < 0.5:
        im = cv2.flip(im, 1)
    # Zoom de 1.0 a 1.15, rotación y desplazamiento en una sola transformación.
    z = rng.uniform(1.0, 1.15)
    ang = rng.uniform(-a.rotacion, a.rotacion)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, z)
    M[:, 2] += rng.uniform(-0.08, 0.08, 2) * (w, h)
    im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    alfa, beta = rng.uniform(0.7, 1.3), rng.uniform(-30, 30)
    return cv2.convertScaleAbs(im, alpha=alfa, beta=beta)


clases = sorted({c for f in a.fuentes if os.path.isdir(f)
                 for c in os.listdir(f) if os.path.isdir(os.path.join(f, c))})
for c in clases:
    todas, originales = 0, []
    for f in a.fuentes:
        d = os.path.join(f, c)
        if not os.path.isdir(d):
            continue
        for n in os.listdir(d):
            if EXT.search(n):
                todas += 1
                if not n.startswith("aug_"):
                    originales.append(os.path.join(d, n))
    falta = a.meta - todas
    destino = os.path.join(a.salida, c)
    os.makedirs(destino, exist_ok=True)
    hechas = len([n for n in os.listdir(destino) if n.startswith("aug_")])
    for i in range(max(falta, 0)):
        ruta = originales[rng.integers(len(originales))]
        im = cv2.imread(ruta, cv2.IMREAD_UNCHANGED)
        orig = os.path.splitext(os.path.basename(ruta))[0]
        cv2.imwrite(os.path.join(destino, f"aug_{hechas + i:05d}__{orig}.png"), aumentar(im))
    print(f"{c}: había {todas}, generé {max(falta, 0)}, total {max(todas, a.meta)}")
