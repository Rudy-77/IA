"""Copio un dataset (una subcarpeta por clase) redimensionando todo al mismo tamaño.
Los originales no se tocan.

Uso:
    python preparar_dataset.py ../Rostros/dataset caras/dataset --ancho 40 --alto 40 --gris
    python preparar_dataset.py ~/Downloads/datasetlocalcesare catastrofes/dataset --ancho 28 --alto 21
"""
import argparse
import os
import re

import cv2

EXT = re.compile(r"\.(jpg|jpeg|png|bmp|tiff)$", re.I)

p = argparse.ArgumentParser()
p.add_argument("origen")
p.add_argument("destino")
p.add_argument("--ancho", type=int, default=40)
p.add_argument("--alto", type=int, default=40)
p.add_argument("--gris", action="store_true")
a = p.parse_args()
assert a.ancho <= 40 and a.alto <= 40, "el máximo es 40x40"

origen = os.path.expanduser(a.origen)
for c in sorted(d for d in os.listdir(origen) if os.path.isdir(os.path.join(origen, d))):
    os.makedirs(os.path.join(a.destino, c), exist_ok=True)
    n = 0
    for f in sorted(os.listdir(os.path.join(origen, c))):
        if not EXT.search(f):
            continue
        im = cv2.imread(os.path.join(origen, c, f),
                        cv2.IMREAD_GRAYSCALE if a.gris else cv2.IMREAD_COLOR)
        if im is None:
            continue
        # Uso INTER_AREA porque al reducir conserva mejor los detalles.
        im = cv2.resize(im, (a.ancho, a.alto), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(a.destino, c, os.path.splitext(f)[0] + ".png"), im)
        n += 1
    print(f"{c}: {n}")
