"""Reviso un dataset (una subcarpeta por clase): conteo, tamaños, canales,
duplicados exactos y casi idénticos, y desbalance.

Uso:
    python revisar_datasets.py ../Rostros/dataset
    python revisar_datasets.py ~/Downloads/datasetlocalcesare --por-video
"""
import argparse
import hashlib
import os
import re
from collections import Counter, defaultdict

from PIL import Image

EXT = re.compile(r"\.(jpg|jpeg|png|bmp|tiff)$", re.I)

p = argparse.ArgumentParser()
p.add_argument("carpeta")
p.add_argument("--por-video", action="store_true",
               help="agrupo por el id de video del nombre <clase>_<video>_<frame>")
a = p.parse_args()
raiz = os.path.expanduser(a.carpeta)


def ahash(im):
    # Hash promedio 8x8: si dos imágenes lo comparten, son casi idénticas.
    g = im.convert("L").resize((8, 8), Image.BILINEAR)
    px = list(g.tobytes())
    m = sum(px) / 64
    return sum(1 << i for i, v in enumerate(px) if v > m)


clases = sorted(d for d in os.listdir(raiz) if os.path.isdir(os.path.join(raiz, d)))
md5_global = {}
conteos = {}
for c in clases:
    archivos = sorted(f for f in os.listdir(os.path.join(raiz, c)) if EXT.search(f))
    tam, modos, videos = Counter(), Counter(), Counter()
    md5s, hashes = Counter(), Counter()
    cruzados, ilegibles = 0, 0
    for f in archivos:
        ruta = os.path.join(raiz, c, f)
        with open(ruta, "rb") as fh:
            dig = hashlib.md5(fh.read()).hexdigest()
        md5s[dig] += 1
        if md5_global.setdefault(dig, c) != c:
            cruzados += 1
        try:
            with Image.open(ruta) as im:
                tam[im.size] += 1
                modos[im.mode] += 1
                hashes[ahash(im)] += 1
        except OSError:
            ilegibles += 1
        if a.por_video:
            partes = os.path.splitext(f)[0].split("_")
            videos["_".join(partes[1:-1])] += 1
    conteos[c] = len(archivos)
    exactos = sum(n - 1 for n in md5s.values() if n > 1)
    casi = sum(n - 1 for n in hashes.values() if n > 1)
    print(f"\n[{c}] {len(archivos)} imágenes")
    print("  tamaños (ancho x alto):", ", ".join(f"{w}x{h}: {n}" for (w, h), n in tam.most_common(5)))
    print("  modos:", dict(modos))
    print(f"  duplicados exactos: {exactos} | casi idénticos (aHash 8x8): {casi}"
          f" | repetidos en otra clase: {cruzados} | ilegibles: {ilegibles}")
    if a.por_video:
        v = list(videos.values())
        print(f"  videos de origen: {len(videos)} | imágenes por video: min {min(v)}, max {max(v)}")

mx, mn = max(conteos.values()), min(conteos.values())
print(f"\nTotal: {sum(conteos.values())} | clases: {len(clases)} | "
      f"desbalance (máx/mín): {mx / mn:.2f}")
