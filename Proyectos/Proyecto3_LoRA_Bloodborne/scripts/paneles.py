"""Detecta los paneles de arte dentro de una página escaneada del libro.

Los fondos del libro son lisos (negro, blanco o rojo oscuro) y el arte tiene
textura, así que busco zonas con desviación local alta y saco su caja.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def paneles(ruta, escala=4, umbral=5.0, area_min=0.03):
    """Devuelve cajas (x0, y0, x1, y1) en fracciones 0-1, de mayor a menor área."""
    im = Image.open(ruta).convert("L")
    w, h = im.size
    g = np.asarray(im.resize((w // escala, h // escala)), dtype=np.float32)
    media = ndi.uniform_filter(g, 5)
    var = ndi.uniform_filter(g * g, 5) - media * media
    mask = np.sqrt(np.clip(var, 0, None)) > umbral
    mask = ndi.binary_closing(mask, iterations=6)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, iterations=3)
    lab, n = ndi.label(mask)
    H, W = g.shape
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        ys, xs = sl
        caja = (xs.start / W, ys.start / H, xs.stop / W, ys.stop / H)
        area = (caja[2] - caja[0]) * (caja[3] - caja[1])
        if area >= area_min:
            out.append((area, caja))
    out.sort(reverse=True)
    return [c for _, c in out]
