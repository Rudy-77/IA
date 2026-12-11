"""Prepara el dataset: recorta el arte de las páginas del libro a 512x512 jpg.

Las originales son páginas de libro (con márgenes y rótulos), así que un recorte
central de la página completa no sirve. Aquí hago esto con cada página elegida:
  1. Detecto el panel de arte (paneles.py).
  2. Me quedo con una sub-región si hace falta (quitar rótulos o paneles chicos).
  3. Saco cuadrados de 512x512 del lado corto; si el panel es muy panorámico
     saco 2 recortes (izquierda y derecha).
Uso:  python scripts/preparar_dataset.py
"""
import csv
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paneles import paneles  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RAW, SALIDA = RAIZ / "raw", RAIZ / "dataset"
LADO = 512
PANORAMICA = 2.0  # si ancho/alto pasa de esto, saco 2 recortes

# numero de imagen -> sub-caja (x0, y0, x1, y1) relativa al panel detectado.
# None = uso el panel completo. Con prefijo "P" la caja es relativa a la página
# (cuando el detector no encuentra bien el panel).
ESCENAS = {
    2: None, 14: (0, 0.15, 1, 1), 17: None, 18: None, 22: None, 24: None, 32: (0.05, 0, 0.64, 0.92),
    34: (0, 0, 0.6, 0.53), 36: None, 38: None, 45: (0, 0, 1, 0.45),
    48: (0, 0, 1, 0.86), 50: None, 52: None, 64: (0.22, 0, 1, 1), 66: None, 70: None, 74: None,
    76: (0, 0, 1, 0.9), 78: None, 80: (0, 0, 1, 0.95), 88: None, 90: None,
    94: (0, 0, 1, 0.6), 96: None, 98: (0, 0, 1, 0.92), 106: None, 108: None,
    110: None, 112: None, 122: None, 126: None, 128: (0, 0.08, 0.7, 0.7), 130: None, 137: (0, 0, 1, 0.92),
    138: (0, 0, 1, 0.84), 140: None, 148: (0, 0.13, 1, 1), 150: (0, 0, 1, 0.6), 152: None,
    160: None, 162: None, 164: None, 198: None, 201: None, 202: None, 206: (0.3, 0, 1, 1),
    212: (0, 0, 1, 0.55), 214: (0, 0, 0.62, 0.6), 216: None,
}
CRIATURAS = {
    51: (0, 0.15, 0.75, 1), 144: (0, 0, 0.94, 1), 60: (0, 0.08, 1, 1),
    72: (0, 0.05, 1, 1), 168: (0, 0.15, 1, 1),
}


def trim(im, max_frac=0.04):
    """Quito bordes casi lisos (franjas de rótulos o márgenes) hasta un tope."""
    g = im.convert("L")
    w, h = g.size
    import numpy as np
    a = np.asarray(g, dtype=np.float32)

    def plano(v):
        return np.mean(np.abs(v - np.median(v)) < 12) > 0.92

    t = b = l = r = 0
    while t < h * max_frac and plano(a[t]):
        t += 1
    while b < h * max_frac and plano(a[h - 1 - b]):
        b += 1
    while l < w * max_frac and plano(a[:, l]):
        l += 1
    while r < w * max_frac and plano(a[:, w - 1 - r]):
        r += 1
    # además de los bordes lisos, quito 1.5 % por lado para evitar restos de marco
    mx, my = int(w * 0.015), int(h * 0.015)
    return im.crop((l + mx, t + my, w - r - mx, h - b - my))


def cuadrar(im):
    """Para criaturas: en vez de cortar al sujeto, lo centro en un lienzo cuadrado del color del fondo."""
    import numpy as np
    a = np.asarray(im)
    borde = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    fondo = tuple(int(v) for v in np.median(borde, axis=0))
    s = max(im.size)
    lienzo = Image.new("RGB", (s, s), fondo)
    lienzo.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return lienzo


def recortes(im):
    """Cuadrados del lado corto: 1 al centro o 2 (izq/der) si es panorámica."""
    w, h = im.size
    s = min(w, h)
    if w / h > PANORAMICA:
        cajas = [(0, 0, s, s), (w - s, 0, w, s)]
    elif w >= h:
        x = (w - s) // 2
        cajas = [(x, 0, x + s, s)]
    else:
        y = (h - s) // 2
        cajas = [(0, y, s, y + s)]
    return [im.crop(c).resize((LADO, LADO), Image.LANCZOS) for c in cajas], s


def main():
    SALIDA.mkdir(exist_ok=True)
    for viejo in SALIDA.glob("bb*.jpg"):
        viejo.unlink()
    indice = {int(r["numero"]): r for r in csv.DictReader(open(RAW / "indice.csv", encoding="utf8"))
              if r["seccion"] in ("Main Game", "The Old Hunters")}
    elegidas = [(n, c, "escena") for n, c in ESCENAS.items()] + [(n, c, "criatura") for n, c in CRIATURAS.items()]
    elegidas.sort(key=lambda t: (t[2] != "escena", t[0]))  # primero escenas, luego criaturas

    filas, k = [], 0
    for numero, sub, tipo in elegidas:
        r = indice[numero]
        ruta = RAW / r["archivo"]
        im = Image.open(ruta).convert("RGB")
        w, h = im.size
        x0, y0, x1, y1 = paneles(ruta)[0]
        px0, py0, px1, py1 = x0 * w, y0 * h, x1 * w, y1 * h
        if sub:
            bw, bh = px1 - px0, py1 - py0
            px0, py0, px1, py1 = (px0 + sub[0] * bw, py0 + sub[1] * bh,
                                  px0 + sub[2] * bw, py0 + sub[3] * bh)
        panel = trim(im.crop((int(px0), int(py0), int(px1), int(py1))))
        if tipo == "criatura":
            cuadros, lado = [cuadrar(panel).resize((LADO, LADO), Image.LANCZOS)], min(panel.size)
        else:
            cuadros, lado = recortes(panel)
        if lado < LADO:
            print(f"aviso: {numero} {r['titulo']} tiene lado corto {lado} < {LADO}")
        for i, c in enumerate(cuadros):
            k += 1
            nombre = f"bb{k:02d}.jpg"
            c.save(SALIDA / nombre, quality=92)
            filas.append({"archivo": nombre, "tipo": tipo, "numero_original": numero,
                          "titulo_original": r["titulo"], "seccion": r["seccion"],
                          "original": r["archivo"], "recorte": ["unico", "izq", "der"][0 if len(cuadros) == 1 else i + 1]})
    with open(SALIDA / "fuentes.csv", "w", newline="", encoding="utf8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(filas[0]))
        w_.writeheader()
        w_.writerows(filas)
    print(f"{k} imágenes en {SALIDA}")


if __name__ == "__main__":
    main()
