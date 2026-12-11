"""Descarga el arte oficial de Bloodborne desde el wiki (links de Google Drive).

Uso:
    python scripts/descargar_arte.py            # baja todo lo que falte
    python scripts/descargar_arte.py --solo-indice
Se puede volver a lanzar: salta lo que ya está en raw/ y reintenta lo fallido.
"""
import argparse
import csv
import re
import time
from pathlib import Path

import gdown
import requests
from PIL import Image

URL = "https://www.bloodborne-wiki.com/2017/01/bloodborne-official-artworks.html"
RAIZ = Path(__file__).resolve().parent.parent
RAW = RAIZ / "raw"
INDICE = RAW / "indice.csv"
CAMPOS = ["numero", "titulo", "seccion", "id", "archivo", "estado"]


def seccion(num):
    # los rangos son los que anuncia la página del wiki
    if num <= 171:
        return "Main Game"
    if num <= 197:
        return "Chalice Dungeons"
    if num <= 227:
        return "The Old Hunters"
    return "Extra"


def extraer_indice():
    """Devuelve una fila por ID único con su número y título."""
    html = requests.get(URL, timeout=60).text
    filas, vistos = [], set()
    # cada fila de la tabla es: <td>número</td><td>links con título</td>
    for num, celda in re.findall(
        r"<td[^>]*>\s*(\d{3})\s*</td>\s*<td[^>]*>(.*?)</td>", html, flags=re.S
    ):
        for id_, titulo in re.findall(
            r'drive\.google\.com/file/d/([\w-]+)[^"]*"[^>]*>(.*?)</a>', celda, flags=re.S
        ):
            if id_ in vistos:
                continue
            vistos.add(id_)
            titulo = re.sub(r"<[^>]+>", "", titulo).strip() or "sin titulo"
            filas.append({"numero": int(num), "titulo": titulo, "seccion": seccion(int(num)),
                          "id": id_, "archivo": "", "estado": "pendiente"})
    return filas


def cargar_previo():
    if not INDICE.exists():
        return {}
    with open(INDICE, encoding="utf8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def guardar(filas):
    with open(INDICE, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(filas)


def poner_extension(ruta):
    """gdown deja el archivo sin extensión: aquí la deduzco con Pillow."""
    ruta = Path(ruta)
    try:
        with Image.open(ruta) as im:
            ext = (im.format or "").lower().replace("jpeg", "jpg")
    except Exception:
        return ruta  # no es imagen, lo dejo igual
    nueva = ruta.with_suffix("." + ext) if ext else ruta
    if nueva != ruta:
        ruta.rename(nueva)
    return nueva


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-indice", action="store_true")
    ap.add_argument("--pausa", type=float, default=4.0, help="segundos entre descargas")
    ap.add_argument("--max-fallos", type=int, default=8, help="fallos seguidos antes de parar")
    a = ap.parse_args()

    RAW.mkdir(exist_ok=True)
    filas = extraer_indice()
    previo = cargar_previo()
    # conservo el estado de corridas anteriores
    for r in filas:
        if r["id"] in previo:
            r["archivo"], r["estado"] = previo[r["id"]]["archivo"], previo[r["id"]]["estado"]
    print(f"{len(filas)} IDs únicos en la página")
    guardar(filas)
    if a.solo_indice:
        return

    for r in filas:
        if r["estado"] == "ok" and r["archivo"] and (RAW / r["archivo"]).exists():
            r["archivo"] = poner_extension(RAW / r["archivo"]).name
    seguidos = 0
    for r in filas:
        if r["estado"] == "ok" and r["archivo"] and (RAW / r["archivo"]).exists():
            continue
        # gdown deduce la extensión; guardo con el número y el ID para no chocar
        destino = RAW / f"{r['numero']:03d}_{r['id']}"
        try:
            ruta = gdown.download(id=r["id"], output=str(destino) + ".", quiet=True)
        except Exception as e:  # cuota, permisos, etc.
            ruta = None
            r["estado"] = "error: " + str(e).splitlines()[0][:80]
        if ruta and Path(ruta).exists():
            r["archivo"], r["estado"] = poner_extension(ruta).name, "ok"
            seguidos = 0
        else:
            if r["estado"] in ("pendiente", "ok"):
                r["estado"] = "error"
            seguidos += 1
        print(f"{r['numero']:03d} {r['titulo'][:40]:40} {r['estado']}")
        guardar(filas)
        if seguidos >= a.max_fallos:
            print("Demasiados fallos seguidos: probablemente cuota de Drive. Reintenta más tarde.")
            break
        time.sleep(a.pausa)

    ok = sum(r["estado"] == "ok" for r in filas)
    print(f"Descargadas: {ok}/{len(filas)}")


if __name__ == "__main__":
    main()
