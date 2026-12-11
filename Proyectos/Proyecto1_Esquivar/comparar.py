import os
import sys
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import export_text, plot_tree

import juego_pygame_esquivar_centro as jg

BASE = os.path.dirname(os.path.abspath(__file__))
FRAMES = 2700  # 60 s a 45 fps
SEMILLAS = [1, 2, 3, 4, 5]
INI = "<!-- RESULTADOS -->"
FIN = "<!-- /RESULTADOS -->"


def cargar(g: jg.Juego, ruta: str) -> None:
    df = pd.read_csv(ruta)
    if list(df.columns) != jg.COLUMNAS_CSV:
        raise SystemExit("El CSV no tiene las 12 entradas de esta versión. Graba uno nuevo con M y C.")
    g._reset_estado_juego()
    for fila in df.to_dict("records"):
        g.datos.append(jg.Sample(**fila))


def jugar_auto(g: jg.Juego, modelo: str, semilla: int) -> int:
    g.modelo_auto = modelo
    random.seed(semilla)
    g._reset_estado_juego()
    for _ in range(FRAMES):
        g.move_dx, g.move_dy = g.decision_auto()
        g.mover_jugador(g.move_dx, g.move_dy)
        g.mover_pelotas()
        g.mover_rojo()
        g.revisar_golpes()
    return g.golpes


CAPAS = [(8, 8), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32), (64, 64)]


def probar_capas(g: jg.Juego) -> None:
    # entreno la red con cada configuración y la pongo a jugar con las mismas semillas
    X = np.array([[getattr(s, c) for c in jg.ENTRADAS] for s in g.datos])
    y = np.array([s.accion for s in g.datos])
    k = int(len(y) * 0.8)
    g.cols = list(jg.ENTRADAS)
    g.modelo_entrenado = True
    print("capas      exactitud_bloques  golpes_por_semilla  total")
    for capas in CAPAS:
        sc = StandardScaler().fit(X[:k])
        red = MLPClassifier(capas, alpha=jg.ALPHA, max_iter=500, random_state=42).fit(sc.transform(X[:k]), y[:k])
        acc = red.score(sc.transform(X[k:]), y[k:])
        sc = StandardScaler().fit(X)
        g.modelos["mlp"] = (sc, MLPClassifier(capas, alpha=jg.ALPHA, max_iter=500, random_state=42).fit(sc.transform(X), y))
        golpes = [jugar_auto(g, "mlp", s) for s in SEMILLAS]
        print(f"{str(capas):10} {acc:17.3f}  {str(golpes):18}  {sum(golpes)}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ruta = args[0] if args else os.path.join(BASE, "datos_esquivar.csv")
    g = jg.Juego()
    cargar(g, ruta)
    if "--capas" in sys.argv:
        probar_capas(g)
        return
    ok, info = g.entrenar_modelo()
    if not ok:
        print(info)
        return
    print(info)

    res = {m: [jugar_auto(g, m, s) for s in SEMILLAS] for m in ("mlp", "arbol")}
    for m, v in res.items():
        print(m, v, sum(v))

    # exporto el árbol para el reporte
    arbol = g.modelos["arbol"][1]
    with open(os.path.join(BASE, "arbol.txt"), "w", encoding="utf-8") as f:
        f.write(export_text(arbol, feature_names=g.cols, max_depth=6))
    os.makedirs(os.path.join(BASE, "graficas"), exist_ok=True)
    plt.figure(figsize=(24, 10))
    plot_tree(arbol, feature_names=g.cols, max_depth=3, filled=True, fontsize=7)
    plt.savefig(os.path.join(BASE, "graficas", "arbol.png"), dpi=110)
    plt.close()

    filas = ["| Semilla | Red neuronal (MLP) | Árbol de decisión |", "|---|---|---|"]
    for i, s in enumerate(SEMILLAS):
        filas.append(f"| {s} | {res['mlp'][i]} | {res['arbol'][i]} |")
    filas.append(f"| **Total** | **{sum(res['mlp'])}** | **{sum(res['arbol'])}** |")
    texto = (
        f"Dataset: {len(g.datos)} frames, 2 pelotas + el rojo, 12 entradas. "
        f"Exactitud en el 20 % de prueba: {info.replace(chr(10), '; ')}.\n\n"
        f"Golpes (`golpes=`) en modo automático, {FRAMES} frames por partida "
        f"(60 s a 45 fps), mismas semillas para los dos modelos:\n\n" + "\n".join(filas) + "\n"
    )

    readme = os.path.join(BASE, "README.md")
    with open(readme, encoding="utf-8") as f:
        md = f.read()
    a, b = md.index(INI) + len(INI), md.index(FIN)
    with open(readme, "w", encoding="utf-8") as f:
        f.write(md[:a] + "\n" + texto + md[b:])
    print("README.md actualizado")


if __name__ == "__main__":
    main()
