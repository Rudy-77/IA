import os
import sys
import random

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import export_text, plot_tree

import juego_pygame_esquivar_centro as jg

BASE = os.path.dirname(os.path.abspath(__file__))
FRAMES = 2700  # 60 s a 45 fps
SEMILLAS = [1, 2, 3, 4, 5]
INI = "<!-- RESULTADOS -->"
FIN = "<!-- /RESULTADOS -->"


def cargar(g: jg.Juego, ruta: str) -> None:
    df = pd.read_csv(ruta)
    g.n_pelotas = sum(c.endswith("_dist") for c in df.columns) - 1
    g._reset_estado_juego()
    campos = jg.Sample.__dataclass_fields__.keys()
    for fila in df.to_dict("records"):
        g.datos.append(jg.Sample(**{c: fila.get(c, 0) for c in campos}))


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


def main() -> None:
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "datos_esquivar.csv")
    g = jg.Juego()
    cargar(g, ruta)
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
        f"Dataset: {len(g.datos)} frames, {g.n_pelotas} pelota(s). "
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
