import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
NOMBRES = ["quieto", "arriba", "arr-der", "derecha", "abj-der", "abajo", "abj-izq", "izquierda", "arr-izq"]


def main() -> None:
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "datos_esquivar.csv")
    df = pd.read_csv(ruta)
    out = os.path.join(BASE, "graficas")
    os.makedirs(out, exist_ok=True)

    # las distancias ya no son entradas, las calculo solo para graficar
    for pre in ("ball1", "ball2", "rojo"):
        df[f"{pre}_dist"] = np.hypot(df[f"{pre}_dx"], df[f"{pre}_dy"])
    dist_cols = ["ball1_dist", "ball2_dist", "rojo_dist"]

    # distribución de acciones
    cuentas = df["accion"].value_counts().reindex(range(9), fill_value=0)
    plt.figure(figsize=(8, 4))
    plt.bar(NOMBRES, cuentas.values, color="steelblue")
    plt.title("Distribución de acciones")
    plt.ylabel("frames")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "acciones.png"), dpi=120)
    plt.close()

    # distancias a pelotas y al rojo
    plt.figure(figsize=(8, 4))
    for c in dist_cols:
        plt.hist(df[c], bins=40, alpha=0.5, label=c)
    plt.title("Distancias al jugador")
    plt.xlabel("píxeles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "distancias.png"), dpi=120)
    plt.close()

    # dónde estuvo el jugador
    plt.figure(figsize=(6, 4.5))
    plt.hist2d(df["jugador_x"], df["jugador_y"], bins=30, cmap="magma")
    plt.gca().invert_yaxis()
    plt.colorbar(label="frames")
    plt.title("Posición del jugador")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "posicion_jugador.png"), dpi=120)
    plt.close()

    # distancia al peligro más cercano según la acción
    df["dist_min"] = df[dist_cols].replace(0, np.nan).min(axis=1)
    datos = [df.loc[df["accion"] == a, "dist_min"].dropna().values for a in range(9)]
    plt.figure(figsize=(8, 4))
    plt.boxplot([d if len(d) else [np.nan] for d in datos], tick_labels=NOMBRES)
    plt.title("Distancia al peligro más cercano por acción")
    plt.ylabel("píxeles")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "dist_min_por_accion.png"), dpi=120)
    plt.close()

    # correlación entre entradas
    entradas = df.drop(columns=["move_dx", "move_dy", "accion", "dist_min"] + dist_cols)
    corr = entradas.corr().values
    plt.figure(figsize=(8, 7))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(entradas.columns)), entradas.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(entradas.columns)), entradas.columns, fontsize=7)
    plt.colorbar()
    plt.title("Correlación entre entradas")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "correlacion.png"), dpi=120)
    plt.close()

    print(f"{len(df)} filas; gráficas en {out}")
    print(cuentas.rename(index=dict(enumerate(NOMBRES))).to_string())


if __name__ == "__main__":
    main()
