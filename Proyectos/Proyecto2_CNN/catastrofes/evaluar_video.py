"""Mido qué % del tiempo se mostraría la clase correcta en video.mp4, como lo vería el profe.

Paso cada frame por preparar_escena, promedio las probabilidades de los últimos N
frames y cuento por tramo cuándo la clase mostrada es la correcta (con el mismo
umbral que tiempo_real: debajo se mostraría "desconocido").
Si hay videos en videos_nuevos/<clase>/, también mido el acierto por video
(promedio de sus frames), separando los que el modelo no vio al entrenar.

Uso (desde la carpeta catastrofes):
    python evaluar_video.py resultados/v2_c3_lr0.01_e40_d0.25/modelo.keras
    python evaluar_video.py --todos
Guardo resultados/<name>/video.txt y la columna video de resultados/resumen.csv.
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, ".."))
from comun import preparar_escena

TRAMOS = [("incendio", 0, 18), ("tsunami", 18, 51), ("tornado", 51, 81),
          ("inundacion", 81, 111), ("terremoto", 111, 153)]
META = 0.60

p = argparse.ArgumentParser()
p.add_argument("modelos", nargs="*", help="rutas a modelo.keras")
p.add_argument("--todos", action="store_true", help="todos los resultados/*/modelo.keras")
p.add_argument("--video", default=os.path.join(BASE, "video.mp4"))
p.add_argument("--promedio", type=int, default=45, help="frames que promedio, como tiempo_real")
p.add_argument("--umbral", type=float, default=0.5, help="igual que tiempo_real")
p.add_argument("--videos-nuevos", default=os.path.join(BASE, "videos_nuevos"))
p.add_argument("--paso-nuevos", type=int, default=5, help="1 de cada N frames en videos_nuevos")
a = p.parse_args()

import tensorflow as tf

with open(os.path.join(BASE, "clases_catastrofes.txt")) as f:
    clases = [l.strip() for l in f if l.strip()]


def leer_frames(ruta, paso=1):
    # Decodifico una sola vez y guardo los frames preparados en un caché .npz.
    st = os.stat(ruta)
    cache = os.path.join(BASE, "cache_eval", f"{os.path.basename(ruta)}_{st.st_size}_{int(st.st_mtime)}_{paso}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"], float(z["fps"])
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i % paso == 0:
            frames.append(preparar_escena(frame))
        i += 1
    cap.release()
    X = np.array(frames, dtype=np.uint8)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, fps=fps)
    return X, fps


def promedio_movil(pr, n):
    # Igual que el deque de tiempo_real: cada frame promedia los últimos n (menos al inicio).
    c = np.cumsum(np.vstack([np.zeros((1, pr.shape[1])), pr]), axis=0)
    idx = np.arange(1, len(pr) + 1)
    ini = np.maximum(idx - n, 0)
    return (c[idx] - c[ini]) / (idx - ini)[:, None]


def predecir(model, X):
    return model.predict(X.astype("float32") / 255., batch_size=2048, verbose=0)


Xv, fps = leer_frames(a.video)
t = np.arange(len(Xv)) / fps
print(f"{os.path.basename(a.video)}: {len(Xv)} frames a {fps:.1f} fps ({t[-1]:.0f} s)")

nuevos = []
if os.path.isdir(a.videos_nuevos):
    for ruta in sorted(glob.glob(os.path.join(a.videos_nuevos, "*", "*.mp4"))):
        clase = os.path.basename(os.path.dirname(ruta))
        X, _ = leer_frames(ruta, a.paso_nuevos)
        if len(X) and clase in clases:
            nuevos.append((clase, os.path.splitext(os.path.basename(ruta))[0], X))
    print(f"videos_nuevos: {len(nuevos)} videos")

modelos = list(a.modelos)
if a.todos:
    modelos += sorted(glob.glob(os.path.join(BASE, "resultados", "*", "modelo.keras")))
if not modelos:
    raise SystemExit("Dame una ruta a modelo.keras o usa --todos")

resumen = os.path.join(BASE, "resultados", "resumen.csv")
for ruta_modelo in modelos:
    carpeta = os.path.dirname(os.path.abspath(ruta_modelo))
    es_resultado = os.path.dirname(carpeta) == os.path.join(BASE, "resultados")
    name = os.path.basename(carpeta) if es_resultado else os.path.basename(ruta_modelo)
    model = tf.keras.models.load_model(ruta_modelo)

    pr = promedio_movil(predecir(model, Xv), a.promedio)
    pred, conf = pr.argmax(1), pr.max(1)
    lineas = [f"{name} | promedio={a.promedio} umbral={a.umbral}",
              "clase        mostrada_correcta  argmax_correcta"]
    pasan, corto = 0, []
    for clase, ini, fin in TRAMOS:
        m = (t >= ini) & (t < fin)
        c = clases.index(clase)
        mostrada = np.mean((pred[m] == c) & (conf[m] >= a.umbral))
        arg = np.mean(pred[m] == c)
        pasan += mostrada > META
        corto.append(f"{clase[:3]}={mostrada * 100:.0f}")
        lineas.append(f"{clase:12} {mostrada:17.0%}  {arg:15.0%}")
    lineas.append(f"clases > {META:.0%}: {pasan}/{len(TRAMOS)} (el proyecto pide mínimo 3)")
    valor = f"{pasan}/{len(TRAMOS)} " + " ".join(corto)

    if nuevos:
        # Un video es "no visto" si sus frames quedaron en el test de ese modelo. Los
        # modelos sin test_archivos.txt se entrenaron antes de que existieran estos videos.
        test_txt = os.path.join(carpeta, "test_archivos.txt")
        vistos = None
        if os.path.exists(test_txt):
            with open(test_txt) as f:
                en_test = f.read()
            vistos = {v for _, v, _ in nuevos if f"_{v}_" not in en_test}
        lineas.append("\nvideos_nuevos (promedio de todos sus frames):")
        aciertos = {"no visto": [], "visto": []}
        por_clase = {}
        for clase, vid, X in nuevos:
            pv = predecir(model, X).mean(0)
            ok = int(pv.argmax()) == clases.index(clase)
            estado = "visto" if vistos is not None and vid in vistos else "no visto"
            aciertos[estado].append(ok)
            if estado == "no visto":
                por_clase.setdefault(clase, []).append(ok)
            lineas.append(f"  {clase:11} {vid:12} {estado:8} -> {clases[pv.argmax()]:10} {pv.max():.0%} {'OK' if ok else 'X'}")
        nv = aciertos["no visto"]
        resumen_nv = ", ".join(f"{c} {np.mean(v):.0%} ({sum(v)}/{len(v)})" for c, v in por_clase.items())
        lineas.append(f"acierto por video no visto: {np.mean(nv):.0%} ({sum(nv)}/{len(nv)}) | {resumen_nv}")
        if aciertos["visto"]:
            lineas.append(f"acierto por video visto al entrenar: {np.mean(aciertos['visto']):.0%} "
                          f"({sum(aciertos['visto'])}/{len(aciertos['visto'])})")
        valor += f" | vid_no_vistos={np.mean(nv) * 100:.0f}% ({len(nv)})"

    texto = "\n".join(lineas)
    print("\n" + texto)
    if es_resultado:
        with open(os.path.join(carpeta, "video.txt"), "w") as f:
            f.write(texto + "\n")
        with open(resumen) as f:
            filas = list(csv.reader(f))
        if "video" not in filas[0]:
            filas[0].append("video")
        col = filas[0].index("video")
        for fila in filas[1:]:
            if fila and fila[0] == name:
                fila += [""] * (col + 1 - len(fila))
                fila[col] = valor
        with open(resumen, "w", newline="") as f:
            csv.writer(f).writerows(filas)
