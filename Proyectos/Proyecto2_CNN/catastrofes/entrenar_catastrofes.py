"""Entreno la CNN de catástrofes con la estructura de Sports.

Uso (desde la carpeta catastrofes):
    python entrenar_catastrofes.py --name c1_lr1e-3 --lr 1e-3 --conv 1
    python entrenar_catastrofes.py --name c1_d128 --conv 1 --dense 128 --dropout 0.3 --lr 0.1 --epochs 100

Guardo en resultados/<name>/ las curvas, la matriz de confusión, el
classification_report y el modelo, y agrego una fila a resultados/resumen.csv.
Con --guardar también dejo modelo_catastrofes.keras y clases_catastrofes.txt para el
tiempo real.
"""
import argparse
import csv
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from comun import ESCENA, preparar_escena

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--conv", type=int, default=1, choices=[1, 2, 3])
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=42, help="semilla de los pesos y del orden de entrenamiento")
p.add_argument("--split-seed", type=int, default=42,
               help="semilla de la selección y la división; la dejo fija para comparar con el mismo test")
p.add_argument("--dropout", type=float, default=0.5, help="dropout de los bloques conv")
p.add_argument("--dense", type=int, default=32, help="neuronas de la capa densa")
p.add_argument("--guardar", action="store_true")
p.add_argument("--max-por-clase", type=int, default=10000)
a = p.parse_args()

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, LeakyReLU, Input

tf.keras.utils.set_random_seed(a.seed)
BASE = os.path.dirname(os.path.abspath(__file__))
# Orden de preferencia al llenar cada clase: videos nuevos, mis originales y al final el aumento.
CARPETAS = [os.path.join(BASE, d) for d in ("dataset_videos", "dataset", "dataset_extra")]
OUT = os.path.join(BASE, "resultados", a.name)
ANCHO, ALTO = ESCENA
os.makedirs(OUT, exist_ok=True)


def grupo(nombre):
    # Agrupo por video de origen (<clase>_<video>_<frame>) para que cuadros del
    # mismo video no queden en entrenamiento y prueba. Una aumentada va con su original.
    nombre = re.sub(r"^aug_\d+__", "", os.path.splitext(nombre)[0])
    return nombre.split("_", 1)[1].rsplit("_", 1)[0]


rng = np.random.default_rng(a.split_seed)
DATASET = os.path.join(BASE, "dataset")
clases = sorted(d for d in os.listdir(DATASET) if os.path.isdir(os.path.join(DATASET, d)))
images, labels, grupos, rutas = [], [], [], []
for idx, clase in enumerate(clases):
    n = 0
    for carpeta in CARPETAS:
        d = os.path.join(carpeta, clase)
        if not os.path.isdir(d):
            continue
        archivos = sorted(f for f in os.listdir(d) if re.search(r"\.(jpg|jpeg|png|bmp|tiff)$", f, re.I))
        for f in rng.permutation(archivos):
            if n >= a.max_por_clase:
                break
            im = cv2.imread(os.path.join(d, f), cv2.IMREAD_COLOR)
            if im is not None:
                images.append(preparar_escena(im))
                labels.append(idx)
                grupos.append(f"{clase}/{grupo(f)}")
                rutas.append(os.path.relpath(os.path.join(d, f), BASE))
                n += 1
        print("leído", clase, os.path.basename(carpeta), n)

X = np.array(images, dtype=np.uint8)
y = np.array(labels)
grupos = np.array(grupos)
rutas = np.array(rutas)
nClasses = len(clases)
print("Clases:", dict(enumerate(clases)), "| imágenes:", len(X))

# 80/20 entrenamiento/prueba y luego 80/20 entrenamiento/validación. Uso un
# pliegue de 5 por grupos (videos), así cada clase conserva su proporción.
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.split_seed)
tr, te = next(sgkf.split(X, y, grupos))
train_X, test_X, train_Y, test_Y = X[tr], X[te], y[tr], y[te]
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=13)
tr2, va = next(sgkf.split(train_X, train_Y, grupos[tr]))

train_X = train_X.astype("float32") / 255.
test_X = test_X.astype("float32") / 255.
train_Y_one_hot = to_categorical(train_Y, nClasses)
test_Y_one_hot = to_categorical(test_Y, nClasses)
valid_X, valid_label = train_X[va], train_Y_one_hot[va]
train_X, train_label = train_X[tr2], train_Y_one_hot[tr2]
print("train", train_X.shape, "valid", valid_X.shape, "test", test_X.shape)

INIT_LR = a.lr
epochs = a.epochs
batch_size = a.batch

model = Sequential([Input(shape=(ALTO, ANCHO, 3))])
for i in range(a.conv):
    model.add(Conv2D(32 * 2 ** i, kernel_size=(3, 3), activation="linear", padding="same"))
    model.add(LeakyReLU(negative_slope=0.1))
    model.add(MaxPooling2D((2, 2), padding="same"))
    model.add(Dropout(a.dropout))
model.add(Flatten())
model.add(Dense(a.dense, activation="linear"))
model.add(LeakyReLU(negative_slope=0.1))
model.add(Dropout(0.5))
model.add(Dense(nClasses, activation="softmax"))
model.summary()
model.compile(loss="categorical_crossentropy",
              optimizer=tf.keras.optimizers.SGD(learning_rate=INIT_LR), metrics=["accuracy"])

t0 = time.time()
train = model.fit(train_X, train_label, batch_size=batch_size, epochs=epochs, verbose=2,
                  validation_data=(valid_X, valid_label))
seg = time.time() - t0
model.save(os.path.join(OUT, "modelo.keras"))
with open(os.path.join(OUT, "test_archivos.txt"), "w") as f:
    f.write("\n".join(rutas[te]) + "\n")

test_loss, test_acc = model.evaluate(test_X, test_Y_one_hot, verbose=0)
pred = np.argmax(model.predict(test_X, verbose=0), axis=1)
rep = classification_report(test_Y, pred, target_names=clases, digits=3)
rep_d = classification_report(test_Y, pred, target_names=clases, output_dict=True)
print(rep)
with open(os.path.join(OUT, "reporte.txt"), "w") as f:
    f.write(f"{a.name}: epocas={epochs} conv={a.conv} batch={batch_size} lr={INIT_LR} dropout_conv={a.dropout} dense={a.dense} seed={a.seed}\n")
    f.write(f"train={len(train_X)} valid={len(valid_X)} test={len(test_X)}\n")
    f.write(f"test accuracy={test_acc:.4f} test loss={test_loss:.4f} "
            f"tiempo={seg:.0f}s params={model.count_params()}\n\n")
    f.write(rep)

h = train.history
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h["accuracy"], "bo", label="Training accuracy")
ax[0].plot(h["val_accuracy"], "b", label="Validation accuracy")
ax[0].set_title("Training and validation accuracy"); ax[0].legend()
ax[1].plot(h["loss"], "bo", label="Training loss")
ax[1].plot(h["val_loss"], "b", label="Validation loss")
ax[1].set_title("Training and validation loss"); ax[1].legend()
fig.suptitle(f"{a.name}: lr={INIT_LR}, {a.conv} conv, dense={a.dense}, dropout={a.dropout}, test acc={test_acc:.3f}")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "curvas.png"), dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix(test_Y, pred, normalize="true"), display_labels=clases
                       ).plot(ax=ax, xticks_rotation=45, colorbar=False, values_format=".2f")
ax.set_title("Matriz de confusión (filas = real)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "matriz_confusion.png"), dpi=110); plt.close(fig)

resumen = os.path.join(BASE, "resultados", "resumen.csv")
# La columna video la llena evaluar_video.py.
COLUMNAS = ["experimento", "lr", "capas_conv", "epocas", "parametros", "val_acc",
            "test_acc", "test_loss", "macro_f1", "segundos", "dense", "dropout_conv", "seed", "video"]
if os.path.exists(resumen):
    # Si el resumen es de antes de estas columnas, solo extiendo el encabezado.
    with open(resumen) as f:
        filas = list(csv.reader(f))
    if filas and filas[0] != COLUMNAS:
        filas[0] = COLUMNAS
        with open(resumen, "w", newline="") as f:
            csv.writer(f).writerows(filas)
with open(resumen, "a", newline="") as f:
    w = csv.writer(f)
    if os.path.getsize(resumen) == 0:
        w.writerow(COLUMNAS)
    w.writerow([a.name, INIT_LR, a.conv, epochs, model.count_params(), f"{h['val_accuracy'][-1]:.4f}",
                f"{test_acc:.4f}", f"{test_loss:.4f}", f"{rep_d['macro avg']['f1-score']:.4f}", f"{seg:.0f}",
                a.dense, a.dropout, a.seed, ""])

if a.guardar:
    shutil.copy(os.path.join(OUT, "modelo.keras"), os.path.join(BASE, "modelo_catastrofes.keras"))
    with open(os.path.join(BASE, "clases_catastrofes.txt"), "w") as f:
        f.write("\n".join(clases) + "\n")
print(f"\nListo. Resultados en {OUT} | test accuracy: {test_acc:.4f}")
