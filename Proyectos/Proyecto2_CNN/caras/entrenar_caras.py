"""Entreno la CNN de caras con la estructura de Sports.

Uso (desde la carpeta caras):
    python entrenar_caras.py --name lr1e-3_c1 --lr 1e-3 --conv 1
    python entrenar_caras.py --name c2_lr0.1_prep --lr 0.1 --conv 2 --prep
    python entrenar_caras.py --name final --lr 1e-2 --conv 2 --guardar

Guardo en resultados/<name>/ las curvas, la matriz de confusión, el
classification_report y el modelo, y agrego una fila a resultados/resumen.csv.
Con --prep recorto orillas y ecualizo cada rostro con comun.preparar_cara.
Con --guardar también dejo modelo_caras.keras, modelo_caras.json (si usa prep)
y clases_caras.txt para el tiempo real.
"""
import argparse
import csv
import json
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
from comun import preparar_cara

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--conv", type=int, default=1, choices=[1, 2, 3])
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--guardar", action="store_true")
p.add_argument("--prep", action="store_true", help="recorto orillas y ecualizo (comun.preparar_cara)")
a = p.parse_args()

import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense, LeakyReLU, Input

tf.keras.utils.set_random_seed(a.seed)
BASE = os.path.dirname(os.path.abspath(__file__))
CARPETAS = [os.path.join(BASE, "dataset"), os.path.join(BASE, "dataset_extra")]
OUT = os.path.join(BASE, "resultados", a.name)
TAM = 40
os.makedirs(OUT, exist_ok=True)


def grupo(nombre):
    # Agrupo imágenes cercanas en el tiempo para que no queden casi iguales en
    # entrenamiento y prueba. Una aumentada va con la foto de la que salió.
    nombre = re.sub(r"^aug_\d+__", "", os.path.splitext(nombre)[0])
    base, num = nombre.rsplit("_", 1)
    if len(num) == 4:      # captura.py: 1 de cada 3 frames, 100 fotos ~ 10 s
        return f"{base}_{int(num) // 100}"
    return f"{base}_{int(num) // 300}"   # frame del video, 300 frames ~ 10 s


personas = sorted(d for d in os.listdir(CARPETAS[0]) if os.path.isdir(os.path.join(CARPETAS[0], d)))
images, labels, grupos = [], [], []
for idx, persona in enumerate(personas):
    for carpeta in CARPETAS:
        d = os.path.join(carpeta, persona)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if re.search(r"\.(jpg|jpeg|png|bmp|tiff)$", f, re.I):
                im = cv2.imread(os.path.join(d, f), cv2.IMREAD_GRAYSCALE)
                if im is not None and im.shape == (TAM, TAM):
                    images.append(preparar_cara(im) if a.prep else im)
                    labels.append(idx)
                    grupos.append(f"{persona}/{grupo(f)}")
    print("leído", persona, labels.count(idx))

X = np.array(images, dtype=np.uint8)[..., np.newaxis]
y = np.array(labels)
grupos = np.array(grupos)
nClasses = len(personas)
print("Clases:", dict(enumerate(personas)), "| imágenes:", len(X))

# 80/20 entrenamiento/prueba y luego 80/20 entrenamiento/validación. Uso un
# pliegue de 5 por grupos, así cada persona conserva su proporción.
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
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

model = Sequential([Input(shape=(TAM, TAM, 1))])
for i in range(a.conv):
    model.add(Conv2D(32 * 2 ** i, kernel_size=(3, 3), activation="linear", padding="same"))
    model.add(LeakyReLU(negative_slope=0.1))
    model.add(MaxPooling2D((2, 2), padding="same"))
    model.add(Dropout(0.5))
model.add(Flatten())
model.add(Dense(32, activation="linear"))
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
# Dejo junto al modelo si usa prep, así el tiempo real lo sabe solo.
with open(os.path.join(OUT, "config.json"), "w") as f:
    json.dump({"prep": a.prep, "clases": personas}, f, indent=2)

test_loss, test_acc = model.evaluate(test_X, test_Y_one_hot, verbose=0)
pred = np.argmax(model.predict(test_X, verbose=0), axis=1)
rep = classification_report(test_Y, pred, target_names=personas, digits=3)
rep_d = classification_report(test_Y, pred, target_names=personas, output_dict=True)
print(rep)
with open(os.path.join(OUT, "reporte.txt"), "w") as f:
    f.write(f"{a.name}: epocas={epochs} conv={a.conv} batch={batch_size} lr={INIT_LR} prep={a.prep}\n")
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
fig.suptitle(f"{a.name}: lr={INIT_LR}, {a.conv} capa(s) conv, prep={a.prep}, test acc={test_acc:.3f}")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "curvas.png"), dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix(test_Y, pred, normalize="true"), display_labels=personas
                       ).plot(ax=ax, xticks_rotation=45, colorbar=False, values_format=".2f")
ax.set_title("Matriz de confusión (filas = real)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "matriz_confusion.png"), dpi=110); plt.close(fig)

resumen = os.path.join(BASE, "resultados", "resumen.csv")
COLUMNAS = ["experimento", "lr", "capas_conv", "epocas", "parametros", "val_acc",
            "test_acc", "test_loss", "macro_f1", "segundos", "prep"]
if os.path.exists(resumen):
    # Si el resumen es de antes de la columna prep, solo extiendo el encabezado.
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
                int(a.prep)])

if a.guardar:
    shutil.copy(os.path.join(OUT, "modelo.keras"), os.path.join(BASE, "modelo_caras.keras"))
    shutil.copy(os.path.join(OUT, "config.json"), os.path.join(BASE, "modelo_caras.json"))
    with open(os.path.join(BASE, "clases_caras.txt"), "w") as f:
        f.write("\n".join(personas) + "\n")
print(f"\nListo. Resultados en {OUT} | test accuracy: {test_acc:.4f}")
