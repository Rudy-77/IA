"""Preprocesado que comparten el entrenamiento y el tiempo real, para que no se desfasen."""
import cv2

TAM_CARA = 40
ESCENA = (28, 21)  # ancho, alto
MARGEN = 0.18


def preparar_cara(gris):
    # Recibo el rostro ya en 40x40 gris; quito orillas (más arriba que abajo) y ecualizo.
    h, w = gris.shape
    gris = gris[int(h * MARGEN * 0.6):h - int(h * MARGEN * 0.3), int(w * MARGEN):w - int(w * MARGEN)]
    chica = cv2.resize(gris, (TAM_CARA, TAM_CARA), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(chica)


def preparar_escena(frame_bgr):
    # Frame completo a 28x21, en BGR como lo lee cv2.
    return cv2.resize(frame_bgr, ESCENA, interpolation=cv2.INTER_AREA)
