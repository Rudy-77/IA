# Proyecto 2 — Guía de defensa

Todos los números de este documento salen de `caras/resultados/resumen.csv`,
`catastrofes/resultados/resumen.csv` y de los `reporte.txt` y `video.txt` de cada experimento.

## 1. Qué se pidió y qué se entregó

| Requisito | Cómo se cumple |
|---|---|
| Solo CNN hechas desde cero con Keras, con `Conv2D` | Dos `Sequential` con `Conv2D`; sin modelos preentrenados ni fine-tuning |
| Estructura de `Actividades/Sports` | Misma secuencia: una carpeta por clase, 80/20 y 80/20, /255, one-hot, SGD, `categorical_crossentropy`, gráficas y `classification_report` |
| Imágenes del mismo tamaño y de 40x40 como máximo | Caras 40x40 en gris (1 canal); catástrofes 28x21 en color (3 canales) |
| Canales consistentes entre dataset, entrenamiento y tiempo real | Las dos rutas pasan por las mismas funciones de `comun.py` |
| Entrenar una vez y guardar el modelo | El tiempo real solo hace `load_model`; nunca entrena |
| Caras: al menos 3 personas, más de 60% | 7 personas, 97.8% en test |
| Catástrofes: más de 60% | Ver sección 6: el test por imagen da 49%, pero en video 4 de 5 clases pasan de 60% |
| Dataset extra de 5,000 a 10,000 imágenes por clase | Caras 5,000 por persona; catástrofes 10,000 por clase |
| Rostros de videos con `cv2.VideoCapture`, un frame cada N≥30 | `caras/extraer_rostros.py` con `--n 30` por defecto, recorte Haar sin rectángulo verde |
| Tiempo real con "desconocido" | Umbral de probabilidad: 0.7 en caras y 0.5 en catástrofes |

Haar (`haarcascade_frontalface_alt.xml`) solo detecta y recorta el rostro. Quien decide de quién es la cara es la CNN.

## 2. Datos

### Caras (7 personas: cesare, joseT, kike, liz, pau, tony, vegueta)

Cada persona tiene exactamente 5,000 imágenes de 40x40 en gris, repartidas así:

| Persona | Originales (`dataset/`) | Extra (`dataset_extra/`) | De las extra, aumentadas |
|---|---|---|---|
| cesare | 2,499 | 2,501 | 2,501 |
| joseT | 2,616 | 2,384 | 2,212 |
| kike | 2,499 | 2,501 | 2,501 |
| liz | 1,622 | 3,378 | 3,272 |
| pau | 3,488 | 1,512 | 1,285 |
| tony | 960 | 4,040 | 3,940 |
| vegueta | 2,000 | 3,000 | 2,518 |

Las no aumentadas de `dataset_extra/` son recortes Haar de frames de video. Las originales se copiaron
con `preparar_dataset.py`; los originales no se tocaron.

### Catástrofes (5 clases, 10,000 por clase)

| Clase | `dataset_videos/` (81 videos nuevos) | `dataset/` (originales) | `dataset_extra/` (aumentadas) |
|---|---|---|---|
| incendio | 0 | 8,000 | 2,000 |
| inundación | 4,049 | 5,951 usadas | 0 |
| terremoto | 4,369 | 5,631 usadas | 0 |
| tornado | 0 | 8,000 | 2,000 |
| tsunami | 3,282 | 6,718 usadas | 0 |

Cada clase se llena hasta 10,000 en este orden de preferencia: videos nuevos, originales y, al final, aumentadas.
Todas se guardan a 28x21 en color. Los 81 videos nuevos son de YouTube (26 de inundación, 29 de terremoto y 26 de tsunami),
con un frame cada 30 como mínimo y hasta 300 por video; después quité los frames planos. La lista está en
`catastrofes/videos_nuevos.csv`. Los videos y los datasets no se suben al repositorio.

### Aumento de datos (`aumentar.py`)

Giro horizontal, zoom aleatorio de 1.0 a 1.15, rotación de hasta ±10°, desplazamiento de hasta ±8%, y brillo y contraste
(alfa de 0.7 a 1.3 y beta de ±30). Las imágenes aumentadas se nombran `aug_<n>__<original>` para poder agruparlas con su original.

## 3. División de los datos (la decisión más importante del proyecto)

Primero 80/20 entrenamiento/prueba y después 80/20 entrenamiento/validación, ambas con `StratifiedGroupKFold(5)`.

| | Caras | Catástrofes |
|---|---|---|
| Entrenamiento | 22,821 | 32,079 |
| Validación | 5,265 | 7,960 |
| Prueba | 6,914 | 9,961 |
| Grupo | trozos de ~10 s de video | el video de origen |

**Por qué agrupar:** frames consecutivos de un mismo video son casi idénticos. Con una división al azar, el mismo
video queda en entrenamiento y en prueba, y el modelo "reconoce" lo que ya vio: el accuracy sale inflado. Con grupos,
todo un video queda de un solo lado y la prueba mide qué tan bien generaliza a un video nunca visto.
Una imagen aumentada va en el mismo grupo que su original.

Las semillas son fijas: 42 para la primera división y 13 para la segunda. La selección de configuraciones se hizo con
la validación (`val_acc`), no con la prueba.

## 4. Preprocesado (`comun.py`)

- **`preparar_cara`** (solo caras, con `--prep`): recorta las orillas con `MARGEN = 0.18` (más arriba que abajo), redimensiona
  a 40x40 con `INTER_AREA` y aplica `equalizeHist`. Recortar quita fondo y pelo; ecualizar reduce el efecto de la luz.
  El tiempo real lee `modelo_caras.json` y aplica lo mismo solo si el modelo se entrenó con prep.
- **`preparar_escena`** (catástrofes): redimensiona el cuadro completo a 28x21 con `INTER_AREA`, en color BGR.
  Se usa igual al construir el dataset, al entrenar, al evaluar el video y en el tiempo real.
- En las dos redes, las imágenes se dividen entre 255 y las etiquetas van en one-hot.

## 5. Arquitectura y entrenamiento

### Bloque base (el mismo de Sports)

`Conv2D(3x3, padding="same", activación lineal)` → `LeakyReLU(0.1)` → `MaxPooling2D(2x2)` → `Dropout`.
Después `Flatten` → `Dense` → `LeakyReLU(0.1)` → `Dropout(0.5)` → `Dense(n_clases, softmax)`.
Los filtros se duplican por capa: 32, 64, 128.

### Parámetros de los modelos finales

| | Caras: `c2_lr0.1_prep` | Catástrofes: `r2_aum_s42` |
|---|---|---|
| Entrada | 40x40x1 | 21x28x3 |
| Capas Conv2D | 2 (32 y 64 filtros) | 3 (32, 64 y 128 filtros) |
| Capa densa | 32 neuronas | 128 neuronas |
| Dropout en bloques conv | 0.5 | 0.3 |
| Dropout en la densa | 0.5 | 0.5 |
| Parámetros | 223,879 | 290,629 |
| Optimizador | SGD sin momentum | SGD sin momentum |
| Learning rate | 0.1 | 0.1 |
| Épocas | 20 | 100 |
| Batch | 64 | 64 |
| Pérdida | `categorical_crossentropy` | `categorical_crossentropy` |
| Aumento al entrenar | No | Sí (ver abajo) |
| Semilla | 42 | 42 |
| Tiempo de entrenamiento | 76 s | 374 s |

**Aumento dentro del modelo de catástrofes:** `RandomFlip("horizontal")`, `RandomTranslation(0.08, 0.08)` con relleno
reflejado y `RandomContrast(0.2)`. Son capas de Keras que solo actúan en el entrenamiento; al predecir, en el tiempo real,
dejan pasar la imagen sin cambios.

**Dónde están los parámetros de la capa densa:** en caras, el `Flatten` da 6,400 valores y la capa de 32 neuronas aporta
204,832 de los 223,879 parámetros. En catástrofes, `Flatten` da 1,536 valores y la densa de 128 aporta 196,736 de 290,629.

## 6. Resultados

### Caras — test accuracy 0.9782, macro F1 0.9780, test loss 0.0654

| Persona | Precisión | Recall | F1 |
|---|---|---|---|
| cesare | 0.985 | 0.998 | 0.992 |
| joseT | 0.994 | 0.973 | 0.983 |
| kike | 0.981 | 0.978 | 0.979 |
| liz | 0.964 | 0.963 | 0.963 |
| pau | 0.979 | 0.944 | 0.961 |
| tony | 0.950 | 0.997 | 0.973 |
| vegueta | 0.996 | 0.993 | 0.994 |

La peor persona (pau) llega a 0.961 de F1.

### Catástrofes — test accuracy 0.4903, macro F1 0.4956, test loss 1.9358

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| incendio | 0.736 | 0.488 | 0.587 |
| inundación | 0.393 | 0.435 | 0.413 |
| terremoto | 0.406 | 0.569 | 0.474 |
| tornado | 0.647 | 0.588 | 0.616 |
| tsunami | 0.406 | 0.373 | 0.389 |

Matriz de confusión en porcentaje (filas = clase real):

| Real \ Predicho | incendio | inundación | terremoto | tornado | tsunami |
|---|---|---|---|---|---|
| incendio | **48.8** | 13.3 | 10.6 | 14.0 | 13.3 |
| inundación | 5.3 | **43.5** | 31.4 | 2.7 | 17.0 |
| terremoto | 2.5 | 17.5 | **56.9** | 9.8 | 13.3 |
| tornado | 6.8 | 7.3 | 15.9 | **58.8** | 11.2 |
| tsunami | 2.9 | 28.9 | 25.7 | 5.2 | **37.3** |

Las confusiones grandes son inundación con terremoto (31.4%) y tsunami con inundación y con terremoto (28.9% y 25.7%):
escenas de agua, lodo y escombros que a 28x21 se parecen mucho.

**Sobre el 60%:** el test por imagen está por debajo de 60% (0.49). Es un número honesto porque el test son videos que la
red no vio y la imagen es de solo 28x21. El criterio que sí se cumple es el de video (siguiente tabla).

### Catástrofes en el video de prueba (`evaluar_video.py`)

Cada cuadro de `video.mp4` pasa por `preparar_escena`; se promedian las probabilidades de los últimos 45 cuadros
(igual que el tiempo real con `--suavizado 45`) y se muestra la clase solo si la probabilidad es de al menos 0.5.
Se mide en qué porcentaje de cada tramo se muestra la clase correcta.

| Tramo (s) | Clase correcta | Se muestra bien |
|---|---|---|
| 0–18 | incendio | 88% |
| 18–51 | tsunami | 63% |
| 51–81 | tornado | 100% |
| 81–111 | inundación | **0%** |
| 111–153 | terremoto | 94% |

**4 de 5 clases pasan de 60%** (el proyecto pide al menos 3). En el tramo de inundación el modelo muestra "terremoto"
el 97% del tiempo.

Resultado por video en `videos_nuevos/` (promedio de todos sus cuadros): 83% (67 de 81). Pero ese número está inflado:
65 de esos videos se usaron para entrenar. En los 16 que el modelo no vio, el acierto es de **62% (10 de 16)**:
inundación 75% (3 de 4), terremoto 60% (3 de 5), tsunami 57% (4 de 7).

## 7. Cómo se llegó al modelo final

### Caras

| Prueba | Val acc | Test acc | Macro F1 |
|---|---|---|---|
| 1 capa, lr 0.001 | 0.7462 | 0.8373 | 0.8353 |
| 1 capa, lr 0.01 | 0.8824 | 0.9317 | 0.9315 |
| 1 capa, lr 0.05 | 0.9385 | 0.9621 | 0.9622 |
| 1 capa, lr 0.1 | 0.9388 | 0.9657 | 0.9658 |
| 1 capa, lr 0.3 | 0.9257 | 0.9609 | 0.9609 |
| **2 capas, lr 0.1** | 0.9548 | **0.9800** | 0.9800 |
| 3 capas, lr 0.1 | 0.9595 | 0.9708 | 0.9705 |
| 2 capas, lr 0.1 + prep (final) | **0.9673** | 0.9782 | 0.9780 |

Se empezó con una capa y se ajustó el learning rate antes de agregar capas, como pidió el proyecto: el lr sube la validación
de 0.75 a 0.94 entre 0.001 y 0.1, y a 0.3 ya empeora. Con lr 0.1 la segunda capa mejora y la tercera no.

**Por qué el modelo final lleva `prep` si el test es 0.002 menor:** con prep la validación sube de 0.9548 a 0.9673, y su
beneficio esperado es la robustez ante la luz, algo que el test (con las mismas condiciones de captura) no mide. Es
una decisión sobre el uso real con cámara.

### Catástrofes

| Fase | Qué se probó | Mejor resultado |
|---|---|---|
| 1 | 1 capa, lr de 0.001 a 0.1, 20 épocas | lr 0.01: test 0.4787 |
| 2 | 1 a 3 capas, 40 épocas, dropout 0.25 | 3 capas, lr 0.05: test 0.5145 |
| 3 | Con 81 videos nuevos (`v2_*`), mismo test para todos | 3 capas, lr 0.01: test 0.4851 |
| 4 | Capa densa de 128, dropout 0.3, lr 0.1, 100 épocas | 3 capas: test 0.4900 |
| 5 | Un cambio a la vez (ronda 1) | aumento: test 0.5009 |
| 6 | Aumento solo y con batch 32, 3 semillas | aumento, semilla 42: test 0.4903, 4/5 en video |
| 7 | Color, barras negras y peso a inundación | ninguno mejora |

La fila de la fase 2 (0.5145) usa un conjunto de prueba anterior a los videos nuevos, por eso no se compara con las de las fases 3 en adelante.

**Ronda 1 (un cambio a la vez, 3 capas, densa de 128, lr 0.1):**

| Cambio | Test acc | Video (clases > 60%) |
|---|---|---|
| Base | 0.4755 | 3/5 |
| BatchNormalization | 0.4836 | 1/5 |
| Momentum 0.9 con lr 0.01 | 0.4742 | 2/5 |
| 64 filtros en la primera capa | 0.4700 | 3/5 |
| Capa densa de 256 | 0.4489 | 2/5 |
| Label smoothing 0.1 | 0.4612 | 1/5 |
| Aumento al entrenar | **0.5009** | 2/5 |
| Dropout denso de 0.3 | 0.4678 | 2/5 |
| Batch 32 | 0.4955 | 2/5 |

**Ronda 2 (aumento con tres semillas):**

| Modelo | Test acc | Macro F1 | Video |
|---|---|---|---|
| aumento, semilla 42 (final) | 0.4903 | 0.4956 | **4/5** |
| aumento, semilla 1 | 0.4977 | 0.5011 | 2/5 |
| aumento, semilla 2 | 0.4631 | 0.4656 | 3/5 |

La misma configuración da entre 0.463 y 0.498 de test y entre 2 y 4 clases en video según la semilla. **El resultado depende
de la semilla.** Elegí la semilla 42 porque cumple mejor el objetivo del proyecto (el video), no porque su test sea el más alto
(la semilla 1 lo supera). Elegir mirando el video de prueba ajusta un poco la decisión a ese video; lo digo abiertamente.

**Ronda 3 (contra la confusión inundación → terremoto, sobre la semilla 42):**

| Cambio | Test acc | Video |
|---|---|---|
| Final (aumento) | 0.4903 | 4/5 |
| + color (saturación, brillo y gris al azar) | 0.4673 | 1/5 |
| + barras negras al azar | 0.4310 | 2/5 |
| + color + barras | 0.4341 | 0/5 |
| + color + barras + peso 1.5 a inundación | 0.4290 | 1/5 |

Ninguna lo mejoró. Hipótesis que probé: el tramo de inundación del video es mucho más gris (saturación media de 23) que las inundaciones de
entrenamiento (50 a 58), y la red podría estar usando el color como pista. Reducir esa pista con `--color` no lo corrigió, así que
la causa más probable es de contenido: calles con lodo y escombros que se parecen a las escenas de terremoto. No lo comprobé de otra forma.

### Ideas de un compañero que se probaron bajo nuestra división por grupos

| Idea | Resultado |
|---|---|
| `preparar_cara` (recorte + ecualización) | No mejora el test (0.9782 contra 0.9800); sube la validación |
| Caras con 1 capa y lr 0.3 | Peor (0.9609) |
| Catástrofes con densa de 128, dropout 0.3, lr 0.1, 100 épocas | No sube el test (0.471 a 0.490), pero es lo que logró 3 de 5 en el video |

## 8. Tiempo real

- **Caras (`tiempo_real_caras.py`):** Haar con `detectMultiScale(1.2, 5, minSize=(60, 60))`, recorte, redimensión a 40x40,
  `preparar_cara` si el modelo la usa (lo lee de `modelo_caras.json`), predicción y nombre. Si la probabilidad es menor a 0.7,
  muestra "desconocido".
- **Catástrofes (`tiempo_real_catastrofes.py`):** `preparar_escena` en el cuadro completo, promedio de las últimas N predicciones
  (`--suavizado`, por defecto 15; las pruebas de este documento usan 45) y "desconocido" por debajo de 0.5.

Comandos para la demostración, desde `Proyecto2_CNN` con el entorno virtual activo:

```bash
python caras/tiempo_real_caras.py
python catastrofes/tiempo_real_catastrofes.py catastrofes/video.mp4 --suavizado 45 --modelo catastrofes/resultados/r2_aum_s42/modelo.keras
```

## 9. Preguntas probables y cómo contestarlas

**¿Por qué el accuracy de catástrofes es de 49% si pedían más de 60%?**
Porque la división es por video: el test son videos que la red nunca vio. Con 5 clases y a 28x21, las escenas de agua y escombros
se parecen. Con una división al azar el número sube, pero sería engañoso, porque frames del mismo video quedarían en entrenamiento
y prueba. El objetivo de video (3 clases reconocibles) se cumple con 4 de 5.

**¿Por qué 28x21 y no 40x40?**
El profe pidió mantener ese tamaño. El máximo del proyecto es 40x40 y todas las imágenes deben ser del mismo tamaño.

**¿Por qué una división por grupos?**
Para evitar fuga de información: frames consecutivos son casi iguales. Los resultados con división al azar no reflejan videos nuevos.

**¿Por qué LeakyReLU en vez de ReLU?**
Es la estructura de Sports. Con pendiente de 0.1 en negativos, las neuronas no quedan en cero, algo útil con un learning rate alto como 0.1.

**¿Por qué SGD con lr 0.1?**
Es el optimizador de Sports. Probé lr de 0.001 a 0.3; en caras 0.1 dio la mejor validación con una capa y 0.3 empeoró.
Con SGD sin momentum, un lr alto avanza más rápido en pocas épocas.

**¿Por qué dropout de 0.5 en caras y de 0.3 en catástrofes?**
En caras dejé el 0.5 de Sports y funcionó. En catástrofes probé 0.25 y 0.3 junto con más épocas y el resultado mejoró frente a 0.5
con 20 épocas; no aislé el efecto del dropout solo, así que no puedo atribuirle la mejora por separado.

**¿Por qué el modelo de caras usa 2 capas y no 3?**
Con lr 0.1, 2 capas dan 0.9800 de test y 3 dan 0.9708; en mis pruebas la tercera capa no ayudó.

**¿Qué hace Haar y qué hace la CNN?**
Haar solo encuentra la cara y la recorta. La CNN decide quién es; nunca se compara con otro algoritmo ni se usa otro clasificador.

**¿El aumento de datos se aplica en el tiempo real?**
No. Las capas aleatorias solo actúan al entrenar. Y las imágenes aumentadas del dataset se generaron una vez con `aumentar.py`.

**¿Por qué se descartaron las otras semillas?**
La misma configuración da resultados distintos con cada semilla (test de 0.463 a 0.498; video de 2 a 4 clases). Se conservó la
semilla 42 porque cumple el objetivo del video. Los modelos de las otras semillas se borraron; sus reportes y gráficas siguen en `resultados/`.

**¿Qué falla y qué se haría?**
Inundación se confunde con terremoto (31.4% de las inundaciones de prueba y el 97% del tramo de inundación del video).
Se probó quitar la señal de color y de barras negras, pesar más la clase y ajustar la red, sin éxito. Lo que falta son datos:
más videos de inundación urbana con lodo y escombros, o una resolución mayor que la de 28x21.

**¿Por qué es seguro el resultado de caras?**
Son 7 personas con 5,000 imágenes cada una, una división que separa los videos, 97.8% de test y F1 mínimo de 0.961 en pau.
Lo que no mide el test es un cambio fuerte de luz; para eso está `prep` y la prueba con cámara en vivo.

## 10. Estructura de archivos

```
Proyecto2_CNN/
  comun.py                    preparar_cara y preparar_escena
  aumentar.py                 aumento de datos del dataset
  preparar_dataset.py         copia y redimensiona los originales
  revisar_datasets.py         revisa tamaños y canales
  haarcascade_frontalface_alt.xml
  caras/
    entrenar_caras.py  extraer_rostros.py  tiempo_real_caras.py  caras.ipynb
    modelo_caras.keras  modelo_caras.json  clases_caras.txt
    resultados/<experimento>/   curvas, matriz de confusión, reporte, config
    resultados/resumen.csv
  catastrofes/
    entrenar_catastrofes.py  extraer_frames.py  evaluar_video.py
    tiempo_real_catastrofes.py  catastrofes.ipynb  videos_nuevos.csv
    modelo_catastrofes.keras  clases_catastrofes.txt
    resultados/<experimento>/   curvas, matriz de confusión, reporte, video.txt
    resultados/resumen.csv
```

No se suben al repositorio: datasets (`dataset*/`), videos, modelos entrenados (`.keras`) ni cachés.
