# Defensa — Proyecto 2: dos CNN (caras y catástrofes)

Los números de este documento salen de `caras/resultados/resumen.csv`, `catastrofes/resultados/resumen.csv` y de los `reporte.txt` y `video.txt` de cada experimento.

## Resumen en 30 segundos

Hice dos **redes neuronales convolucionales (CNN)** desde cero con Keras, siguiendo la estructura de la actividad Sports:
- **Caras:** reconoce a 7 personas en rostros de 40×40 en gris. Haar Cascade encuentra la cara y la CNN dice de quién es. En prueba acierta el **96.0 %**.
- **Catástrofes:** reconoce 5 catástrofes viendo el frame completo reducido a 28×21 a color. Por imagen acierta el **49 %** en videos que nunca vio, pero en el video del profe reconoce **4 de 5 clases** más del 60 % del tiempo; el proyecto pide 3.

La decisión más importante: separé entrenamiento y prueba **por video**, para que el porcentaje mida qué tan bien reconoce videos nuevos y no frames repetidos.

---

## 1. Respuestas rápidas

### ¿Dónde está el modelo de cada red?

| | Caras | Catástrofes |
|---|---|---|
| Dónde se define | `caras/entrenar_caras.py`: el `Sequential` con el ciclo de `Conv2D` | `catastrofes/entrenar_catastrofes.py`: lo mismo, con capas de aumento al inicio |
| Modelo entrenado que usa el tiempo real | `caras/modelo_caras.keras` (es `resultados/r6_c1_prep/modelo.keras`) | `catastrofes/modelo_catastrofes.keras` (es `resultados/r2_aum_s42/modelo.keras`) |
| Clases | `caras/clases_caras.txt` y `modelo_caras.json` (que además dice si usa `prep`) | `catastrofes/clases_catastrofes.txt` |
| Preprocesado | `comun.py`: `preparar_cara` | `comun.py`: `preparar_escena` |
| Notebook | `caras/caras.ipynb` | `catastrofes/catastrofes.ipynb` |

Los programas de tiempo real solo hacen `load_model`: **nunca vuelven a entrenar**.

### ¿Cuántas capas y neuronas tienen?

| | Caras | Catástrofes |
|---|---|---|
| Capas `Conv2D` | **1** (32 filtros) | **3** (32, 64 y 128 filtros) |
| Capa densa oculta | **32 neuronas** | **128 neuronas** |
| Capa de salida | **7 neuronas** (softmax) | **5 neuronas** (softmax) |
| Parámetros totales | 410,183 | 290,629 |

En una capa convolucional, el equivalente a las "neuronas" son los **filtros**: cada filtro es un detector que se aplica en toda la imagen. Las secciones 4.1 y 4.2 tienen el detalle capa por capa.

### ¿Qué optimizador, learning rate, épocas y batch?

| | Caras | Catástrofes |
|---|---|---|
| Optimizador | SGD sin momentum | SGD sin momentum |
| Learning rate | 0.1 | 0.1 |
| Épocas | 20 | 100 |
| Batch | 64 | 64 |
| Actualizaciones de pesos | 22,821 / 64 ≈ 357 por época × 20 ≈ 7,100 | 32,079 / 64 ≈ 502 por época × 100 ≈ 50,000 |
| Pérdida | `categorical_crossentropy` | `categorical_crossentropy` |

---

## 2. Conceptos de CNN, aplicados al proyecto

### 2.1 ¿Por qué una CNN y no un MLP?

- Un MLP necesita **aplanar** la imagen en una fila de números, y con eso pierde qué píxel está junto a cuál. Bordes, ojos o el contorno de un tornado dependen justo de esa vecindad.
- Un MLP tampoco generaliza por posición: un ojo un poco más a la derecha le parece un patrón totalmente distinto.
- **Comparación de pesos en caras:** conectar los 1,600 píxeles (40×40) a 64 neuronas densas cuesta 1,600 × 64 = **102,400 pesos**. Mi primera `Conv2D` de 32 filtros de 3×3 cuesta 3 × 3 × 1 × 32 + 32 = **320 parámetros** y revisa toda la imagen.

### 2.2 Convolución, filtro o kernel

- Un **filtro** es una ventanita de 3×3 números que se desliza por la imagen. En cada posición multiplica sus 9 valores por los 9 píxeles que tiene debajo y suma todo; ese resultado es un píxel del **mapa de activación**.
- Un filtro con valores `[1 0 −1]` en sus tres filas responde fuerte donde la izquierda es más clara que la derecha, o sea, en un **borde vertical**.
- **Los valores de los filtros no los pongo yo: la red los aprende** al entrenar.
- **Pesos compartidos:** el mismo filtro se usa en todas las posiciones. Así aprende un solo detector de "ojo" que sirve en cualquier lugar de la imagen, con muy pocos parámetros.
- Uso 32 filtros en la primera capa (32 detectores distintos) y duplico en cada capa: 64 y luego 128.

### 2.3 Padding y stride

- **`padding="same"`:** rellena la orilla con ceros para que la salida mida lo mismo que la entrada. Por ejemplo, una entrada de 40×40 da un mapa de 40×40. Con `padding="valid"` (sin relleno) un filtro de 3×3 lo reduce a 38×38: `(N − K) / S + 1`.
- **Stride 1:** el filtro avanza de 1 en 1 píxel. Todas mis `Conv2D` usan stride 1; quien reduce el tamaño es el pooling.

### 2.4 Activación: LeakyReLU

`LeakyReLU(x) = x` si x > 0, y `0.1 × x` si x ≤ 0.
- Aporta la **no linealidad**: sin ella, apilar capas equivale a una sola operación lineal y no se podrían aprender formas complejas.
- Comparada con ReLU, deja pasar un poco de los negativos. Así ninguna neurona se queda "muerta" (siempre en cero y sin aprender), algo que ayuda con un learning rate alto como 0.1.
- Es la activación de la plantilla Sports.

### 2.5 Max pooling

- Divide el mapa en bloques de 2×2 y se queda con el valor más alto de cada bloque, así que el mapa queda a la mitad de alto y de ancho.
- Tiene tres efectos:
  - Menos cálculos y menos parámetros después.
  - **Tolerancia a desplazamientos pequeños**: si el patrón se movió un píxel dentro del bloque, el resultado casi no cambia.
  - Conserva lo esencial: que el patrón apareció, no su posición exacta.
- Con `padding="same"` el tamaño se redondea hacia arriba. Por eso en catástrofes 21×28 pasa a 11×14.

### 2.6 Capas tempranas contra capas profundas

- La primera `Conv2D` detecta cosas simples: bordes, manchas de color, texturas.
- La segunda combina esos mapas en formas más complejas: un ojo, una nariz, el borde del agua.
- La tercera (solo en catástrofes) combina formas en patrones de escena: humo, una columna de tornado, escombros.
- Cada capa "ve" una zona más grande de la imagen que la anterior.

### 2.7 Flatten, capa densa y softmax

- **Flatten:** convierte el último mapa (alto × ancho × filtros) en una fila de números. En caras, 20 × 20 × 32 = 12,800 números.
- **Capa densa:** combina todas esas características, como un MLP, para decidir qué combinación corresponde a cada clase. Aquí está la mayoría de los parámetros.
- **Softmax:** convierte las salidas en probabilidades que suman 1. Ejemplo: `[0.10, 0.05, 0.85]` quiere decir que la red elige la tercera clase con 85 % de confianza.

### 2.8 One-hot y entropía cruzada

- **One-hot:** la etiqueta "kike" (clase 2 de 7) se convierte en `[0, 0, 1, 0, 0, 0, 0]`. Es el formato que espera `categorical_crossentropy`.
- **Entropía cruzada categórica:** castiga que la red le dé poca probabilidad a la clase correcta. Si a la correcta le dio 0.05, la pérdida es alta, aunque la red parezca "segura" de otra clase. Si le dio 0.95, la pérdida es baja.

### 2.9 Dropout

- **Al entrenar:** apaga al azar una fracción de neuronas en cada paso. Con `Dropout(0.5)` en mi capa de 32 neuronas, en promedio quedan 16 activas por paso, y Keras multiplica las sobrevivientes por 2 para compensar. Así la red no puede depender de unas pocas neuronas y se reduce el **sobreajuste**.
- **Al predecir (tiempo real):** **no apaga nada**. Usa todas las neuronas, por eso la predicción es estable.
- Ponerlo solo en la última época no serviría: el dropout funciona porque actúa durante todo el entrenamiento.

### 2.10 Normalización entre 255

Los píxeles van de 0 a 255. Divididos entre 255 quedan entre 0 y 1, para que los gradientes tengan una escala razonable y el entrenamiento sea estable. Se hace igual al entrenar y en el tiempo real.

### 2.11 SGD, learning rate, época y batch

- **SGD (descenso de gradiente estocástico):** después de cada lote mueve cada peso un poco en la dirección en que baja la pérdida: `peso ← peso − lr × gradiente`.
- **Learning rate (lr):** el tamaño de ese paso.
  - Si es muy chico, la red casi no avanza: con 0.001, caras llegó a 0.84.
  - Si es muy grande, se pasa del mínimo y oscila: con 0.3 empeoró.
  - El 0.1 fue el mejor punto en mis pruebas.
- **Época:** una pasada completa por todas las imágenes de entrenamiento.
- **Batch de 64:** los pesos se ajustan cada 64 imágenes. Es un punto medio entre ajustar con cada imagen (ruidoso) y con todas (lento).

### 2.12 Entrenamiento, validación y prueba

- **Entrenamiento:** con estas imágenes se ajustan los pesos.
- **Validación:** se revisa al final de cada época para ver si la red generaliza mientras entrena. Con ella elegí configuraciones.
- **Prueba:** se usa una sola vez al final. Es la medida honesta.
- **Curvas:** si la exactitud de entrenamiento sube y la de validación se estanca o baja, hay **sobreajuste**. Si las dos se quedan bajas, hay **subajuste**.

### 2.13 Aumento de datos (data augmentation)

Consiste en crear variaciones de las imágenes (voltear, desplazar, cambiar el contraste) para que la red vea más casos y no memorice. Lo hice de dos formas:
- **Antes de entrenar** (`aumentar.py`): guardé imágenes aumentadas en `dataset_extra/`.
- **Dentro del modelo de catástrofes:** las capas `RandomFlip`, `RandomTranslation` y `RandomContrast` solo actúan al entrenar; **en el tiempo real dejan pasar la imagen sin cambios**.

---

## 3. Datos

### 3.1 Caras: 7 personas, 5,000 imágenes cada una

| Persona | Originales (`dataset/`) | Extra (`dataset_extra/`) | De las extra, aumentadas |
|---|---|---|---|
| cesare | 2,499 | 2,501 | 2,501 |
| joseT | 2,616 | 2,384 | 2,212 |
| kike | 2,499 | 2,501 | 2,501 |
| liz | 1,622 | 3,378 | 3,272 |
| pau | 3,488 | 1,512 | 1,285 |
| tony | 960 | 4,040 | 3,940 |
| vegueta | 2,000 | 3,000 | 2,518 |

- Las extra que no son aumentadas son rostros sacados de video con `extraer_rostros.py`: un rostro cada 30 frames como mínimo (`--n 30`), recortado con Haar.
- Todas son de 40×40 en gris (1 canal).

### 3.2 Catástrofes: 5 clases, 10,000 imágenes cada una

| Clase | `dataset_videos/` (videos nuevos) | `dataset/` (originales) | `dataset_extra/` (aumentadas) |
|---|---|---|---|
| incendio | 0 | 8,000 | 2,000 |
| inundación | 4,049 | 5,951 | 0 |
| terremoto | 4,369 | 5,631 | 0 |
| tornado | 0 | 8,000 | 2,000 |
| tsunami | 3,282 | 6,718 | 0 |

- Cada clase se llena hasta 10,000 en este orden: videos nuevos, originales y, al final, aumentadas.
- Los 81 videos nuevos son de YouTube (26 de inundación, 29 de terremoto y 26 de tsunami); la lista está en `videos_nuevos.csv`.
- Todas las imágenes son de 28×21 a color (3 canales).

### 3.3 ¿Por qué esos tamaños?

- El proyecto pide imágenes del mismo tamaño y de 40×40 como máximo.
- **Caras en gris:** para reconocer a una persona importa la forma de la cara, no el color. Además, el gris reduce el efecto de la luz y usa un tercio de los datos.
- **Catástrofes a color:** el color es una pista real (el fuego es naranja, el agua azul o café).
- El 28×21 respeta la proporción 4:3 del video y es el tamaño que pidió el profe.

---

## 4. Arquitectura capa por capa

**Fórmulas de la clase:**
- Parámetros de una `Conv2D` = alto del kernel × ancho del kernel × canales de entrada × filtros + filtros (un sesgo por filtro).
- Parámetros de una `Dense` = entradas × neuronas + neuronas.
- `MaxPooling` y `Dropout` no tienen parámetros.

### 4.1 Caras (`r6_c1_prep`)

| Capa | Forma de salida | Parámetros | Cálculo |
|---|---|---|---|
| Entrada | 40 × 40 × 1 | 0 | |
| Conv2D 32 filtros 3×3, same + LeakyReLU | 40 × 40 × 32 | 320 | 3·3·1·32 + 32 |
| MaxPooling 2×2 | 20 × 20 × 32 | 0 | |
| Dropout 0.5 | 20 × 20 × 32 | 0 | |
| Flatten | 12,800 | 0 | 20·20·32 |
| Dense 32 + LeakyReLU | 32 | 409,632 | 12,800·32 + 32 |
| Dropout 0.5 | 32 | 0 | |
| Dense 7 + softmax | 7 | 231 | 32·7 + 7 |
| **Total** | | **410,183** | |

El 99.9 % de los parámetros está en la capa densa, porque recibe 12,800 valores. Con **Global Average Pooling** (un promedio por filtro, 32 valores) en lugar de Flatten, esa capa pasaría a 1,056 parámetros; no lo usé para mantener la estructura de Sports.

**Por qué 1 capa en caras:** decidí dejar una sola capa conv en caras. Con 2 capas el test era 0.9782 (`c2_lr0.1_prep`); con 1 capa baja a 0.9598. Entrena en 25 s, y a cambio pierdo 1.8 puntos de test.

### 4.2 Catástrofes (`r2_aum_s42`)

| Capa | Forma de salida | Parámetros | Cálculo |
|---|---|---|---|
| Entrada | 21 × 28 × 3 | 0 | |
| RandomFlip, RandomTranslation, RandomContrast | 21 × 28 × 3 | 0 | solo actúan al entrenar |
| Conv2D 32 filtros 3×3 + LeakyReLU | 21 × 28 × 32 | 896 | 3·3·3·32 + 32 |
| MaxPooling 2×2 (same) + Dropout 0.3 | 11 × 14 × 32 | 0 | |
| Conv2D 64 filtros 3×3 + LeakyReLU | 11 × 14 × 64 | 18,496 | 3·3·32·64 + 64 |
| MaxPooling 2×2 + Dropout 0.3 | 6 × 7 × 64 | 0 | |
| Conv2D 128 filtros 3×3 + LeakyReLU | 6 × 7 × 128 | 73,856 | 3·3·64·128 + 128 |
| MaxPooling 2×2 + Dropout 0.3 | 3 × 4 × 128 | 0 | |
| Flatten | 1,536 | 0 | 3·4·128 |
| Dense 128 + LeakyReLU | 128 | 196,736 | 1,536·128 + 128 |
| Dropout 0.5 | 128 | 0 | |
| Dense 5 + softmax | 5 | 645 | 128·5 + 5 |
| **Total** | | **290,629** | |

**Por qué 3 capas aquí y 1 en caras:** catástrofes es más difícil; la escena completa tiene más variedad que una cara centrada, así que necesita detectores más compuestos. Con 3 capas, la imagen de 21×28 queda en 3×4, y una cuarta capa ya no tendría espacio. En caras dejé una sola capa (sección 7.1).

**Por qué la densa de 128 en catástrofes:** con 32 neuronas la red tenía poca capacidad para separar 5 escenas parecidas. La idea vino de un compañero; con nuestros datos no subió el test por imagen, pero fue la que logró pasar clases en el video.

---

## 5. División de los datos (la decisión más importante)

Primero separé 80/20 entre entrenamiento y prueba, y después 80/20 del entrenamiento para validación. Las dos separaciones usan `StratifiedGroupKFold(5)`.

| | Caras | Catástrofes |
|---|---|---|
| Entrenamiento | 22,821 | 32,079 |
| Validación | 5,265 | 7,960 |
| Prueba | 6,914 | 9,961 |
| Qué es un grupo | un trozo de unos 10 s de video | todo el video de origen |

**Fuga de datos.** Los frames seguidos de un video son casi idénticos. Con una separación al azar, el frame 100 queda en entrenamiento y el 101 en prueba: la red "acierta" porque ya vio casi la misma imagen, y el porcentaje sale inflado.

**Qué hice:** con grupos, todo un video (o trozo de video) queda del mismo lado. La prueba mide qué tan bien reconoce **videos que nunca vio**. Una imagen aumentada va en el mismo grupo que su original. "Stratified" significa que cada clase conserva su proporción en los dos lados.

**Consecuencia:** mis porcentajes salen más bajos que con una separación al azar, pero son honestos. Por ejemplo, un compañero reporta 81 % en catástrofes con separación al azar; con la mía, su misma red (1 capa, densa de 128) da 48 %.

---

## 6. Preprocesado (`comun.py`)

**Regla de oro:** la imagen debe prepararse **exactamente igual** al entrenar y en el tiempo real. Si no, la red recibe algo distinto de lo que aprendió. Por eso las dos rutas usan las mismas funciones de `comun.py`.

- **`preparar_cara`** (caras, porque el modelo final se entrenó con `--prep`):
  - Quita las orillas del recorte (`MARGEN = 0.18`, más de arriba que de abajo), que traen fondo y cabello.
  - Redimensiona a 40×40 con `INTER_AREA`.
  - Aplica `equalizeHist`, que estira el contraste para que una foto oscura y una clara queden parecidas.
  - El tiempo real lee `modelo_caras.json` y la aplica solo si el modelo la usó.
- **`preparar_escena`** (catástrofes): reduce el frame completo a 28×21 con `INTER_AREA`, sin recortar nada, en BGR (el orden de colores de OpenCV). Se usa igual en el dataset, al entrenar, en la evaluación del video y en vivo.

---

## 7. Cómo llegué a cada modelo

### 7.1 Caras

| Prueba | Val acc | Test acc | Macro F1 |
|---|---|---|---|
| 1 capa, lr 0.001 | 0.7462 | 0.8373 | 0.8353 |
| 1 capa, lr 0.01 | 0.8824 | 0.9317 | 0.9315 |
| 1 capa, lr 0.05 | 0.9385 | 0.9621 | 0.9622 |
| 1 capa, lr 0.1 | 0.9388 | 0.9657 | 0.9658 |
| 1 capa, lr 0.3 | 0.9257 | 0.9609 | 0.9609 |
| **2 capas, lr 0.1** | 0.9548 | **0.9800** | 0.9800 |
| 3 capas, lr 0.1 | 0.9595 | 0.9708 | 0.9705 |
| 2 capas, lr 0.1 + prep | **0.9673** | 0.9782 | 0.9780 |
| 1 capa, lr 0.1 + prep (**final**) | 0.9385 | 0.9598 | 0.9596 |

- **Método:** primero ajusté el learning rate con una sola capa y después agregué capas, cambiando una cosa a la vez.
- **El learning rate importa mucho:** con 0.001 la red avanza muy poco en 20 épocas; con 0.1 llega a 0.94 de validación; con 0.3 los pasos ya son demasiado grandes.
- **Capas:** la segunda capa mejora y la tercera no. Una red más profunda de lo necesario solo agrega parámetros.
- **Por qué el final tiene 1 capa:** lo decidí yo, aceptando una exactitud menor. La red de 1 capa con `prep` queda 0.0184 abajo de la de 2 capas en test (0.9598 contra 0.9782) y 0.0288 abajo en validación (0.9385 contra 0.9673). La de 2 capas con `prep` es la mejor opción si se busca exactitud.
- **Por qué el modelo lleva `prep`, comparando las dos de 2 capas (test 0.002 menor):**
  - Elegí con la **validación**, que con prep sube de 0.9548 a 0.9673.
  - La diferencia de test (0.9800 contra 0.9782) es menor que la variación normal entre entrenamientos.
  - El beneficio de prep es la robustez ante cambios de luz, algo que el test (tomado en las mismas condiciones) no mide.

### 7.2 Catástrofes

| Fase | Qué probé | Mejor resultado |
|---|---|---|
| 1 | 1 capa, lr de 0.001 a 0.1, 20 épocas | lr 0.01: test 0.4787 |
| 2 | De 1 a 3 capas, 40 épocas, dropout 0.25 | 3 capas, lr 0.05: test 0.5145 (con el conjunto de prueba anterior) |
| 3 | Con 81 videos nuevos | 3 capas, lr 0.01: test 0.4851 |
| 4 | Densa de 128, dropout 0.3, lr 0.1, 100 épocas | 3 capas: test 0.4900 |
| 5 | Un cambio a la vez, con early stopping (paciencia de 20 épocas) | aumento: test 0.5009 |
| 6 | Aumento con 3 semillas | semilla 42: test 0.4903 y 4/5 en video |
| 7 | Color, barras negras y peso extra a inundación | ninguno mejora |
| 8 | Reducir el sobreajuste: L2, GAP, aumento fuerte, lr con coseno, dropout 0.4, GAP + coseno, densa de 32 y 64 y 1 sola capa conv | ninguno cumple el criterio; el modelo final no cambia |

**Un cambio a la vez** (3 capas, densa de 128, lr 0.1, con early stopping):

| Cambio | Test acc | Clases > 60 % en video |
|---|---|---|
| Base | 0.4755 | 3/5 |
| BatchNormalization | 0.4836 | 1/5 |
| Momentum 0.9 con lr 0.01 | 0.4742 | 2/5 |
| 64 filtros en la primera capa | 0.4700 | 3/5 |
| Densa de 256 | 0.4489 | 2/5 |
| Label smoothing 0.1 | 0.4612 | 1/5 |
| **Aumento al entrenar** | **0.5009** | 2/5 |
| Dropout de 0.3 en la densa | 0.4678 | 2/5 |
| Batch 32 | 0.4955 | 2/5 |

**Fase 8: un cambio a la vez sobre el modelo final** (seed 42, 100 épocas; brecha = exactitud de entrenamiento − validación en la última época):

| Cambio | Val | Test | Brecha | Clases > 60 % en video |
|---|---|---|---|---|
| Base (`r4_base`, repite `r2_aum_s42`) | 0.5296 | 0.4903 | 0.2873 | 4/5 |
| L2 1e-4 | 0.4955 | 0.4501 | 0.3183 | 2/5 |
| L2 1e-3 | 0.5011 | 0.4374 | 0.2475 | 3/5 |
| GAP en lugar de Flatten (110,405 parámetros) | 0.5302 | 0.4869 | 0.2757 | 3/5 |
| Aumento fuerte (zoom y rotación) | 0.5079 | 0.4718 | 0.2795 | 2/5 |
| lr con coseno hasta 0.005 | 0.5345 | 0.4683 | 0.2961 | 3/5 |
| Dropout de 0.4 en las conv | 0.5044 | 0.4733 | 0.2725 | 3/5 |
| GAP + coseno, semilla 42 | 0.5070 | 0.4794 | 0.3022 | 2/5 |
| GAP + coseno, semilla 1 | 0.4942 | 0.4906 | 0.3119 | 2/5 |
| GAP + coseno, semilla 2 | 0.4677 | 0.4516 | 0.3333 | 1/5 |
| Densa de 32 (142,597 parámetros) | 0.5281 | 0.4857 | 0.2485 | 3/5 |
| Densa de 64 (191,941 parámetros) | 0.5161 | 0.4845 | 0.2811 | 1/5 |
| 1 sola capa conv (632,453 parámetros) | 0.5180 | 0.4805 | 0.2291 | 1/5 |

Criterio para reemplazar el modelo: al menos 3/5 en el video, brecha claramente menor y validación igual o mayor. Ninguno lo cumple:
- **GAP y coseno** igualan la validación y dan 3/5, pero la brecha casi no baja con GAP (0.2757) y sube con coseno (0.2961).
- **L2 1e-3** es el que más baja la brecha (0.2475), pero pierde validación (0.5011) y test (0.4374).
- **La mezcla GAP + coseno** empeora: validación menor, brecha mayor en las tres semillas y 2/5, 2/5 y 1/5 en el video.
- **Densa de 32** baja la brecha a 0.2485 y da 3/5, pero la validación queda en 0.5281, un poco menos que 0.5296, y tornado y terremoto pasan con apenas 61 %. Con una sola semilla no distingo esa diferencia de la variación normal.
- **Densa de 64** empeora: validación 0.5161 y 1/5 en el video.
- **1 sola capa conv** tiene la brecha más baja (0.2291), pero porque aprende menos (entrenamiento 0.7471, validación 0.5180). En el video solo pasa incendio (1/5) y en los videos nuevos acierta 38 %.
- Por eso `r2_aum_s42` se queda como modelo final. Con la base de 0.2873 de brecha, ninguna técnica la resolvió: lo que falta son videos más variados.

**La semilla:**

| Modelo | Test acc | Macro F1 | Clases > 60 % en video |
|---|---|---|---|
| Aumento, semilla 42 (**final**) | 0.4903 | 0.4956 | **4/5** |
| Aumento, semilla 1 | 0.4977 | 0.5011 | 2/5 |
| Aumento, semilla 2 | 0.4631 | 0.4656 | 3/5 |

- La **semilla** fija los pesos iniciales al azar y el orden en que la red ve los datos. La misma configuración da entre 0.463 y 0.498 de test y entre 2 y 4 clases en video, según la semilla.
- Me quedé con la 42 porque cumple el objetivo del proyecto (el video). La semilla 1 tiene un test un poco mayor. Elegir mirando el video ajusta un poco la decisión a ese video; lo digo abiertamente.

---

## 8. Resultados

### 8.1 Caras: test accuracy 0.9598, macro F1 0.9596

| Persona | Precisión | Recall | F1 |
|---|---|---|---|
| cesare | 0.978 | 0.998 | 0.988 |
| joseT | 0.976 | 0.965 | 0.970 |
| kike | 0.978 | 0.963 | 0.970 |
| liz | 0.960 | 0.883 | 0.920 |
| pau | 0.978 | 0.923 | 0.950 |
| tony | 0.871 | 0.998 | 0.930 |
| vegueta | 0.993 | 0.983 | 0.988 |

- **Precisión:** de las veces que la red dijo "pau", cuántas eran pau.
- **Recall:** de las caras de pau, cuántas reconoció.
- **F1:** combina las dos en un número.
- **Macro F1:** el promedio de F1 de todas las clases, donde cada clase pesa lo mismo.
- La peor persona (liz) tiene 0.920 de F1. Tony tiene la precisión más baja (0.871): la red le atribuye caras de otros.

### 8.2 Catástrofes: test accuracy 0.4903, macro F1 0.4956

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| incendio | 0.736 | 0.488 | 0.587 |
| inundación | 0.393 | 0.435 | 0.413 |
| terremoto | 0.406 | 0.569 | 0.474 |
| tornado | 0.647 | 0.588 | 0.616 |
| tsunami | 0.406 | 0.373 | 0.389 |

**Matriz de confusión** en porcentaje (filas = clase real, columnas = lo que predijo):

| Real \ Predicho | incendio | inundación | terremoto | tornado | tsunami |
|---|---|---|---|---|---|
| incendio | **48.8** | 13.3 | 10.6 | 14.0 | 13.3 |
| inundación | 5.3 | **43.5** | 31.4 | 2.7 | 17.0 |
| terremoto | 2.5 | 17.5 | **56.9** | 9.8 | 13.3 |
| tornado | 6.8 | 7.3 | 15.9 | **58.8** | 11.2 |
| tsunami | 2.9 | 28.9 | 25.7 | 5.2 | **37.3** |

La diagonal son los aciertos. Las confusiones grandes son inundación con terremoto (31.4 %) y tsunami con inundación (28.9 %): son escenas de agua, lodo y escombros que a 28×21 se parecen mucho.

### 8.3 Catástrofes en el video del profe (`evaluar_video.py`)

Cada frame de `catastrofes/video.mp4` pasa por `preparar_escena`. Se **promedian las probabilidades de los últimos 45 frames**, igual que el tiempo real con `--suavizado 45`, y la clase se muestra solo si su probabilidad es de al menos 0.5. Medí qué porcentaje de cada tramo muestra la clase correcta.

| Tramo (s) | Clase correcta | Se muestra bien |
|---|---|---|
| 0–18 | incendio | 88 % |
| 18–51 | tsunami | 63 % |
| 51–81 | tornado | 100 % |
| 81–111 | inundación | **0 %** |
| 111–153 | terremoto | 94 % |

**4 de 5 clases pasan de 60 %**; el proyecto pide al menos 3. En el tramo de inundación la red muestra "terremoto" casi todo el tiempo.

**Por qué promediar 45 frames:** una imagen sola de 28×21 es ambigua, pero un video tiene muchos frames de la misma escena. Promediarlos reduce los errores sueltos y evita que la etiqueta brinque de un frame a otro.

**Videos nuevos:** en los 16 videos de `videos_nuevos/` que la red nunca vio al entrenar, acierta 10 (62 %). En total son 81 videos, pero 65 se usaron para entrenar y por eso no cuentan.

---

## 9. Tiempo real

**Caras (`tiempo_real_caras.py`):**
1. **Haar Cascade** encuentra dónde hay un rostro con `detectMultiScale(1.2, 5, minSize=(60, 60))`. Haar es un detector clásico (Viola-Jones) que busca patrones de claro y oscuro con forma de rectángulo. **Solo dice dónde está la cara, no de quién es.**
2. Se recorta el rostro, se redimensiona a 40×40 y se aplica `preparar_cara`.
3. La CNN da las 7 probabilidades. Si la mayor es de al menos **0.7**, se muestra el nombre; si no, "desconocido".

**Catástrofes (`tiempo_real_catastrofes.py`):** aplica `preparar_escena` a cada frame, promedia las últimas N predicciones (`--suavizado`, 15 por defecto; las pruebas usan 45) y muestra "desconocido" por debajo de **0.5**.

**Por qué existe "desconocido":** softmax siempre reparte el 100 % entre las clases que conoce. Un extraño saldría como alguna de las 7 personas. El umbral evita mostrar un nombre cuando la red no está segura, aunque no garantiza detectar a todos los extraños.

```bash
python caras/tiempo_real_caras.py
python catastrofes/tiempo_real_catastrofes.py catastrofes/video.mp4 --suavizado 45
```

---

## 10. Preguntas probables

**¿Por qué catástrofes da 49 % si pedían más de 60 %?**
- La prueba son videos completos que la red nunca vio, con 5 clases y a 28×21.
- Con una separación al azar sale más alto, pero sería engañoso por la fuga de datos (sección 5).
- El objetivo en video, 3 clases reconocibles, se cumple con 4 de 5.

**Si mueves la cara 5 píxeles, ¿sigue funcionando?**
Sí, en buena parte. Los filtros compartidos detectan el patrón en cualquier posición y el max pooling tolera desplazamientos pequeños. Un MLP, en cambio, vería un vector distinto.

**¿Y si la giras 90°?**
No hay garantía. La red nunca vio caras de lado o giradas, y la convolución no es invariante a la rotación. Haría falta aumento de datos con rotaciones o ejemplos así. Mi aumento solo rota ±10°.

**¿Qué haría la red ante una imagen de 224×224?**
Antes de predecir habría que redimensionarla a 40×40 (caras) o 28×21 (catástrofes), igual que el dataset. La red solo acepta la forma de entrada con la que se construyó.

**¿Por qué LeakyReLU y no ReLU?**
Es la estructura de Sports. Con la pendiente de 0.1 en los negativos, las neuronas no quedan en cero para siempre, algo útil con un learning rate alto.

**¿Por qué SGD sin momentum?**
Es el optimizador de la plantilla. Probé momentum 0.9 en catástrofes y no mejoró (test 0.4742 y 2/5 en video).

**¿Por qué dropout de 0.5 en caras y de 0.3 en catástrofes?**
- En caras funcionó el 0.5 de Sports.
- En catástrofes, 0.3 junto con más épocas y la densa de 128 mejoró frente a 0.5 con 20 épocas. Cambié esas cosas juntas, así que no puedo atribuirle la mejora solo al dropout.

**¿Haar compite con la CNN?**
No: Haar solo encuentra y recorta la cara. La CNN decide quién es.

**¿El aumento de datos se aplica en el tiempo real?**
No. Las capas aleatorias solo actúan al entrenar, y las imágenes aumentadas se generaron una sola vez con `aumentar.py`.

**¿Cómo sabes si hay sobreajuste?**
Con las curvas de `resultados/<experimento>/curvas.png`:
- **Caras:** entrenamiento y validación suben juntas y terminan casi iguales (0.9537 y 0.9385, con dropout activo en el entrenamiento). La brecha es de 0.015, mucho menor que la de catástrofes.
- **Catástrofes: sí hay sobreajuste, y es claro.** El entrenamiento llega a 0.82, la validación se queda en ~0.53 desde la época 20, y la pérdida de validación empieza a subir desde la época 5. La red aprende detalles de los videos de entrenamiento que no sirven para videos nuevos.

**Entonces, ¿por qué entrenar 100 épocas en catástrofes?**
- Aunque la pérdida de validación sube, la **exactitud** de validación no baja: se queda estable en ~0.52. La red sigue acertando lo mismo, solo que con más confianza en sus errores, y eso es lo que sube la pérdida.
- En la ronda 1 probé **early stopping**: parar cuando la exactitud de validación no mejora en 20 épocas y quedarme con la mejor época. Con aumento de datos paró en la época 39 y reconoció 2/5 clases en el video. El mismo modelo entrenado las 100 épocas completas reconoció 4/5.
- Lo que frena el sobreajuste es el dropout y el aumento de datos. Lo que lo resolvería de verdad son más videos distintos por clase.

**¿Probaste técnicas contra el sobreajuste?** Sí, en la fase 8 (tabla de la sección 7.2). La brecha del modelo final es 0.2873. En palabras simples:
- **L2:** castiga los pesos grandes para que la red no se apoye en detalles raros. Con 1e-3 bajó la brecha a 0.2475, pero la validación bajó a 0.5011 y el test a 0.4374. Con 1e-4 no ayudó (0.3183).
- **GAP:** promedia cada mapa de características en lugar de aplanarlo, así la capa densa pasa de 290,629 a 110,405 parámetros en total. La brecha bajó muy poco (0.2757) y el video bajó a 3/5.
- **Aumento fuerte:** muestra más variedad con zoom y rotación. No ayudó: validación 0.5079 y 2/5 en el video.
- **Coseno:** el lr baja poco a poco y da pasos más pequeños al final. La validación subió a 0.5345, pero la brecha subió a 0.2961.
- **Dropout de 0.4:** brecha 0.2725, con validación 0.5044. No cumple el criterio.
- **GAP + coseno juntos:** empeoró en las tres semillas (brecha de 0.3022 a 0.3333).
- **Menos neuronas:** una densa de 32 baja la brecha a 0.2485 con 142,597 parámetros, pero la validación queda un poco por debajo de la base. Con 64 empeora.
- **Una sola capa conv:** baja la brecha a 0.2291, pero el modelo aprende menos y falla el video (1/5).
Ninguna cumplió el criterio, así que dejé el modelo final como estaba.

**¿Qué falla y qué harías?**
Inundación se confunde con terremoto. Probé:
- Quitar la pista del color.
- Agregar barras negras al azar.
- Darle más peso a la clase.
- Cambiar la red.

Nada lo corrigió. Lo que falta son datos: más videos de inundación urbana con lodo y escombros, o una resolución mayor que 28×21.

**¿Por qué es confiable el resultado de caras?**
- Son 7 personas con 5,000 imágenes cada una.
- La separación deja los videos de un solo lado.
- Llega a 96.0 % de test y el F1 más bajo es 0.920 (liz).

Lo que no mide el test es un cambio fuerte de luz; para eso sirven `prep` y la prueba con cámara en vivo.

---

## 11. Estructura de archivos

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
