# Proyecto 1: esquivar con árbol de decisión y red neuronal

Juego en pygame donde el muñeco empieza en el centro y esquiva 2 pelotas que rebotan y un círculo rojo que lo persigue. Cada golpe lo regresa al centro y suma a `golpes=`.

## Cómo correrlo

```bash
pip install -r requirements.txt pandas
python juego_pygame_esquivar_centro.py
```

1. En el menú, `M` empieza el modo manual (flechas o WASD) con el dataset vacío. Juega varios minutos esquivando bien; cada frame se guarda con la acción que tomaste. Antes de volver a darle a `M`, exporta con `C`, porque `M` borra lo anterior.
2. `ESC` regresa al menú. `C` exporta el dataset a `datos_esquivar.csv`. `T` entrena los dos modelos, muestra la exactitud de cada uno y en consola imprime el reporte por acción y la matriz de confusión.
3. `R` elige qué modelo usa el modo automático (red o árbol) y `A` lo ejecuta.

```bash
python graficas.py     # gráficas del dataset en graficas/
python comparar.py     # golpes de cada modelo, árbol exportado y esta tabla
python comparar.py --capas   # prueba la red con varias configuraciones de 2 capas
```

## Datos

- Salida: `accion` con 9 clases (0 quieto, 1 arriba, 2 arriba-derecha, 3 derecha, 4 abajo-derecha, 5 abajo, 6 abajo-izquierda, 7 izquierda, 8 arriba-izquierda).
- Entradas (12): para cada pelota su posición relativa y su velocidad (`dx`, `dy`, `vx`, `vy`), la posición relativa del círculo rojo (`rojo_dx`, `rojo_dy`) y la posición del jugador (`jugador_x`, `jugador_y`). `move_dx`, `move_dy` y `accion` no entran como entradas porque son la respuesta.
- Separo 80 % entrenamiento y 20 % prueba. La red usa `StandardScaler`; el árbol no lo necesita.

## Modelos

- Red: 2 capas ocultas de 32 y 32 neuronas, ReLU, adam, `alpha=5` (regularización L2 fuerte, deja los pesos pequeños y la frontera más suave) y `max_iter=500` como tope de épocas. Probé (8,8), (16,8), (16,16), (32,16), (32,32), (64,32) y (64,64), y (32,32) fue la que recibió menos golpes.
- Árbol: `criterion="gini"`, `max_depth=12`. En cada nodo elige el corte que más baja el índice Gini (1 − Σ pᵢ²) de los dos hijos.

## Resultados

<!-- RESULTADOS -->
Pendiente: juega en modo manual, exporta el CSV con `C` y corre `python comparar.py`.
<!-- /RESULTADOS -->

## Red multicapa vs árbol de decisión

| | Red neuronal (MLP) | Árbol de decisión |
|---|---|---|
| Salida | Una capa con las 9 clases y softmax: da una probabilidad por acción y se toma la mayor | Cada hoja guarda la clase mayoritaria de las muestras que le cayeron |
| Entrenamiento | Por épocas con descenso de gradiente (adam); depende de pesos iniciales y de `max_iter` | No tiene épocas ni pesos; elige cortes que reducen la impureza hasta llegar a `max_depth` |
| Entradas | Necesitan escalarse | No necesita escalado |
| Interpretación | Caja negra: los pesos no dicen por qué eligió una acción | Se puede leer y exportar (`arbol.txt`, `graficas/arbol.png`) |
| Si cambia el dataset | Cambia un poco el ajuste de los pesos y la frontera suele variar suave | El árbol puede cambiar por completo: otro primer corte da otra estructura |
| Frontera | Suave, generaliza mejor entre situaciones parecidas | Cortes paralelos a los ejes; escalonada |
| Riesgo | Subajuste o sobreajuste según capas y épocas; más lenta de entrenar | Sobreajuste si crece sin límite; por eso limito la profundidad |
| Datos necesarios | Suele pedir más datos | Funciona con pocos, pero memoriza el ruido |

**Ventajas de la red:** aprende relaciones no lineales entre distancias y velocidades, y sus probabilidades suavizan decisiones entre acciones parecidas.
**Desventajas de la red:** no se puede explicar, hay que escalar, ajustar capas y épocas, y el resultado cambia con la semilla.
**Ventajas del árbol:** entrena casi al instante, se puede leer y no necesita escalado.
**Desventajas del árbol:** inestable ante pequeños cambios del dataset y con fronteras escalonadas que no copian bien un movimiento continuo.
