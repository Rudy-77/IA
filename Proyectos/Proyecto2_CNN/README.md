# Proyecto 2: CNN de caras y de catástrofes

Dos redes convolucionales hechas desde cero con Keras (`Conv2D`), sin modelos preentrenados. Cada una se
entrena una sola vez; el tiempo real solo carga el modelo guardado.

| | Caras | Catástrofes |
|---|---|---|
| Clases | 7 personas | 5 (incendio, inundación, terremoto, tornado, tsunami) |
| Imagen | 40x40, gris | 28x21, color |
| Imágenes | 35,000 (5,000 por persona) | 50,000 (10,000 por clase) |
| Train / valid / test | 22,821 / 5,265 / 6,914 | 32,079 / 7,960 / 9,961 |
| Modelo final | `c2_lr0.1_prep` | `r2_aum_s42` |
| Capas Conv2D | 2 | 3 |
| Parámetros | 223,879 | 290,629 |
| Test accuracy | 0.9782 | 0.4903 |
| Macro F1 en test | 0.9780 | 0.4956 |
| Video de prueba | - | 4 de 5 clases con más de 60% |

El detalle, las decisiones de diseño y las preguntas probables para la defensa están en
[DEFENSA.md](DEFENSA.md).

## Instalación

Python 3.12.

```bash
pip install -r requirements.txt
```

## Uso

Desde `Proyecto2_CNN`:

```bash
python caras/tiempo_real_caras.py
python catastrofes/tiempo_real_catastrofes.py catastrofes/video.mp4 --suavizado 45 --modelo catastrofes/resultados/r2_aum_s42/modelo.keras
```

Los notebooks `caras/caras.ipynb` y `catastrofes/catastrofes.ipynb` cargan el modelo final y muestran la
arquitectura, las curvas, la matriz de confusión y la comparación de experimentos.

## Estructura

- `comun.py`: preprocesado compartido entre entrenamiento y tiempo real.
- `caras/`, `catastrofes/`: scripts de entrenamiento, tiempo real, notebooks y `resultados/<experimento>/`.
- `aumentar.py`, `preparar_dataset.py`, `revisar_datasets.py`: preparación del dataset.
- Los datasets, videos y modelos entrenados no se suben al repositorio.
