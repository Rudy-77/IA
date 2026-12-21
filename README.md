# IA

Proyectos y actividades de la materia de Inteligencia Artificial (2026), hechos en Python.

## Proyectos

| Proyecto | Qué hace | Tecnologías |
|---|---|---|
| [Proyecto 1: Esquivar](Proyectos/Proyecto1_Esquivar) | Juego en pygame donde el personaje esquiva pelotas. Se juega en modo manual para generar un dataset y se entrenan un árbol de decisión y una red neuronal que juegan solos; luego se comparan. | Python, pygame, scikit-learn, matplotlib |
| [Proyecto 2: CNN](Proyectos/Proyecto2_CNN) | Dos redes convolucionales hechas desde cero: una de clasificación de rostros (7 personas) y otra de catástrofes (5 clases), con prueba en tiempo real. Accuracy en test: 0.9782 en rostros y 0.4903 en catástrofes. | Python, Keras, TensorFlow, OpenCV |
| [Proyecto 3: LoRA](Proyectos/Proyecto3_LoRA_Bloodborne) | Fine-tuning de Stable Diffusion 1.5 con un adaptador LoRA sobre arte de un videojuego, con dataset de 56 imágenes. El entrenamiento se hizo en Google Colab. | Python, Diffusers, PEFT, PyTorch |

Cada proyecto tiene su propio README con instrucciones para correrlo y sus dependencias en `requirements.txt`.

## Actividades

- [Rostros](Actividades/Rostros): comparación de Eigenfaces, Fisherfaces y LBPH contra una CNN.
- [Sports](Actividades/Sports): CNN para clasificar imágenes de 10 deportes (77,128 imágenes), variando épocas y capas convolucionales.
- [Pony](Actividades/Pony): edición de una imagen con un modelo de IA local (FLUX.2 klein 4B).
- [Corpus](Actividades/Corpus) y [Cuatro Frentes](Actividades/Cuatro_Frentes): análisis de datos y reportes de EDA.
- [Juego](Actividades/Juego): reporte de EDA del caso "Dino Crash".
- [Trabajo en clase](Actividades/Trabajo_en_clase): ejercicios de búsqueda (A*) y un perceptrón.

## Cómo correr un proyecto

```bash
cd Proyectos/Proyecto1_Esquivar
pip install -r requirements.txt pandas
python juego_pygame_esquivar_centro.py
```

Para los demás proyectos sigue las instrucciones de su README.

## Autor

Paulo César Pérez Martínez · [LinkedIn](https://www.linkedin.com/in/paulo-c-p%C3%A9rez-mtz-34734b302/) · [Portafolio](https://portafolio-six-neon-39.vercel.app/)
