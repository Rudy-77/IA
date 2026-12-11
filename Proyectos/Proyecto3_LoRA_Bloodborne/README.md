# Proyecto 3: LoRA de imágenes (Text-to-Image) con arte de Bloodborne

Fine-tuning de **Stable Diffusion 1.5** con un adaptador **LoRA**, usando el script oficial
`train_text_to_image_lora.py` de Diffusers. El dominio es el **arte oficial de Bloodborne**: escenarios y criaturas de Yharnam.
El entrenamiento se hace en **Google Colab (T4)** porque mi laptop no tiene CUDA; en local solo preparo el dataset y pruebo inferencia.

| | |
|---|---|
| Modelo base | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| Técnica | Text-to-Image + LoRA (rank 4) |
| Dataset | 56 imágenes de 512×512 (51 escenas y 5 criaturas), un caption distinto por imagen |
| Hiperparámetros | 500 pasos, batch 1 × acumulación 4, lr 1e-4 constante, fp16, gradient checkpointing, seed 42 |
| Comparación | base vs base+LoRA, mismo prompt, misma seed (42), 30 pasos de inferencia |
| Resultados | ver [REPORTE.md](REPORTE.md) (se llena después de correr Colab) |

## Qué es: la equivalencia texto vs imagen

Es el mismo experimento que el fine-tuning de un LLM con LoRA, pero con imágenes.

| Componente | Fine-tuning de texto | Fine-tuning de imágenes (este proyecto) |
|---|---|---|
| Modelo base | Llama, Qwen, Gemma… | Stable Diffusion 1.5 |
| Dataset | preguntas / respuestas (JSONL) | imágenes + captions (`metadata.jsonl`) |
| Técnica | LoRA, QLoRA | LoRA (también existe DreamBooth) |
| Framework | Transformers, PEFT | Diffusers (+ PEFT) |
| Pérdida | siguiente token | error al predecir el ruido en el latente |
| Resultado | adaptador especializado | adaptador especializado (`pytorch_lora_weights.safetensors`) |
| Inferencia | texto → texto | texto → imagen |

Idea común: adaptar el modelo sin reescribir todos sus pesos. Entreno solo las matrices pequeñas A y B del LoRA.

## Dominio elegido y por qué

**Escenarios y criaturas de Yharnam**: arquitectura gótica victoriana, calles, catedrales, cementerios, interiores y bestias.
Lo elegí porque tiene una identidad visual muy clara (niebla, luna, piedra oscura, paleta azul-gris y sepia) y eso hace que el efecto del LoRA se note frente al modelo base.
Evité "todo Bloodborne" a propósito: un dominio coherente rinde más con pocas imágenes. Descarté textos, portadas con logo, íconos de ítems y fichas de armas o trajes.

Las imágenes originales son páginas escaneadas de un libro de arte (con márgenes, rótulos y varios paneles por página), así que no usé un recorte central: detecto el panel de arte de cada página y recorto cuadrados de 512×512 de ahí (`scripts/paneles.py`, `scripts/preparar_dataset.py`).
Las criaturas, que están sobre fondo blanco, las centro en un lienzo cuadrado para no cortar al sujeto, y sus captions lo dicen.

## Estructura

```
Proyecto3_LoRA_Bloodborne/
├── raw/                      originales descargados (ignorados por git; solo raw/indice.csv se sube)
├── dataset/                  56 jpg + metadata.jsonl + fuentes.csv (de qué original sale cada recorte)
├── scripts/                  descargar_arte, paneles, preparar_dataset, generar_metadata, validar_dataset, generar
├── notebooks/                ft_imagen_lora_bloodborne.ipynb (Colab)
├── resultados/               imágenes A/B y rejillas (salen de Colab)
├── PASOS_ENTRENAMIENTO.md    guía paso a paso para Colab
├── REPORTE.md                tabla de evaluación y respuestas
└── guia_profe.md             tutorial de la materia
```

## Cómo correr cada script

Desde `Proyecto3_LoRA_Bloodborne/`, con `pip install gdown pillow requests numpy scipy` para los de datos:

```bash
python scripts/descargar_arte.py            # baja los 198 artes de Drive a raw/ (se puede reanudar)
python scripts/preparar_dataset.py          # recorta los paneles elegidos a dataset/bbNN.jpg + fuentes.csv
python scripts/generar_metadata.py          # escribe dataset/metadata.jsonl con los captions
python scripts/validar_dataset.py           # debe imprimir: OK: 56 pares imagen+caption
zip -r dataset.zip dataset -x "dataset/fuentes.csv"   # zip para Colab (con la carpeta dataset/ por dentro)
```

Inferencia local A/B (después de traer `modelo_lora/` de Colab). Usa CUDA, luego MPS y luego CPU; en CPU es muy lento:

```bash
pip install -r requirements.txt
python scripts/generar.py --lora modelo_lora
python scripts/generar.py --lora modelo_lora --prompt "bloodborne concept art, a beast in a snowy forest" --seeds 42 7 123
```

## Pasos exactos en Colab

La guía completa, con qué ver en cada celda, tiempos, capturas y errores frecuentes, está en [PASOS_ENTRENAMIENTO.md](PASOS_ENTRENAMIENTO.md). Resumen:

1. En Google Drive crea `MyDrive/laboratorio_ft_imagen/` y sube `dataset.zip` (o la carpeta `dataset/`).
2. En <https://colab.research.google.com> sube `notebooks/ft_imagen_lora_bloodborne.ipynb`.
3. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4) → Guardar**, y pulsa **Conectar**.
4. Corre en orden: **B1** (GPU: `cuda: True` + captura) → **C1** (instalar) → **D** (montar Drive) → **D4** (validar: `Dataset OK: 56`) → **E1** (entrenar, 25–45 min) → **F1** (comparación A/B y rejillas) → **G1** (zip de entrega). La celda **H** (300 vs 700 pasos, o rank 4 vs 8) es opcional.
5. Descarga el zip y el `.ipynb` (**Archivo → Descargar → .ipynb**) y colócalos en el repo.
6. Con los números y las imágenes se llena la tabla de [REPORTE.md](REPORTE.md).

Antes de escribir el comando revisé el `argparse` de `train_text_to_image_lora.py` en `main` de diffusers: existen todas las banderas
(`--rank`, `--caption_column`, `--lr_warmup_steps`, `--checkpointing_steps`, etc.). `main` y `v0.43.0` tienen el mismo script, y fijo `v0.43.0` en la celda C1 para que sea reproducible.

## Nota

Arte oficial de FromSoftware usado solo con fines académicos. No redistribuyo las imágenes originales (`raw/` está fuera de git). Incluyo el LoRA entrenado (3.2 MB, `modelo_lora/`) como entrega de la tarea. Ver la nota de ética en [REPORTE.md](REPORTE.md).
