Vas a empezar el **Proyecto 3** de la materia de IA. Es fine-tuning de imágenes: Text-to-Image + LoRA con Diffusers (Stable Diffusion 1.5), con el **arte oficial de Bloodborne** como dataset. Trabaja por etapas. Al terminar una etapa haz su commit y pasa a la siguiente **sin preguntarme**. Solo detente si algo te bloquea de verdad (por ejemplo, Google Drive no deja descargar). En ese caso explícame qué pasó y qué necesitas de mí.

## Contexto

- Repo de la materia: `IA/`. Ahí están `IA/Actividades/` (el juego es el proyecto 1), la CNN de caras y catástrofes (proyecto 2) y `IA/Estudio/` con `Estudio_Proyecto1_Juego.md` y `Estudio_Proyecto2_CNN.md`.
- Mi equipo: laptop con 24 GB de memoria unificada y **sin GPU NVIDIA (sin CUDA)**. El entrenamiento se hace en **Google Colab (T4)**. En local solo preparo el dataset y, si acaso, pruebo inferencia con MPS o CPU.
- La guía del profe es "Tutorial — Fine-tuning de imágenes con Diffusers (Text-to-Image + LoRA)". La voy a dejar como `guia_profe.md` en la carpeta del proyecto 3 (o en la raíz del repo). Búscala y léela completa antes de empezar. Si no la encuentras, sigue estos puntos clave:
  - Dataset: `dataset/` con imágenes jpg y `metadata.jsonl`, una línea por imagen: `{"file_name":"bb01.jpg","text":"..."}`. `file_name` lleva solo el nombre del archivo, sin carpetas. Cada imagen tiene un caption distinto y concreto.
  - Script oficial: `diffusers/examples/text_to_image/train_text_to_image_lora.py`.
  - Hiperparámetros de clase: resolution 512, train_batch_size 1, gradient_accumulation_steps 4, gradient_checkpointing, max_train_steps 500, learning_rate 1e-4, lr_scheduler constant, warmup 0, mixed_precision fp16, rank 4, seed 42, checkpointing_steps 250.
  - Comparación A/B: base contra base+LoRA, con el mismo prompt, la misma seed y 30 pasos.
  - Entrega: dataset, salida de la celda de GPU (`cuda: True` y el nombre de la GPU), `modelo_lora/`, `comparacion_A_base.png` y `comparacion_B_lora.png`, tabla de evaluación y el `.ipynb`.

## Reglas de trabajo (obligatorias)

- Commits: mensajes cortos y simples en español. **Sin `Co-Authored-By` ni ninguna línea extra.** Sin push. No subas la carpeta `.claude`.
- Comentarios en el código: solo los necesarios y siempre en primera persona ("aquí cargo...", "uso rank 4 porque...").
- No guardes en git las imágenes originales descargadas (`raw/`, en `.gitignore`). Sí guarda el dataset final ya procesado, si pesa menos de ~50 MB.

## Etapa 0 — Explorar y crear la carpeta

1. Recorre el repo. Ubica dónde viven los proyectos 1 y 2 y cómo se nombran sus carpetas.
2. Crea la carpeta del proyecto 3 junto a ellos, con el mismo estilo de nombre (por ejemplo `Proyecto3_LoRA_Bloodborne/`), con esta estructura:
   ```
   Proyecto3_LoRA_Bloodborne/
   ├── raw/                 (ignorado por git)
   ├── dataset/             (jpg + metadata.jsonl)
   ├── scripts/
   ├── notebooks/
   ├── resultados/
   └── README.md
   ```
3. Lee `IA/Estudio/Estudio_Proyecto1_Juego.md` y `Estudio_Proyecto2_CNN.md` para copiar su formato al final.
4. Commit.

## Etapa 1 — Descargar el arte oficial

Fuente: https://www.bloodborne-wiki.com/2017/01/bloodborne-official-artworks.html

- La página tiene unos 256 links de Google Drive, todos de archivo (`drive.google.com/file/d/<ID>/view`), y varios se repiten. Las secciones son:
  - Main Game (001–171)
  - Chalice Dungeons (172–197)
  - The Old Hunters (198–227)
  - Extra (228–256)
- Escribe `scripts/descargar_arte.py`. Debe:
  - Bajar el HTML y extraer los IDs únicos con su número y título.
  - Descargarlos con `gdown` a `raw/`.
  - Guardar `raw/indice.csv` con número, título, sección, ID y estado.
- Lánzalo con pausas entre descargas. Si Drive bloquea por cuota después de algunos archivos, reintenta más tarde con lo que falte. Si **ninguno** baja, detente y avísame. En ese caso yo los bajo a mano a `raw/`.
- Commit (solo el script y el CSV, no las imágenes).

## Etapa 2 — Curar el dataset

- Elige un **dominio visual coherente**, no "todo Bloodborne". Recomendado: **escenarios y criaturas de Yharnam**, es decir arquitectura gótica victoriana, calles, catedrales, bestias y jefes, del Main Game y The Old Hunters.
- Descarta:
  - Imágenes que son texto (Text, Ending Text, Credits).
  - Portadas o pósters con logo o letras.
  - Íconos de ítems o armas sobre fondo plano.
  - Duplicados.
- Meta: **40–60 imágenes** (mínimo 15).
- Escribe `scripts/preparar_dataset.py` con Pillow. Debe:
  - Convertir a RGB jpg.
  - Dejar el lado corto en al menos 512 y hacer un recorte central de 512×512. Si una imagen es muy panorámica, saca 2 recortes (izquierda y derecha) con captions distintos.
  - Nombrar los archivos `bb01.jpg`, `bb02.jpg`…
  - Registrar en `dataset/fuentes.csv` de qué original sale cada una.
- Commit.

## Etapa 3 — Captions y validación

- **Mira cada imagen tú mismo** y escribe un caption concreto en inglés: sujeto, escena, luz, colores, pose y composición.
- Todos los captions empiezan con la misma frase de estilo: `bloodborne concept art, `. Ejemplo: `bloodborne concept art, a gothic cathedral street at dusk with lamp posts and a lone hunter in a tricorn hat`.
- Genera `dataset/metadata.jsonl`.
- Crea `scripts/validar_dataset.py` (el de la guía, parte A.3), córrelo y confirma "OK: N pares".
- Crea `dataset.zip` que contenga la carpeta `dataset/` por dentro (no las imágenes sueltas). No lo subas a git.
- Commit.

## Etapa 4 — Notebook de Colab y script local

1. Antes de escribir el comando, revisa el `argparse` actual de `train_text_to_image_lora.py` en el repo de diffusers y confirma que existen todas las banderas (`--rank`, `--caption_column`, etc.). Si algo cambió en `main`, ajusta el comando o fija una versión de diffusers que funcione.
2. Crea `notebooks/ft_imagen_lora_bloodborne.ipynb` con celdas markdown cortas y estas celdas de código, igual que la guía:
   - **B1:** comprobar la GPU.
   - **C1:** instalar.
   - **D:** montar Drive en `MyDrive/laboratorio_ft_imagen/`, con la opción de subir el zip.
   - **D4:** validar el dataset.
   - **E1:** entrenar con los hiperparámetros de clase.
   - **F1:** comparación A/B. Usa al menos 3 prompts con seed 42:
     - uno parecido a un caption del dataset;
     - dos nuevos, por ejemplo `bloodborne concept art, a ruined lighthouse on a cliff` y `bloodborne concept art, a beast in a snowy forest`.
     
     Agrega una rejilla de 3 seeds distintas para ver diversidad y sobreajuste. Todo se guarda como `comparacion_A_*.png`, `comparacion_B_*.png` y `rejilla_*.png`.
   - **G1:** zip de entrega.
   - Una celda opcional que compare 300 contra 700 pasos, o rank 4 contra 8.
3. Crea `scripts/generar.py` para inferencia local (CUDA, luego MPS, luego CPU) con la misma lógica A/B.
4. Valida que el notebook sea JSON válido y que el código no tenga errores de sintaxis (`python -m py_compile` sobre las celdas extraídas).
5. **El entrenamiento lo hago yo en Colab, no tú.** Escribe `PASOS_ENTRENAMIENTO.md` con una guía paso a paso para alguien que nunca ha usado Colab:
   - Cómo subir el dataset a Drive (`MyDrive/laboratorio_ft_imagen/dataset/`) o cómo subir `dataset.zip`.
   - Cómo abrir el notebook en Colab y activar la GPU T4 (menú exacto).
   - Qué celda correr en cada paso. Para cada una: qué debo ver si salió bien, cuánto tarda más o menos y qué captura tomar.
   - Qué hacer con cada error frecuente: sin GPU, out of memory, sesión caída a mitad, B ≈ A, B copia el dataset, Hugging Face pide login.
   - Cómo descargar el zip de entrega y el `.ipynb`, y dónde ponerlos en el repo.
   - Qué datos te traigo de vuelta para llenar `REPORTE.md` y el archivo de estudio: pérdida final, tiempo, GPU y las imágenes.
6. Commit.

## Etapa 5 — Documentación

- `README.md` del proyecto debe explicar:
  - qué es, con la equivalencia texto vs imagen de la guía;
  - el dominio elegido y por qué;
  - cómo correr cada script;
  - los pasos exactos en Colab, que yo voy a seguir.
- `REPORTE.md` debe incluir:
  - la tabla de evaluación (dominio / fidelidad al prompt / diversidad entre seeds / sobreajuste) con huecos para llenar después de Colab;
  - la sección "respuestas a las preguntas para pensar" de la guía, ya respondidas;
  - una nota de ética: arte oficial de FromSoftware usado solo con fines académicos, y no redistribuyo los pesos ni las imágenes.
- Commit.

## Etapa 6 — Archivos de estudio (quiz)

Crea `IA/Estudio/Estudio_Proyecto3_LoRA.md` con **el mismo formato** que `Estudio_Proyecto2_CNN.md`: título, nota para chat nuevo, avisos, Parte 1 de conceptos, Parte 2 de preguntas y respuestas, Parte 3 de ejercicios de pizarrón y Parte 4 de números para memorizar. Si para los proyectos 1 y 2 existe otro archivo de quiz con otro formato, créalo también para el 3.

Contenido mínimo:

- **Conceptos:**
  - difusión y ruido;
  - espacio latente y VAE (512×512×3 → 64×64×4);
  - UNet que predice ruido;
  - condicionamiento por texto (CLIP text encoder, cross-attention);
  - pérdida MSE sobre el ruido;
  - LoRA (W + BA, rank r, solo entreno A y B);
  - Text-to-Image + LoRA vs DreamBooth vs full fine-tuning;
  - captions;
  - seed y reproducibilidad;
  - fp16 y gradient checkpointing;
  - gradient accumulation;
  - sobreajuste en imágenes ("fotocopia");
  - equivalencia con el fine-tuning de texto (JSONL, PEFT, adaptador).
- **Pizarrón:**
  - parámetros que añade LoRA a una matriz d×k con rank r: r·(d+k), con un ejemplo numérico, como 320×320 con r=4;
  - batch efectivo = batch × acumulación = 4;
  - imágenes vistas = 500 × 4 = 2,000;
  - épocas aproximadas = 2,000 / N imágenes;
  - tamaño del latente.
- **Preguntas:**
  - todas las que me puede hacer el profe César Díaz sobre mi dataset, captions, hiperparámetros, resultados A/B y qué haría si B ≈ A o si B copia el dataset;
  - las 3 "preguntas para pensar" de la guía.
- Los números de resultados que dependen de Colab van marcados con `⚠️ actualizar tras correr Colab`.

Commit final.

## Al terminar

Dame un resumen corto con:

- cuántas imágenes quedaron y de qué tipo;
- qué archivos creaste;
- los commits;
- los pasos de entrenamiento de `PASOS_ENTRENAMIENTO.md`, escritos completos en tu respuesta y numerados, para que los siga en Colab sin abrir el archivo.
