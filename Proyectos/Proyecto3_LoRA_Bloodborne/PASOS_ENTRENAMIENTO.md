# Pasos para entrenar en Google Colab (sin haber usado Colab antes)

Todo el entrenamiento lo haces tú en Colab con la GPU gratuita (T4). Tu laptop solo prepara el dataset (ya está listo: 56 imágenes + `metadata.jsonl`).

Tiempo total aproximado: **45–90 min la primera vez** (⚠️ actualizar tras correr Colab con tus tiempos reales). Haz todo en una sola sentada y **no cierres la pestaña**: Colab gratis corta la sesión si la abandonas.

Necesitas: una cuenta de Google, Chrome, y estos dos archivos de esta carpeta:
- `dataset.zip` (ya está generado; si no, corre `cd Proyectos/Proyecto3_LoRA_Bloodborne && zip -r dataset.zip dataset -x "dataset/fuentes.csv"`).
- `notebooks/ft_imagen_lora_bloodborne.ipynb`.

---

## Paso 1. Subir el dataset a Google Drive
1. Entra a <https://drive.google.com>.
2. **Nuevo → Carpeta nueva** → nómbrala exactamente `laboratorio_ft_imagen` (queda en *Mi unidad*).
3. Abre esa carpeta y arrastra `dataset.zip` adentro. (Opción alternativa: arrastrar la carpeta `dataset/` completa; debe quedar `MyDrive/laboratorio_ft_imagen/dataset/` con las 56 `.jpg` y `metadata.jsonl`.)
4. Espera a que termine la subida (son ~5 MB).

**Bien si:** dentro de `laboratorio_ft_imagen` ves `dataset.zip` (o la carpeta `dataset`). El notebook descomprime el zip solo.

## Paso 2. Abrir el notebook en Colab y activar la GPU
1. Entra a <https://colab.research.google.com> con la misma cuenta.
2. En la ventana de bienvenida elige la pestaña **Subir** (o menú **Archivo → Subir cuaderno**) y selecciona `ft_imagen_lora_bloodborne.ipynb`.
3. Menú **Entorno de ejecución → Cambiar tipo de entorno de ejecución**.
4. En *Acelerador por hardware* elige **GPU** y en *Tipo de GPU* **T4** → **Guardar**.
5. Arriba a la derecha pulsa **Conectar**. Debe aparecer "RAM / Disco" con una marca verde.

## Paso 3. Correr las celdas, en orden
Se corre una celda con el botón ▶ a su izquierda (o `Shift+Enter`). **Espera a que termine (el ▶ deja de girar) antes de pasar a la siguiente.**

| Celda | Qué hace | Tarda | Qué debes ver si salió bien | Captura |
|---|---|---|---|---|
| **B1** | Comprueba la GPU | segundos | `cuda: True` y `GPU: Tesla T4` | **Sí** (entrega) |
| **C1** | Instala diffusers `v0.43.0` | 3–6 min | termina con `Instalación lista. diffusers 0.43.0` (pueden salir avisos amarillos/rojos de pip: ignóralos si al final dice "lista") | No |
| **D** | Monta Drive y encuentra el dataset | 1 min | Colab pide permiso de Drive: **Conectar con Google Drive → elige tu cuenta → Permitir**. Imprime `TRAIN_DIR`, `OUTPUT_DIR` y `imágenes jpg: 56` | No |
| **D4** | Valida el dataset | segundos | `Dataset OK: 56 ejemplos` y `captions distintos: 56` | **Sí** |
| **E1** | **Entrena el LoRA** (500 pasos) | **25–45 min** + 3–6 min la primera vez por bajar Stable Diffusion 1.5 (~4 GB) | Barra `Steps: ... 500/500` con `step_loss=`; al final `==== RESUMEN DEL ENTRENAMIENTO ====` con tiempo y pérdida, y en la lista de archivos `pytorch_lora_weights.safetensors` | **Sí** (el resumen final) |
| **F1** | Comparación A/B + rejillas | 3–6 min | Imágenes lado a lado (izquierda A base, derecha B LoRA) para 3 prompts y las 2 rejillas | **Sí** (las rejillas) |
| **G1** | Arma y descarga el zip | 1 min | `Creado: ...entrega_ft_imagen_lora.zip` y el navegador descarga el archivo | No |
| **H** (opcional) | 300 vs 700 pasos, o rank 4 vs 8 | 40–60 min | Una tira de imágenes comparando variantes | Sí, si la haces |

Si la celda D dice `MODO = "drive"` y prefieres no usar Drive, cámbialo a `"subir"` y sube `dataset.zip` cuando te lo pida (se pierde si la sesión se cae).

Consejos mientras entrena (E1): deja la pestaña abierta y visible; si Colab pregunta "¿Sigues ahí?", responde. Si el tiempo se alarga, no pasa nada: los 500 pasos corren sin supervisión.

## Paso 4. Bajar los resultados
1. G1 descarga `entrega_ft_imagen_lora.zip`. Si el navegador bloquea la descarga, permítela (icono en la barra de direcciones) o saca los archivos directo de Drive: `MyDrive/laboratorio_ft_imagen/` (ahí quedan `modelo_lora/` y `resultados/`).
2. Descarga el notebook ejecutado: **Archivo → Descargar → Descargar .ipynb**.
3. Colócalos en el repo así:
   - Descomprime el zip. Copia `modelo_lora/` → `Proyectos/Proyecto3_LoRA_Bloodborne/modelo_lora/` (los pesos **no se suben a git**, ya están ignorados).
   - Copia los `*.png` de `resultados/` → `Proyectos/Proyecto3_LoRA_Bloodborne/resultados/`, y también `info_entrenamiento.json`.
   - Reemplaza `Proyectos/Proyecto3_LoRA_Bloodborne/notebooks/ft_imagen_lora_bloodborne.ipynb` con el `.ipynb` descargado (trae las salidas).
   - Pon las capturas de B1, D4, E1 y F1 en `resultados/capturas/`.

## Paso 5. Qué datos me traes para llenar `REPORTE.md` y el archivo de estudio
- Salida de B1: `cuda: True` y el nombre de la GPU.
- De E1: **tiempo total (min)**, **pérdida del último paso** y **promedio de los últimos 50 pasos**.
- `info_entrenamiento.json` (ya trae todo lo anterior).
- Las imágenes: `comparacion_A_base.png`, `comparacion_B_lora.png`, las de `_faro` y `_bestia`, y `rejilla_A_base.png` / `rejilla_B_lora.png`.
- Tu juicio sobre cada fila de la tabla: ¿B se parece más al dominio que A?, ¿respeta el prompt?, ¿hay diversidad entre seeds?, ¿hay "fotocopia" del dataset? (la rejilla te ayuda a ver esto).
- Si hiciste la celda H: la tira de 300 vs 700 pasos (o rank 4 vs 8) y su tiempo.

---

## Errores frecuentes

| Síntoma | Causa | Qué hacer |
|---|---|---|
| **Sin GPU:** B1 dice `cuda: False` o el `assert` falla | El entorno está en CPU | **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4) → Guardar**, y corre B1 otra vez. Si dice que no hay GPU disponible (cupo agotado), espera un rato o intenta a otra hora. **No entrenes en CPU**: tarda horas. |
| **CUDA out of memory** en E1 | Poca VRAM libre (algo más ocupa la GPU) | **Entorno de ejecución → Reiniciar sesión**, corre B1, C1, D, D4 y E1 sin tocar F1 antes. Si persiste, cambia en `entrenar(pasos=500...)` a `pasos=300`. El comando ya usa batch 1, gradient checkpointing, fp16 y rank 4. |
| **Sesión caída a mitad** (se reinició o se desconectó) | Colab gratis corta por inactividad o por tiempo | Vuelve a correr B1 → C1 → D → D4. El dataset sigue en Drive. Si en `modelo_lora/` quedó `checkpoint-250`, puedes usarlo para una prueba rápida, pero para la entrega **relanza E1 completo** (500 pasos). |
| **B ≈ A** (el LoRA casi no cambia nada) | Pocos pasos, captions flojas o lr bajo para tan pocas imágenes | Primero revisa que F1 cargó el LoRA de la carpeta correcta. Luego corre la celda **H** (700 pasos) o reentrena con `pasos=700`/`800`. Revisa que los captions describan lo que se ve. |
| **B copia el dataset** (reconoces los recortes originales y casi ignora el prompt) | Sobreajuste | Menos pasos (celda H con 300), menos rank, o más variedad de imágenes. Mira la rejilla con otras seeds y prompts nuevos (faro, bestia): si siempre sale la misma escena, hay copia. |
| **Hugging Face pide login** o falla al bajar el modelo | Límite de descargas o red | Usa el id exacto `stable-diffusion-v1-5/stable-diffusion-v1-5` (ya está en el notebook) y vuelve a correr. Si insiste, crea un token gratis en huggingface.co → Settings → Access Tokens (tipo *read*), corre `from huggingface_hub import login; login()` en una celda nueva y pégalo ahí. |
| `ModuleNotFoundError: No module named 'diffusers'` en F1 | La sesión de Colab se reinició (se pierde lo instalado y las variables) | Si entrenaste con `MODO = "drive"`, el LoRA sigue en Drive y **no hace falta reentrenar**: corre B1 → C1 → D → D4, comprueba que existe `modelo_lora/pytorch_lora_weights.safetensors` en `Mi unidad/laboratorio_ft_imagen/` y salta directo a F1. Con el notebook nuevo, F1 reinstala diffusers solo y G1 lee la pérdida del log. |
| `No hallé metadata.jsonl ni un dataset*.zip` en D | El zip o la carpeta no están en Drive, o están en otro lugar | Mira la línea `Contenido de ... ->` que imprime la celda: si sale `[]`, la carpeta `laboratorio_ft_imagen` está vacía. En Drive sube `dataset.zip` **dentro** de `Mi unidad/laboratorio_ft_imagen/`, espera a que termine la subida y vuelve a correr D. La celda también lo busca en otras carpetas de Mi unidad (hasta 3 niveles) si se llama `*dataset*.zip`. Alternativa sin Drive: cambia `MODO = "subir"` y súbelo desde tu computadora. |
| `AttributeError: module 'diffusers' has no attribute '__version__'` en C1 (versión vieja del notebook) | Había clonado diffusers en `/content/diffusers`, y Python tomó esa carpeta como un paquete vacío | Descarga el notebook actualizado del repo (ya clona en `/content/diffusers_src`), súbelo a Colab, **Entorno de ejecución → Reiniciar sesión** y corre B1 → C1 → D otra vez. |
| Las imágenes de F1 salen negras | Safety checker de Stable Diffusion | Ya va desactivado en el notebook; si lo ves, confirma que corriste la versión de este repo. |
| `files.download` no baja nada | El navegador bloquea las descargas | Permite descargas para colab.research.google.com o toma los archivos de Drive. |
