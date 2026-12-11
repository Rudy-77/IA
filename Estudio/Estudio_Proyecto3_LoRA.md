# Estudio — Proyecto 3: LoRA de imágenes (Text-to-Image con Bloodborne)

Guía para la defensa con el profe César Díaz. Primero 14 conceptos de difusión y LoRA explicados, luego preguntas con respuesta corta, ejercicios de pizarrón y números para memorizar.

> Para un chat nuevo del proyecto: usa este documento para hacerme preguntas tipo examen, una por una, y corrige mis respuestas con lo que dice aquí.

> Nota: los números de entrenamiento (T4, 17.7 min, pérdida 0.0060 / promedio 0.1484, 3.2 MB) vienen de mi corrida real en Colab.

> Nota: los 797,184 parámetros del LoRA los calculé a mano y coinciden con el `.safetensors` real (256 tensores rank 4, 3,226,184 bytes).

---

## Parte 1. Los 14 conceptos de difusión y LoRA

### 1. Difusión y ruido
Un modelo de difusión aprende a **quitar ruido**.
- **Proceso hacia adelante (solo en entrenamiento):** a una imagen limpia le sumo ruido gaussiano poco a poco, hasta que queda ruido puro. Son 1,000 pasos de tiempo (`t` de 0 a 999).
- **Proceso hacia atrás (al generar):** empiezo con ruido puro y, paso a paso, el modelo quita un poco de ruido hasta que aparece una imagen. En mi comparación uso **30 pasos** de inferencia.
- El modelo no "recorta y pega" imágenes: aprende qué ruido hay que restar para que lo que queda se parezca a las imágenes de entrenamiento.

### 2. Espacio latente y VAE
Trabajar con los 786,432 números de una imagen de 512×512×3 sería caro. Por eso hay un **VAE** (autoencoder variacional):
- El **encoder** comprime la imagen 512×512×3 a un **latente de 64×64×4** (16,384 números, **48 veces menos**: 8 veces menos por lado y 4 canales).
- El **decoder** hace lo contrario al final, para ver la imagen.
- El ruido se agrega y se quita **en el latente**, no en los píxeles. Por eso se llama difusión latente (*Stable Diffusion*).
- El VAE queda **congelado** en mi entrenamiento.

### 3. El UNet que predice ruido
El **UNet** es la red principal (~860 M de parámetros). Recibe el latente con ruido, el paso `t` y el texto, y **predice el ruido** que se le agregó.
- Es una red convolucional en forma de U: baja la resolución, procesa y vuelve a subir, con conexiones entre los niveles.
- Tiene bloques de **atención** (self-attention y cross-attention). Ahí es donde el texto influye en la imagen y donde pongo el LoRA.
- Al generar, resto el ruido predicho paso a paso (el scheduler decide cuánto).

### 4. Condicionamiento por texto (CLIP y cross-attention)
- El **text encoder de CLIP** convierte el prompt en una secuencia de vectores de 768 números (máximo **77 tokens**).
- En la **cross-attention** del UNet, las consultas (Q) vienen de la imagen y las claves y valores (K, V) vienen del texto. Así cada zona de la imagen "mira" las palabras que le importan.
- Con *classifier-free guidance* (escala por defecto 7.5) el pipeline empuja la imagen hacia el prompt; el *negative prompt* (`blurry, low quality, watermark, text`) la aleja de lo que no quiero.
- El text encoder también está **congelado**.

### 5. La pérdida: MSE sobre el ruido
En cada paso de entrenamiento:
1. Tomo una imagen y su caption. El VAE la pasa a latente (y se multiplica por 0.18215).
2. Elijo un `t` al azar entre 0 y 999 y un ruido gaussiano `ε`. Obtengo el latente ruidoso.
3. El UNet, con el texto, predice `ε̂`.
4. **Pérdida = MSE(ε̂, ε)**: error cuadrático medio entre el ruido predicho y el real.
5. Backpropagation: solo cambian los pesos del LoRA.

No es "predecir el siguiente token" como en un LLM: es "predecir el ruido". La pérdida no baja de forma suave ni llega cerca de 0 porque cada paso usa un `t` y un ruido aleatorios. Se ve ruidosa y baja poco. Mi pérdida del último paso fue 0.0060, pero el promedio de los últimos 50 pasos fue 0.1484 y los valores sueltos iban de ≈0.002 a ≈0.9.

### 6. LoRA (W + BA)
Low-Rank Adaptation. En lugar de reentrenar una matriz de pesos `W` (d×k), la **congelo** y le sumo una corrección de rango bajo:

**W' = W + B·A**, con `A` de r×k y `B` de d×r, y **r mucho menor** que d y k.

- Solo entreno `A` y `B`. `B` empieza en 0 (o equivalente) y `A` con valores pequeños, así que al inicio el modelo es idéntico al original.
- Parámetros que añade por matriz: **r·(d+k)** en vez de d·k.
- En este script (`train_text_to_image_lora.py`) el LoRA va en las capas de atención del UNet: `to_q`, `to_k`, `to_v` y `to_out.0`. Uso **rank 4** y `lora_alpha = rank`, o sea escala 1.
- Resultado: un archivo pequeño (`pytorch_lora_weights.safetensors`, 3.2 MB) que se **suma** al modelo base. Se puede cargar o quitar (`load_lora_weights`, `unload_lora_weights`).
- Ventajas: menos VRAM, entrena rápido y es más difícil que "rompa" el modelo base.

### 7. Text-to-Image + LoRA vs DreamBooth vs full fine-tuning
| | Text-to-Image + LoRA (el mío) | DreamBooth (+ LoRA) | Full fine-tuning |
|---|---|---|---|
| Objetivo | un **dominio / estilo** | un **sujeto concreto** | especializar todo el generador |
| Dataset | 15–100 imágenes, **caption distinta por imagen** | 5–20 fotos + un token (`sks`) | cientos o miles |
| Qué se entrena | matrices A y B | A y B (o todo) | todos los pesos |
| Script | `train_text_to_image_lora.py` | `train_dreambooth_lora.py` | `train_text_to_image.py` |
| Pregunta de defensa | «¿se nota el dominio vs el base?» | «¿reconoces mi objeto?» | (fuera de alcance, pesado) |

Elegí Text-to-Image + LoRA porque quiero un **estilo** (Yharnam), no un objeto único.

### 8. Captions
Cada imagen lleva su propio texto en `metadata.jsonl`.
- Todos empiezan con `bloodborne concept art, ` (la "firma" del estilo) y luego describen lo concreto: sujeto, escena, luz, colores, pose y composición.
- Un caption **distinto y concreto** le enseña al modelo qué palabra corresponde a qué contenido. Captions vacíos o todos iguales → el LoRA no sabe qué aprender.
- Formato: una línea JSON por imagen: `{"file_name":"bb01.jpg","text":"..."}`. `file_name` solo lleva el nombre, sin carpetas, o `ImageFolder` falla.
- Los captions deben caber en los 77 tokens del text encoder; los míos tienen ≤ ~45 palabras.

### 9. Seed y reproducibilidad
La **seed** fija el ruido inicial y el azar. Con la misma seed (42), el mismo prompt, los mismos pasos y el mismo modelo, obtengo la misma imagen.
- Por eso en A/B uso **la misma seed**: si cambiara la seed, no sabría si la diferencia es del LoRA o de la suerte.
- En entrenamiento `--seed=42` fija el orden de los datos, el recorte aleatorio y los ruidos.
- Para ver diversidad uso otras seeds (7 y 123) con el mismo prompt.

### 10. fp16 y gradient checkpointing
Los dos ahorran memoria de GPU para que quepa en una T4 (16 GB).
- **fp16 (mixed precision):** los cálculos van en 16 bits en lugar de 32. Usa la mitad de memoria y va más rápido. Los pesos del LoRA se mantienen en 32 bits.
- **Gradient checkpointing:** no guardo todas las activaciones intermedias; las **recalculo** al hacer backprop. Gasta algo más de tiempo a cambio de mucha menos memoria.

### 11. Gradient accumulation
Con `train_batch_size=1` y `gradient_accumulation_steps=4`: acumulo el gradiente de 4 imágenes y recién entonces actualizo los pesos. Se comporta como un **batch efectivo de 4** sin necesitar la memoria de 4 imágenes a la vez.
- Un "paso" (`max_train_steps`) cuenta **actualizaciones de pesos**, no imágenes: 500 pasos = 2,000 imágenes vistas.

### 12. Sobreajuste en imágenes («fotocopia»)
Con pocas imágenes y demasiados pasos, el LoRA **memoriza** las del dataset: B sale casi igual a una imagen de entrenamiento e **ignora el prompt**.
- Cómo lo detecto: pruebo prompts nuevos (faro, bestia en bosque nevado) y otras seeds; si siempre aparece la misma escena, hay copia.
- Cómo lo corrijo: menos pasos (300 o el `checkpoint-250`), rank menor, más variedad de imágenes y captions.
- Lo contrario es el **subajuste**: B ≈ A porque el LoRA casi no cambió nada. Se corrige con más pasos (700–800), mejores captions o más lr.

### 13. Equivalencia con el fine-tuning de texto
| | Texto | Imagen |
|---|---|---|
| Dataset | JSONL con preguntas/respuestas | `metadata.jsonl` con imagen + caption |
| Librería | Transformers + **PEFT** | **Diffusers** (+ PEFT por debajo) |
| Qué cambia | el tono y estilo del tutor | el estilo visual del dominio |
| Pérdida | siguiente token | ruido en el latente |
| Salida | **adaptador** LoRA | **adaptador** LoRA (`.safetensors`) |
Mismo fundamento: adaptar el modelo sin reescribirlo todo.

### 14. Colab, T4 y por qué no entreno en mi laptop
Mi laptop (24 GB de memoria unificada, Apple Silicon) no tiene CUDA. Entrenar con MPS o CPU es lentísimo o inestable. En Colab la GPU **T4 (16 GB)** alcanza para un LoRA ligero. En local solo preparo el dataset y pruebo inferencia (`scripts/generar.py`: CUDA → MPS → CPU).
- Todo lo que está en `/content/` se borra al desconectarse: por eso guardo en Drive.

### Conceptos extra que pueden salir
- **Scheduler:** el algoritmo que decide cuánto ruido restar en cada paso de inferencia. No lo cambié.
- **Guidance scale (CFG):** qué tanto obedece el prompt. Default 7.5.
- **Safety checker:** lo desactivé porque con arte oscuro daba falsos positivos y devolvía imágenes negras.
- **Rank más alto:** más capacidad pero más riesgo de sobreajuste y archivo más grande. Rank 4 vs 8 es el experimento opcional.
- **LoRA vs prompt engineering:** el prompt solo pide; el LoRA **cambia** lo que el modelo sabe dibujar.

---

## Parte 2. Preguntas y respuestas

**1. ¿Qué hiciste en este proyecto?**
Fine-tuning de Stable Diffusion 1.5 con un LoRA, usando como dataset 56 recortes del arte oficial de Bloodborne (escenarios y criaturas de Yharnam). Entrené en Colab (T4) con el script oficial de Diffusers y comparé base vs base+LoRA.

**2. ¿Por qué ese dominio?**
Porque tiene una identidad visual muy marcada (gótico victoriano, niebla, luna, paleta azul-gris y sepia) y con pocas imágenes un **dominio coherente** funciona mejor que "todo Bloodborne". Así el efecto del LoRA se nota frente al base.

**3. ¿De dónde salieron las imágenes y cómo las preparé?**
Del wiki *bloodborne-wiki.com* (artes oficiales en Google Drive). Bajé los 198 archivos con `gdown`. Son páginas de un libro de arte, así que **detecté el panel de arte** de las páginas elegidas (zonas con textura frente a fondo liso), quité rótulos y recorté cuadrados de 512×512. Si el panel era muy panorámico saqué 2 recortes.

**4. ¿Cuántas imágenes tiene el dataset y de qué tipo?**
**56**: 51 escenas (arquitectura, calles, interiores, cementerios) y 5 criaturas. Vienen de 55 páginas originales (49 del juego base y 7 de The Old Hunters). Descarté textos, portadas con logo, íconos y fichas de armas o trajes.

**5. ¿Por qué 512×512?**
Es la resolución nativa de Stable Diffusion 1.5. Subir a 1024 gasta mucha más memoria y el modelo no la conoce.

**6. ¿Cómo son los captions y por qué?**
Todos empiezan con `bloodborne concept art, ` y siguen con sujeto, escena, luz, colores y composición, por ejemplo: «a lone hunter in a tricorn hat seen from behind, walking down a foggy cobblestone street…». Los escribí mirando cada imagen. Cada uno es **distinto**, como cada línea de un JSONL de texto.

**7. ¿Por qué la misma frase al inicio de todos los captions?**
Es una "firma" de estilo: el LoRA asocia esa frase con el dominio. Después, al generar, empiezo el prompt con ella para activar el estilo.

**8. ¿Cómo es `metadata.jsonl` y qué error común hay?**
Una línea JSON por imagen: `{"file_name":"bb01.jpg","text":"..."}`. `file_name` va **sin carpetas** (`bb01.jpg`, no `dataset/bb01.jpg`), si no `ImageFolder` falla. Lo valido con `validar_dataset.py` (imprime `OK: 56 pares imagen+caption`) y en Colab con la celda D4.

**9. ¿Qué hiperparámetros usé?**
| | |
|---|---|
| resolution | 512 |
| train_batch_size / acumulación | 1 / 4 (batch efectivo 4) |
| max_train_steps | 500 |
| learning_rate / scheduler | 1e-4 / constant, warmup 0 |
| mixed_precision | fp16 |
| gradient_checkpointing | sí |
| rank | 4 |
| seed | 42 |
| checkpointing_steps | 250 |

**10. ¿Por qué rank 4?**
Es un LoRA chico: pocos parámetros (≈0.8 M), menos VRAM y menos sobreajuste, y alcanza para un estilo con 56 imágenes. Rank 8 daría más capacidad pero más riesgo de copiar el dataset.

**11. ¿Por qué lr 1e-4?**
Es el punto de partida típico para LoRA de imagen. Es más alto que el de un fine-tuning completo porque solo entreno matrices nuevas y pequeñas. Lo dejé constante (sin warmup) por simplicidad.

**12. ¿Por qué batch 1 con acumulación 4?**
Porque en una T4 no cabe más de una imagen por paso con holgura. Acumulando 4 gradientes simulo un batch de 4: más estable sin más memoria.

**13. ¿Cuántas imágenes vio el modelo y cuántas épocas fueron?**
500 pasos × batch efectivo 4 = **2,000 imágenes vistas**. Con 56 imágenes son 2,000 / 56 ≈ **36 épocas**.

**14. ¿Qué entrena el LoRA y qué queda congelado?**
Congelados: el **VAE**, el **text encoder (CLIP)** y el **UNet original**. Solo entreno las matrices A y B de las capas de atención del UNet (`to_q`, `to_k`, `to_v`, `to_out.0`): ≈ **0.8 M** de parámetros frente a ~860 M del UNet (≈0.09 %).

**15. ¿Qué pérdida usa y qué predice?**
MSE entre el **ruido** que agregué al latente y el ruido que predice el UNet. No predice la imagen ni un token. Pérdida del último paso: 0.0060; promedio de los últimos 50 pasos: 0.1484.

**16. ¿Qué archivos produce el entrenamiento?**
En `modelo_lora/`: `pytorch_lora_weights.safetensors` (los pesos del adaptador, 3.2 MB) y las carpetas `checkpoint-250` y `checkpoint-500`. No es un Stable Diffusion completo (~4 GB).

**17. ¿Cómo hice la comparación A/B?**
Con el mismo prompt, la **misma seed (42)** y 30 pasos de inferencia: A con el modelo base y B después de `load_lora_weights`. Lo repetí con 3 prompts (uno parecido a un caption del dataset, un faro en un acantilado y una bestia en un bosque nevado) y con una rejilla de 3 seeds (42, 7 y 123) para ver diversidad.

**18. ¿Por qué la misma seed en A y B?**
Para que la única diferencia sea el LoRA. Con seeds distintas no sabría si ganó el LoRA o la suerte.

**19. ¿Qué resultados obtuviste?**
El LoRA cambia el estilo de forma **moderada**: B tiene paleta fría azul-gris, más niebla y arquitectura gótica más detallada; A es más variable (marrones, rojos, azules saturados). Ambos respetan el prompt casi igual y no hay sobreajuste: ninguna imagen copia una del dataset. El cambio no es radical porque SD 1.5 ya conoce "bloodborne".

**20. ¿Por qué usaste prompts que no están en el dataset?**
Para saber si el LoRA **generalizó** o solo memorizó. Un faro no aparece en mis 56 imágenes: si B lo dibuja con el estilo de Yharnam, aprendió el estilo; si dibuja una catedral, copió.

**21. ¿Qué haces si B ≈ A?**
El LoRA casi no cambió nada (subajuste). Reviso que cargué la carpeta correcta; luego subo a **700–800 pasos**, mejoro los captions (más concretos) o pruebo rank 8. Lo compruebo con la celda opcional H.

**22. ¿Qué haces si B copia el dataset?**
Es sobreajuste. Bajo los pasos (300, o uso `checkpoint-250`), uso rank menor, agrego más variedad de imágenes y varío los captions. Lo verifico con prompts nuevos y otras seeds.

**23. ¿Qué pasa con la diversidad entre seeds?**
Con otra seed, B debe cambiar la composición manteniendo el estilo. Si las 3 columnas de la rejilla se parecen demasiado, hay colapso hacia lo memorizado. Resultado: la composición cambia con la seed, pero la paleta de B es parecida en las 9 imágenes (azul-gris frío): diversidad media-alta, sin colapso.

**24. ¿Por qué no usaste DreamBooth?**
DreamBooth enseña **un sujeto concreto** con 5–20 fotos y un token raro. Yo quiero un **estilo/dominio** con captions distintos, que es lo que hace Text-to-Image + LoRA.

**25. ¿Por qué LoRA y no full fine-tuning?**
Reentrenar los ~1,000 M de parámetros necesita mucha más VRAM, más tiempo y más datos, y es más fácil romper el modelo. LoRA entrena ≈0.8 M y el resultado pesa unos 3 MB.

**26. ¿Cómo se relaciona con el fine-tuning de texto?**
Es lo mismo en otra arquitectura: dataset JSONL (preguntas/respuestas → imagen/caption), adaptador LoRA con PEFT, y el resultado es un adaptador que se carga sobre el modelo base. Cambia la pérdida: ruido en el latente en vez de siguiente token.

**27. ¿Por qué entrenaste en Colab y no en tu laptop?**
Mi laptop no tiene GPU NVIDIA (sin CUDA). Colab da una T4 gratis. Salida de la celda B1: `cuda: True` y GPU Tesla T4.

**28. ¿Qué es el espacio latente y por qué se usa?**
El VAE comprime 512×512×3 a 64×64×4 (48 veces menos números). Es mucho más barato quitar ruido ahí que en píxeles, y el decoder devuelve la imagen al final.

**29. ¿Cómo entra el texto a la imagen?**
El text encoder de CLIP convierte el prompt en vectores (≤77 tokens) y el UNet los usa en la **cross-attention**: la imagen genera las consultas y el texto aporta claves y valores.

**30. ¿Qué es el gradient checkpointing y cuál es su costo?**
Recalcula activaciones en vez de guardarlas: ahorra mucha memoria a cambio de ir algo más lento.

**31. ¿Qué hace fp16?**
Calcula en 16 bits: la mitad de memoria y más velocidad en la T4, con riesgo de inestabilidad numérica pequeño (por eso es *mixed* precision).

**32. ¿Para qué sirve `--checkpointing_steps=250`?**
Guarda el estado a los 250 y 500 pasos. Sirve para recuperar algo si la sesión se cae y para probar un LoRA con menos pasos si hay sobreajuste.

**33. ¿Cuánto tardó y qué GPU usaste?**
GPU: Tesla T4. Tiempo 17.7 min; pérdida del último paso 0.0060, promedio de los últimos 50 pasos 0.1484.

**34. ¿Qué limitaciones tiene tu dataset?**
Son pocas imágenes, algunas escenas parecidas entre sí, las criaturas están sobre fondo blanco y son solo 5, y vienen de páginas escaneadas (resolución limitada y restos de borde en alguna). Es un ejercicio de laboratorio, no un modelo de producción.

**35. ¿Hay algo ético que mencionar?**
El arte es de FromSoftware / Sony. Lo usé solo con fines **académicos**; no redistribuyo ni las imágenes originales ni los pesos del LoRA (están fuera de git), y lo generado no se presenta como arte oficial.

**36. ¿Cómo se ejecuta todo?**
`python scripts/descargar_arte.py` → `preparar_dataset.py` → `generar_metadata.py` → `validar_dataset.py`; zip del dataset; en Colab las celdas B1, C1, D, D4, E1, F1, G1 (H opcional). Inferencia local con `python scripts/generar.py --lora modelo_lora`.

### Las 3 «preguntas para pensar» de la guía

**P1. Si tu LoRA de LLM cambia el tono de un tutor, ¿qué sería el análogo visual?**
El **estilo visual del dominio**: no le enseño a dibujar catedrales, le cambio *cómo* las dibuja (paleta, niebla, luna, gótico de Yharnam), igual que el LoRA de texto cambia *cómo* habla el tutor.

**P2. ¿Por qué un caption distinto por imagen acerca este ejercicio al JSONL de texto?**
Porque cada línea del JSONL es un ejemplo con su propia entrada y salida, y de ahí aprende la relación. Aquí cada par imagen–caption enseña qué palabras corresponden a qué contenido visual. Con captions iguales o vacíos el modelo no sabe qué aprender.

**P3. Si B es casi idéntica a una foto del dataset pero ignora el prompt, ¿qué concluyes?**
**Sobreajuste (memorización)**: aprendió a reproducir el dataset en lugar del estilo. Reduzco pasos o rank, agrego variedad y varío los captions.

---

## Parte 3. Ejercicios de pizarrón

### Parámetros que añade un LoRA: r·(d+k)
Una matriz `W` de d×k tiene d·k parámetros. El LoRA añade `B` (d×r) y `A` (r×k): **r·d + r·k = r·(d+k)**.

| Matriz | d×k | Parámetros de `W` | r | LoRA = r·(d+k) | % de `W` |
|---|---|---|---|---|---|
| Atención 320×320 | 320×320 | 102,400 | 4 | 4·(320+320) = **2,560** | 2.5 % |
| Atención 320×320 | 320×320 | 102,400 | 8 | 8·640 = **5,120** | 5 % |
| Cross-attn K (texto 768 → 320) | 320×768 | 245,760 | 4 | 4·(320+768) = **4,352** | 1.8 % |
| Atención 1280×1280 | 1280×1280 | 1,638,400 | 4 | 4·2,560 = **10,240** | 0.6 % |

Total del LoRA en el UNet de SD 1.5 con rank 4 (cálculo propio: capas `to_q`, `to_k`, `to_v`, `to_out.0` de los 16 bloques de atención del UNet):
- Cada bloque con canal C añade 14·r·C + 1,536·r (self-attn: 4 matrices C×C; cross-attn: q y out C×C, k y v de 768→C).
- Con r = 4: 5 bloques de C=320, 5 de C=640 y 6 de C=1280.
- 5·24,064 + 5·41,984 + 6·77,824 = 120,320 + 209,920 + 466,944 = **797,184 parámetros** ≈ 0.8 M.
- En fp32: 797,184 × 4 bytes ≈ **3.2 MB**. Confirmado: el archivo real pesa 3,226,184 bytes con 797,184 parámetros.

### Batch efectivo, imágenes vistas y épocas
- Batch efectivo = batch × acumulación = 1 × 4 = **4**.
- Imágenes vistas = 500 pasos × 4 = **2,000**.
- Épocas aproximadas = 2,000 / N. Con N = 56: **35.7 ≈ 36 épocas**.
- Con 300 pasos: 1,200 imágenes vistas = 21.4 épocas. Con 700 pasos: 2,800 = 50 épocas.
- Si tuviera 20 imágenes, 500 pasos serían 100 épocas (mucho riesgo de sobreajuste).

### Tamaño del latente
- Imagen: 512×512×3 = **786,432** números.
- Latente: (512/8)×(512/8)×4 = 64×64×4 = **16,384** números.
- Compresión: 786,432 / 16,384 = **48×**.
- Si la imagen fuera de 1024×1024: latente 128×128×4 = 65,536 (4 veces más memoria que el de 512).

### Fracción entrenable
LoRA rank 4 (797,184) / UNet (~860,000,000) ≈ **0.09 %**. Contra el modelo completo (~1,070 M: UNet + CLIP + VAE) es aún menos.

### Resumen de entrenamiento (para pasar por el pizarrón)
```
dataset (56 pares) → imagen → VAE → latente 64×64×4
                                 + ruido ε (paso t al azar)
caption → CLIP → vectores 768 ─┐
                               ├→ UNet(+LoRA) → ε̂ → MSE(ε̂, ε) → backprop solo en A y B
```

---

## Parte 4. Números para memorizar

- **Dataset:**
  - 56 imágenes (51 escenas + 5 criaturas), 512×512, 55 páginas originales.
  - 198 artes descargados; fuente: bloodborne-wiki.com (arte oficial).
  - Caption empieza con `bloodborne concept art, `.
- **Modelo:**
  - Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`).
  - UNet ~860 M, CLIP ~123 M, VAE ~84 M parámetros.
  - Latente 64×64×4; texto máx. 77 tokens, vectores de 768.
- **LoRA:**
  - rank 4, `lora_alpha` = rank, en `to_q`, `to_k`, `to_v`, `to_out.0` del UNet.
  - 797,184 parámetros (≈ 0.8 M, ≈ 3.2 MB).
- **Entrenamiento:**
  - 500 pasos, lr 1e-4 constante, warmup 0, batch 1 × acumulación 4 = 4, fp16, gradient checkpointing, seed 42, checkpoint cada 250.
  - 2,000 imágenes vistas ≈ 36 épocas.
  - GPU: Tesla T4. Tiempo: 17.7 min. Pérdida del último paso: 0.0060; promedio de los últimos 50 pasos: 0.1484.
- **Inferencia / comparación A/B:**
  - 30 pasos, seed 42, guidance 7.5 (por defecto).
  - Prompt negativo: `blurry, low quality, watermark, text`.
  - Seeds de la rejilla: 42, 7, 123. Prompts: calle gótica (parecido al dataset), faro en un acantilado, bestia en bosque nevado.
- **Archivos de entrega:** dataset, salida de B1 (`cuda: True` + GPU), `modelo_lora/`, `comparacion_A_base.png`, `comparacion_B_lora.png`, tabla de evaluación y el `.ipynb`.
- **Comandos:**
  - `python scripts/validar_dataset.py`
  - `python scripts/generar.py --lora modelo_lora`

## Parte 5. Lo más importante de saber (resumen de mi corrida real)

- **Qué hice:** Text-to-Image + LoRA sobre Stable Diffusion 1.5 con 56 recortes de arte oficial de Bloodborne, cada uno con su caption que empieza con `bloodborne concept art, `.
- **Qué se entrena:** solo matrices A y B (rank 4) en las capas de atención del UNet; VAE, CLIP y UNet quedan congelados. Son 797,184 parámetros y el archivo pesa 3.2 MB.
- **Qué predice el UNet:** el ruido del latente, y la pérdida es el MSE entre ruido real y predicho. Por eso es ruidosa: mi último paso fue 0.0060 pero el promedio de los últimos 50 fue 0.1484. No se interpreta por un paso suelto.
- **Mi corrida:** 500 pasos, batch efectivo 4 (1 × acumulación 4), 2,000 imágenes vistas ≈ 36 épocas, Tesla T4, 17.7 min.
- **Resultado A/B** (mismo prompt, seed y 30 pasos): el LoRA cambia el estilo de forma moderada. B es más coherente (paleta fría azul-gris, niebla, gótico detallado); A varía más en color. Fidelidad al prompt casi igual y sin sobreajuste (ninguna imagen copia el dataset).
- **Por qué el cambio es moderado:** SD 1.5 ya sabía hacer "bloodborne concept art"; el LoRA afina más que crea. Si el profe pregunta, la mejora sería más pasos (700–800) o rank 8, con cuidado de no copiar el dataset.
- **Limitaciones que debo reconocer:** dataset chico (56), una sola corrida sin repetir, juzgué las imágenes a ojo, y fallos del prompt (el "faro" a veces sale como torre de reloj) que no mejoran con el LoRA.
- **Problemas reales que tuve:** el dataset no estaba en Drive, diffusers clonado en `/content/diffusers` tapaba el paquete instalado, y la sesión de Colab se reinició y perdió variables y el log. Aprendizaje: guardar todo en Drive y el log de la pérdida.
- **Ética:** el arte es de FromSoftware/Sony, uso solo académico, no lo presento como oficial ni lo uso comercialmente.

**Si hay poco tiempo, repasa primero:** qué predice el UNet (ruido) y cuál es la pérdida, qué congela y qué entrena el LoRA, la fórmula r·(d+k), batch efectivo y épocas, el tamaño del latente, por qué misma seed en A/B, y qué haces si B ≈ A o si B copia el dataset.
