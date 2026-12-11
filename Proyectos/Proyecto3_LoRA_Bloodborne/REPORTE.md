# Reporte — Proyecto 3: Text-to-Image + LoRA (Bloodborne)

Los huecos marcados con `⚠️ actualizar tras correr Colab` se llenan con los resultados del entrenamiento.

## 1. Datos del entrenamiento

| Dato | Valor |
|---|---|
| Modelo base | Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) |
| Imágenes | 56 (51 escenas + 5 criaturas), 512×512 |
| Pasos / rank / lr | 500 / 4 / 1e-4 constante |
| Batch efectivo | 1 × 4 = 4 |
| Imágenes vistas | 500 × 4 = 2,000, o sea ≈ 36 épocas (2,000 / 56) |
| GPU | ⚠️ actualizar tras correr Colab (se espera Tesla T4, `cuda: True`) |
| Tiempo de entrenamiento | ⚠️ actualizar tras correr Colab |
| Pérdida del último paso | ⚠️ actualizar tras correr Colab |
| Pérdida promedio, últimos 50 pasos | ⚠️ actualizar tras correr Colab |
| Tamaño de `pytorch_lora_weights.safetensors` | ⚠️ actualizar tras correr Colab |

## 2. Tabla de evaluación

Prompt de la comparación principal (seed 42, 30 pasos): `bloodborne concept art, a gothic cathedral street at dusk with lamp posts and a lone hunter in a tricorn hat`.
Prompts nuevos: `..., a ruined lighthouse on a cliff` y `..., a beast in a snowy forest`. Rejillas con seeds 42, 7 y 123.
Imágenes: `resultados/comparacion_A_base*.png`, `resultados/comparacion_B_lora*.png`, `resultados/rejilla_A_base.png`, `resultados/rejilla_B_lora.png`.

| Criterio | Imagen A (base) | Imagen B (+LoRA) |
|---|---|---|
| ¿Se parece al dominio del dataset (Yharnam, gótico oscuro, niebla)? | ⚠️ actualizar tras correr Colab | ⚠️ actualizar tras correr Colab |
| Fidelidad al prompt (¿respeta lo que pedí?) | ⚠️ actualizar tras correr Colab | ⚠️ actualizar tras correr Colab |
| Diversidad entre seeds distintas (rejilla) | ⚠️ actualizar tras correr Colab | ⚠️ actualizar tras correr Colab |
| ¿Se ve sobreajuste (fotocopia del dataset)? | no aplica | ⚠️ actualizar tras correr Colab |

Qué voy a mirar para llenarla:
- **Dominio:** que B tenga la paleta, la niebla, la luna y la arquitectura de Yharnam, y que A se vea más genérico o fotográfico.
- **Fidelidad:** que B siga mostrando lo que pide el prompt (faro, bestia) y no solo "una calle gótica".
- **Diversidad:** que con otra seed B cambie la composición. Si las 3 columnas se parecen entre sí, hay colapso.
- **Sobreajuste:** que B no reproduzca una imagen del dataset ignorando el prompt, sobre todo en los prompts nuevos.

Conclusión: ⚠️ actualizar tras correr Colab.

Experimento opcional (300 vs 700 pasos, o rank 4 vs 8): ⚠️ actualizar tras correr Colab (si lo hago).

## 3. Respuestas a las preguntas para pensar

**1. Si tu LoRA de LLM cambia el tono de un tutor, ¿qué sería el análogo visual en este tutorial?**
El **estilo visual del dominio**. El LoRA de texto no le enseña al modelo otro idioma ni hechos nuevos: cambia *cómo* responde (tono, formato). El LoRA de imágenes no le enseña a dibujar catedrales: ya sabe. Cambia *cómo* las dibuja: la paleta oscura, la niebla, la luna, el gótico victoriano de Yharnam. Ante el mismo prompt, A da una catedral genérica y B da una catedral "de Bloodborne".

**2. ¿Por qué un caption distinto por imagen acerca este ejercicio al JSONL de fine-tuning de texto?**
Porque cada línea del JSONL de texto es un ejemplo con su propia entrada y su propia salida, y el modelo aprende la relación entre ambas. En imágenes pasa igual: cada par (imagen, caption) enseña qué palabras corresponden a qué contenido visual. Si todos los captions fueran iguales, el modelo no tendría cómo separar "faro" de "catedral" y solo aprendería una mezcla promedio. Con captions concretos y distintos (sujeto, luz, colores, composición) el LoRA aprende un estilo que se puede combinar con prompts nuevos. Por eso todos mis captions empiezan con la misma frase de estilo (`bloodborne concept art,`) y después describen lo particular de cada imagen.

**3. En la comparación A/B, ¿qué concluirías si B es casi idéntica a una foto del dataset pero ignora el prompt?**
Que hay **sobreajuste (memorización)**: el LoRA aprendió a reproducir las imágenes de entrenamiento en vez del estilo, y por eso ya no obedece el texto. Con 56 imágenes y ~36 épocas es un riesgo real. Lo comprobaría con prompts nuevos y otras seeds. Para corregirlo: menos pasos (300, o el `checkpoint-250`), rank menor, más variedad de imágenes y captions más variados.

## 4. Decisiones y limitaciones

- **Un dominio coherente** en lugar de todo el arte: con pocas imágenes el modelo aprende mejor un estilo concreto.
- **Los originales son páginas de libro**, así que recorté paneles de arte y los pasé a 512×512; hay escenas parecidas entre sí (por ejemplo, dos recortes izquierda/derecha de un mismo cementerio), lo que reduce la variedad real del dataset.
- **Las criaturas están sobre fondo blanco** y son solo 5 de 56; el LoRA puede asociar "criatura" con fondo blanco. Lo dije en el caption (`on a plain white background`) para que el modelo lo separe.
- Algunas imágenes pueden conservar restos mínimos de borde del libro o rótulos pequeños; no las descarté para no reducir más el dataset.
- Desactivo el *safety checker* de Stable Diffusion en la inferencia porque con arte oscuro daba falsos positivos (imágenes negras). Es solo para generar; no cambia el entrenamiento.
- Con una sola corrida (seed 42) no puedo separar el efecto del LoRA de la suerte; por eso comparo con 3 prompts y 3 seeds.

## 5. Ética

El arte pertenece a **FromSoftware / Sony Interactive Entertainment**. Lo usé únicamente con fines **académicos** (tarea de la materia) para entrenar un adaptador de práctica. **No redistribuyo los pesos del LoRA ni las imágenes originales**: `raw/` y `modelo_lora/` están fuera de git, y el dataset recortado se conserva solo como evidencia de la entrega. No uso rostros ni marcas de terceros. Las imágenes generadas con el LoRA no deben presentarse como arte oficial ni usarse comercialmente.
