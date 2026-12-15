# Pony: editar la imagen con IA local

Modelo principal: FLUX.2 [klein] 4B (licencia Apache 2.0), corre en mi Mac con Apple Silicon (MPS).
Imagen original: `img/Pony.png`. Resultados y tiempos en `resultados/`.

## Instalacion (Terminal, dentro de esta carpeta)

```bash
cd "/Users/rudy/Documents/TECNM/Semestre 9/IA/Git/IA/Actividades/Pony"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

La primera ejecucion descarga el modelo desde Hugging Face (unos 8 GB). Si pide acceso:
`huggingface-cli login` con un token gratuito de huggingface.co.

## Uso

```bash
python editar.py --prompt "make the horse blue with a silver mane"
python editar.py --prompt "turn this logo into a watercolor painting" --semilla 7
```

Opciones: `--pasos` (default 4), `--semilla` (default 42), `--tam` (lado maximo, default 768).
Cada corrida guarda la imagen en `resultados/` y una fila en `resultados/log.csv`.

## Si algo falla

- Error de memoria en MPS: bajar `--tam 512`.
- `Flux2KleinPipeline` no existe: `pip install -U git+https://github.com/huggingface/diffusers`.
- Si diffusers en MPS no funciona, usar ComfyUI (https://www.comfy.org/download) y la plantilla
  "Flux.2 Klein 4B image edit"; es local tambien.

## Plan de comparacion para el reporte

Mismas 3 o 4 ediciones (color, estilo, fondo, accesorio) en cada metodo:
1. FLUX.2 klein 4B (`editar.py`)
2. SDXL img2img (pendiente)
3. DreamBooth-LoRA (opcional, solo una imagen disponible)

Comparar calidad, fidelidad al original, tiempo y memoria.
