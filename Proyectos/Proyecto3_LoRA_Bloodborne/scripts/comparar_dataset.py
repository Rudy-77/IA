"""Para cada caption del dataset armo una lámina: prompt + original + sin LoRA + con LoRA.

Uso:
    python scripts/comparar_dataset.py              # las 56
    python scripts/comparar_dataset.py --limite 2   # prueba rápida
"""
import argparse
import json
import textwrap
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"  # mismo modelo y negativo que en generar.py
NEG = "blurry, low quality, watermark, text"
RAIZ = Path(__file__).resolve().parent.parent
MARGEN, LADO = 40, 500


def fuente(tam):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", tam)
    except OSError:
        return ImageFont.load_default(tam)


def lamina(prompt, imagenes, titulos):
    ancho = 2 * MARGEN + len(imagenes) * LADO + 30 * (len(imagenes) - 1)
    lineas = textwrap.wrap("Prompt: " + prompt, width=ancho // 15)
    arriba = MARGEN + 34 * len(lineas) + 30
    hoja = Image.new("RGB", (ancho, arriba + 40 + LADO + MARGEN), "white")
    d = ImageDraw.Draw(hoja)
    for i, linea in enumerate(lineas):
        d.text((MARGEN, MARGEN + 34 * i), linea, fill="black", font=fuente(28))
    for i, (img, titulo) in enumerate(zip(imagenes, titulos)):
        x = MARGEN + i * (LADO + 30)
        d.text((x + LADO // 2, arriba), titulo, fill="black", font=fuente(26), anchor="ma")
        hoja.paste(img.convert("RGB").resize((LADO, LADO)), (x, arriba + 40))
    return hoja


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=0)
    ap.add_argument("--salida", default=str(RAIZ / "resultados" / "comparacion_dataset"))
    a = ap.parse_args()

    filas = [json.loads(l) for l in (RAIZ / "dataset" / "metadata.jsonl").read_text().splitlines() if l.strip()]
    if a.limite:
        filas = filas[:a.limite]
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dtype,
                                                   safety_checker=None, requires_safety_checker=False).to(device)
    pipe.load_lora_weights(RAIZ / "modelo_lora")
    pipe.set_progress_bar_config(disable=True)

    def generar(prompt):
        gen = torch.Generator("cpu").manual_seed(42)  # misma seed en A y B para que solo cambie el LoRA
        return pipe(prompt, negative_prompt=NEG, num_inference_steps=30, generator=gen).images[0]

    for n, fila in enumerate(filas, 1):
        destino = out / (Path(fila["file_name"]).stem + ".jpg")
        if destino.exists():  # así puedo reanudar si lo interrumpo
            continue
        pipe.disable_lora()
        base = generar(fila["text"])
        pipe.enable_lora()
        con_lora = generar(fila["text"])
        original = Image.open(RAIZ / "dataset" / fila["file_name"])
        lamina(fila["text"], [original, base, con_lora],
               ["Original (dataset)", "Sin LoRA", "Con LoRA"]).save(destino, quality=90)
        print(f"{n}/{len(filas)} {destino.name}", flush=True)


if __name__ == "__main__":
    main()
