"""Comparación A/B en local: Stable Diffusion 1.5 solo vs + LoRA (misma seed y prompt).

Uso:
    python scripts/generar.py --lora modelo_lora
    python scripts/generar.py --lora modelo_lora --prompt "bloodborne concept art, a beast in a snowy forest" --seeds 42 7 123
Prueba CUDA, luego MPS (Mac) y al final CPU. En Mac sin CUDA solo sirve para inferencia;
el entrenamiento lo hago en Colab.
"""
import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
NEG = "blurry, low quality, watermark, text"
PROMPT = "bloodborne concept art, a gothic cathedral street at dusk with lamp posts and a lone hunter in a tricorn hat"

ap = argparse.ArgumentParser()
ap.add_argument("--lora", default="modelo_lora", help="carpeta con pytorch_lora_weights.safetensors")
ap.add_argument("--prompt", default=PROMPT)
ap.add_argument("--seeds", type=int, nargs="+", default=[42])
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--salida", default="resultados")
a = ap.parse_args()

# aquí elijo el dispositivo: CUDA primero, luego MPS (Apple Silicon) y si no CPU
if torch.cuda.is_available():
    device, dtype = "cuda", torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
else:
    device, dtype = "cpu", torch.float32
print("dispositivo:", device)

out = Path(a.salida)
out.mkdir(exist_ok=True)
# quito el safety checker porque con arte oscuro da falsos positivos (imágenes negras)
pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=dtype,
                                               safety_checker=None, requires_safety_checker=False).to(device)
pipe.set_progress_bar_config(disable=True)


def generar(seed):
    # el generador va en CPU para que la seed sea reproducible igual en cualquier dispositivo
    gen = torch.Generator("cpu").manual_seed(seed)
    return pipe(a.prompt, negative_prompt=NEG, num_inference_steps=a.steps, generator=gen).images[0]


# Experimento A: modelo original
for s in a.seeds:
    nombre = "comparacion_A_base.png" if s == 42 else f"comparacion_A_base_seed{s}.png"
    generar(s).save(out / nombre)
    print("guardado", out / nombre)

# Experimento B: mismo prompt y seeds, con el LoRA
pipe.load_lora_weights(a.lora)
for s in a.seeds:
    nombre = "comparacion_B_lora.png" if s == 42 else f"comparacion_B_lora_seed{s}.png"
    generar(s).save(out / nombre)
    print("guardado", out / nombre)
