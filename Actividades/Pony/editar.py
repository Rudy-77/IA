import argparse
import csv
import re
import time
from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from diffusers.utils import load_image

MODELO = "black-forest-labs/FLUX.2-klein-4B"

p = argparse.ArgumentParser()
p.add_argument("--prompt", required=True)
p.add_argument("--imagen", default="img/Pony.png")
p.add_argument("--pasos", type=int, default=4)
p.add_argument("--semilla", type=int, default=42)
p.add_argument("--tam", type=int, default=768)
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("dispositivo:", device)

# cargo el modelo una sola vez en bf16, que cabe bien en mis 24 GB
t0 = time.time()
pipe = DiffusionPipeline.from_pretrained(MODELO, torch_dtype=torch.bfloat16).to(device)
t_carga = time.time() - t0

# ajusto la imagen a un lado maximo y a multiplos de 16
img = load_image(args.imagen).convert("RGB")
img.thumbnail((args.tam, args.tam))
w, h = (img.width // 16) * 16, (img.height // 16) * 16
img = img.resize((w, h))

gen = torch.Generator("cpu").manual_seed(args.semilla)
t1 = time.time()
salida = pipe(
    image=img,
    prompt=args.prompt,
    num_inference_steps=args.pasos,
    height=h,
    width=w,
    generator=gen,
).images[0]
t_gen = time.time() - t1

nombre = re.sub(r"[^a-z0-9]+", "_", args.prompt.lower())[:40].strip("_")
ruta = Path("resultados") / f"flux2klein_{nombre}_{args.semilla}.png"
ruta.parent.mkdir(exist_ok=True)
salida.save(ruta)

# guardo tiempos para la comparacion del reporte
log = Path("resultados/log.csv")
nuevo = not log.exists()
with log.open("a", newline="") as f:
    wr = csv.writer(f)
    if nuevo:
        wr.writerow(["modelo", "prompt", "semilla", "pasos", "carga_s", "generacion_s", "archivo"])
    wr.writerow(["flux2-klein-4b", args.prompt, args.semilla, args.pasos,
                 round(t_carga, 1), round(t_gen, 1), ruta.name])
print(f"listo: {ruta} (generacion {t_gen:.1f}s)")
