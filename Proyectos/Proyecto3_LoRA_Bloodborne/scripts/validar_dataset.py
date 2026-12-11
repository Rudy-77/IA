"""Comprueba dataset/metadata.jsonl antes de subirlo a Colab (parte A.3 de la guía)."""
import json
import sys
from pathlib import Path

# por defecto valido ../dataset; también acepto otra ruta como argumento
ds = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "dataset"
meta = ds / "metadata.jsonl"
assert meta.exists(), "Falta metadata.jsonl"

n_ok = 0
captions = set()
with meta.open(encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        img = ds / row["file_name"]
        assert "/" not in row["file_name"], f"Línea {i}: file_name debe ir sin carpetas"
        assert img.exists(), f"Línea {i}: no existe {img}"
        assert "text" in row and row["text"].strip(), f"Línea {i}: caption vacío"
        assert row["text"] not in captions, f"Línea {i}: caption repetido"
        captions.add(row["text"])
        n_ok += 1
print(f"OK: {n_ok} pares imagen+caption")
