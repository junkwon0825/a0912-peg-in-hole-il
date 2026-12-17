"""Average the weights of several checkpoints of one run (reduces constant-learning-rate jitter).

python scripts/average_checkpoints.py OUT_DIR CKPT_DIR CKPT_DIR ...   (each CKPT_DIR holds pretrained_model/)
"""
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

out, srcs = Path(sys.argv[1]) / "pretrained_model", [Path(p) / "pretrained_model" for p in sys.argv[2:]]
shutil.copytree(srcs[-1], out)  # config and normalisation files; fails if the output already exists
ws = [load_file(s / "model.safetensors") for s in srcs]
avg = {k: sum(w[k].double() for w in ws).div(len(ws)).to(v.dtype) if v.is_floating_point() else v
       for k, v in ws[-1].items()}
save_file(avg, out / "model.safetensors", metadata={"format": "pt"})
print(f"averaged {len(ws)} checkpoints -> {out}")
