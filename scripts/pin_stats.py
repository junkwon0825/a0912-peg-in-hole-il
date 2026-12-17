"""Keep a checkpoint's normalisation when training continues on another dataset.

lerobot-train --policy.path=... replaces the state/action mean and std by those of the new dataset, so the old
weights would be decoded with different numbers (about 10 mm of TCP shift for our data). This writes the
checkpoint's mean/std into the dataset's meta/stats.json; the dataset's own values stay in meta/stats_own.json.
  python scripts/pin_stats.py DATASET_ROOT CKPT/pretrained_model
"""
import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file

root, ckpt = map(Path, sys.argv[1:])
f, own = root / "meta/stats.json", root / "meta/stats_own.json"
if not own.exists():
    shutil.copy(f, own)
stats = json.loads(own.read_text())
old = load_file(next(ckpt.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")))
for k in ("observation.state", "action"):
    for s in ("mean", "std"):
        stats[k][s] = [float(v) for v in old[f"{k}.{s}"].flatten()]
f.write_text(json.dumps(stats, indent=4))
print("pinned state/action mean and std to", ckpt)
