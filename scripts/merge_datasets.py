"""Merge local datasets: python scripts/merge_datasets.py OUT IN1 IN2 ..."""
import json
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

out, *roots = map(Path, sys.argv[1:])
if out.exists():
    sys.exit(f"{out} exists")
parts = [LeRobotDataset("local/a0912_peg_in_hole", root=r) for r in roots]
m = merge_datasets(parts, "local/a0912_peg_in_hole", out)
info = [json.loads((r / "collection_stats.json").read_text()) for r in roots]
seeds = [s for i in info for s in i["episode_seeds"]]
assert len(set(seeds)) == len(seeds) == m.num_episodes == sum(p.num_episodes for p in parts)
assert m.num_frames == sum(p.num_frames for p in parts)
# every merged row and one decoded frame per part must equal the source
get = lambda d, k: np.stack(d.hf_dataset.with_format("numpy")[k])
for k in ("action", "observation.state"):
    assert np.array_equal(get(m, k), np.concatenate([get(p, k) for p in parts])), k
off = 0
for p in parts:
    for i in (0, p.num_frames // 2, p.num_frames - 1):
        for c in ("front", "wrist"):
            k = f"observation.images.{c}"
            d = (m[off + i][k] - p[i][k]).abs().max().item()
            assert d < 1e-6, (k, i, d)
    off += p.num_frames
(out / "merge_info.json").write_text(json.dumps({"parts": [str(r) for r in roots], "episode_seeds": seeds,
                                                 "episodes": m.num_episodes, "frames": m.num_frames}, indent=1))
print("merged", m.num_episodes, "episodes", m.num_frames, "frames; rows and sampled video frames equal the sources")
