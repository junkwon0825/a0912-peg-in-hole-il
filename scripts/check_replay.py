"""Replay every stored episode in the current simulator (no rendering): success and state deviation.

Needed whenever physics parameters change after the data was collected.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pyarrow.parquet as pq

from peginhole import config as C
from peginhole.env import PegInHoleEnv

root = C.OUTPUTS / "datasets" / "peg_in_hole"
seeds = json.loads((root / "collection_stats.json").read_text())["episode_seeds"]
t = pq.ParquetDataset(sorted((root / "data").rglob("*.parquet"))).read(["episode_index", "action", "observation.state"])
ep, act, st = np.array(t["episode_index"]), np.array(t["action"].to_pylist()), np.array(t["observation.state"].to_pylist())
env = PegInHoleEnv(render=False)
ok, dev, pen = 0, np.zeros(7), 0.0
for e, s in enumerate(seeds):
    env.reset(s)
    for i in np.where(ep == e)[0]:
        dev = np.maximum(dev, np.abs(env.state() - st[i]))
        _, info = env.step(act[i])
        pen = max(pen, info["wall_pen"])
    ok += info["success"]
print(f"replay success {ok}/{len(seeds)}; max |state - stored|: arm {dev[:6].max():.5f} rad, gripper {dev[6]:.4f}; "
      f"max wall penetration {pen * 1000:.2f} mm")
sys.exit(ok != len(seeds))
