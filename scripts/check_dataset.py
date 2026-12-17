"""Gate 3b: reload the dataset, check shapes/frame counts, replay stored actions in the simulator."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import imageio.v2 as imageio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from peginhole import config as C
from peginhole.env import PegInHoleEnv
from peginhole.expert import rollout

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=C.OUTPUTS / "datasets" / "peg_in_hole")
ap.add_argument("--replay", type=int, default=5)
a = ap.parse_args()
ds = LeRobotDataset("local/a0912_peg_in_hole", root=a.root)
st = json.loads((a.root / "collection_stats.json").read_text())
print("episodes", ds.num_episodes, "frames", ds.num_frames, "fps", ds.fps, "| expected", st["saved"], st["total_frames"])
x = ds[0]
for k, v in x.items():
    print(f"  {k:28s}", tuple(v.shape) if hasattr(v, "shape") else v, getattr(v, "dtype", ""))
ok = ds.num_episodes == st["saved"] and ds.num_frames == st["total_frames"]
ok &= tuple(x["action"].shape) == (7,) and tuple(x["observation.state"].shape) == (7,)
ok &= all(tuple(x[f"observation.images.{c}"].shape) == (3, C.IMG_H, C.IMG_W) for c in C.CAMERAS)

cols = ds.hf_dataset.with_format("numpy")
ep_idx, act, state = np.asarray(cols["episode_index"]), np.stack(cols["action"]), np.stack(cols["observation.state"])
ok &= np.isfinite(act).all() and np.isfinite(state).all()
print("action min", act.min(0).round(3), "max", act.max(0).round(3))

env = PegInHoleEnv()
eps = np.random.default_rng(1).choice(ds.num_episodes, min(a.replay, ds.num_episodes), replace=False)
for n, e in enumerate(eps):
    idx = np.where(ep_idx == e)[0]
    obs = env.reset(st["episode_seeds"][e])
    if n == 0:  # decoded video must show the same scene as a fresh render (codec loss only)
        for c in C.CAMERAS:
            k = f"observation.images.{c}"
            dec = (ds[int(idx[0])][k].numpy().transpose(1, 2, 0) * 255).round()
            diff = np.abs(dec - obs[k].astype(float)).mean()
            print(f"  video vs render {c}: mean abs diff {diff:.2f}/255")
            ok &= diff < 5
            imageio.imwrite(C.OUTPUTS / f"decoded_{c}.png", dec.astype(np.uint8))
    err = 0.0
    if st.get("noise"):  # the stored actions are the clean labels, so repeat the disturbed rollout instead
        got = []
        info, _ = rollout(env, st["episode_seeds"][e], lambda o, u, i, p: got.append((o["observation.state"], u)), True)
        err = max(np.abs(np.stack([x for x, _ in got]) - state[idx]).max(), np.abs(np.stack([y for _, y in got]) - act[idx]).max())
        ok &= err < 1e-3
    for i in ([] if st.get("noise") else idx):
        err = max(err, np.abs(env.state() - state[i]).max())
        obs, info = env.step(act[i])
    print(f"  replay episode {e} (seed {st['episode_seeds'][e]}): success={info['success']} max state diff {err:.1e}")
    ok &= info["success"]
env.close()
print("GATE 3b:", "PASS" if ok else "FAIL")
sys.exit(not ok)
