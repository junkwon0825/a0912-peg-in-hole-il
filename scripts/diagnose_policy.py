"""Where does the policy lose accuracy? Open-loop chunk error along expert trajectories, as TCP error in mm.

dataset : training frames decoded from the stored video        (training fit)
train   : same seeds, observations rendered live               (train/inference input mismatch)
val     : unseen layouts, observations rendered live           (generalisation)
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from peginhole import config as C
from peginhole.env import PegInHoleEnv
from peginhole.expert import rollout
from peginhole.ik import DLSIK

spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts/06_evaluate.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--stride", type=int, default=4)
a = ap.parse_args()
pol = ev.Policy(a.ckpt.resolve())
H = pol.policy.config.chunk_size
env = PegInHoleEnv()
ik = DLSIK(env.m)


@torch.no_grad()
def chunks(states, fronts, wrists):
    """uint8 HWC images, float states -> (N, H, 7) actions in real units."""
    out = []
    for i in range(0, len(states), 16):
        im = lambda x: torch.from_numpy(np.stack(x[i:i + 16])).permute(0, 3, 1, 2).float() / 255
        b = pol.pre({"observation.state": torch.from_numpy(np.stack(states[i:i + 16])).float(),
                     "observation.images.front": im(fronts), "observation.images.wrist": im(wrists)})
        c = pol.policy.predict_action_chunk(b)
        out.append(pol.post(c).cpu().numpy())
    return np.concatenate(out)


err = defaultdict(lambda: defaultdict(list))  # source -> (phase, horizon) -> signed xyz error [m]


def score(src, ts, pred, act, phases):
    for t, p in zip(ts, pred):
        for h in (0, 9, 19, 49):
            if t + h < len(act):
                e = ik.fk(p[h, :6])[0] - ik.fk(act[t + h, :6])[0]
                err[src][(phases[t + h], h)].append([*e, p[h, 6] - act[t + h, 6]])


ds = LeRobotDataset("local/a0912_peg_in_hole", root=C.OUTPUTS / "datasets/peg_in_hole")
ep = np.array(ds.hf_dataset["episode_index"])
for src, seeds in (("train", range(a.n)), ("val", range(ev.VAL_SEED_START, ev.VAL_SEED_START + a.n))):
    for s in seeds:
        R = []
        rollout(env, s, lambda o, act, i, ph: R.append((o, act, ph)))
        act, ph = np.stack([r[1] for r in R]), [r[2] for r in R]
        ts = list(range(0, len(R), a.stride))
        get = lambda k: [R[t][0][k] for t in ts]
        score(src, ts, chunks(get("observation.state"), get("observation.images.front"),
                              get("observation.images.wrist")), act, ph)
        if src == "train":
            i0 = int(np.argmax(ep == s))
            F = [ds[i0 + t] for t in ts]
            # stored actions differ slightly from a live rollout: contacts were stiffened after collection
            act = np.stack(ds.hf_dataset["action"][i0:i0 + len(R)])
            assert int(ds.hf_dataset["episode_index"][i0 + len(R) - 1]) == s and \
                np.abs(act - np.stack([r[1] for r in R])).max() < 0.02, "episode/seed mismatch"
            hwc = lambda k: [(f[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for f in F]
            score("dataset", ts, chunks([f["observation.state"].numpy() for f in F],
                                        hwc("observation.images.front"), hwc("observation.images.wrist")), act, ph)
res = {}
for src in ("dataset", "train", "val"):  # signed mean over all first actions: a shared offset, not scatter
    e = np.concatenate([err[src][k] for k in err[src] if k[1] == 0])[:, :3] * 1000
    res[f"bias/{src}"] = e.mean(0).round(2).tolist()
    print(f"bias {src:8s} xyz mean {e.mean(0).round(2)} std {e.std(0).round(2)} mm, n={len(e)}")
for (phase, h) in sorted(err["val"], key=lambda k: (k[1], ["approach", "descend", "grasp", "lift", "transfer", "align", "insert", "release", "retreat", "done"].index(k[0]))):
    row = {}
    for src in ("dataset", "train", "val"):
        e = np.array(err[src].get((phase, h), [[np.nan] * 4]))
        xy = np.linalg.norm(e[:, :2], axis=1) * 1000
        row[src] = [round(float(np.median(xy)), 2), round(float(np.percentile(xy, 90)), 2),
                    round(float(np.median(np.abs(e[:, 2])) * 1000), 2), round(float(np.abs(e[:, 3]).mean()), 3), len(e)]
    res[f"h{h + 1}/{phase}"] = row
    print(f"h={h + 1:2d} {phase:9s} " + "  ".join(f"{k}: xy {v[0]:6.2f} (p90 {v[1]:6.2f}) z {v[2]:5.2f} grip {v[3]:.3f} n={v[4]}" for k, v in row.items()))
out = C.OUTPUTS / "eval" / f"openloop_{a.ckpt.resolve().parent.name}_n{a.n}.json"
out.write_text(json.dumps(res, indent=1))
