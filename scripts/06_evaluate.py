"""Evaluate an ACT checkpoint in simulation: success rate, Wilson 95% CI, automatic failure types.

--split val  : seeds 50000+  (choose checkpoint / inference settings here)
--split test : seeds 100000+ (final numbers only; conditions 'id' and 'ood')
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import numpy as np
import torch
from lerobot.common.control_utils import predict_action
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from peginhole import config as C
from peginhole.env import PegInHoleEnv

VAL_SEED_START = 50000
COND_OFFSET = {"id": 0, "ood": 1000}  # seeds are tied to the condition, not to argument order


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class Policy:
    def __init__(self, path, n_action_steps=None, ensemble=None, device="cuda"):
        self.device = torch.device(device)
        self.policy = ACTPolicy.from_pretrained(path)
        cfg = self.policy.config
        if ensemble is not None:
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
            cfg.temporal_ensemble_coeff, cfg.n_action_steps = ensemble, 1
            self.policy.temporal_ensembler = ACTTemporalEnsembler(ensemble, cfg.chunk_size)
        elif n_action_steps:
            cfg.n_action_steps = n_action_steps
        self.policy.to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device}})

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        a = predict_action(obs, self.policy, self.device, self.pre, self.post, use_amp=False, task=C.TASK)
        return a.squeeze().cpu().numpy()


def classify(trace):
    """Failure type from the rollout history. Geometry thresholds are only for labelling, not for success."""
    last = trace[-1]
    held = [k for k, i in enumerate(trace) if i["grasped"] and i["peg_bottom_z"] > 0.01]
    if not held:
        return "grasp_fail"  # never lifted by 1 cm between both fingers
    if last["criteria"]["depth"] and last["criteria"]["xy"]:
        return "not_released"  # inserted, but the gripper did not let go in time
    entered = any(i["depth"] > 0.002 and i["xy_dist"] < 0.006 for i in trace)
    if entered and last["xy_dist"] < 0.03:
        return "jammed"
    near = min(trace[k]["xy_dist"] for k in held) < 0.03
    if any(i["touch"] for i in trace[-10:]):  # still holding the peg at the end
        return "misaligned" if near else "timeout"
    return "misaligned" if trace[held[-1]]["xy_dist"] < 0.03 else "dropped_in_transfer"


def insertion_error(trace):
    """Peg-hole xy distance [mm] when the held peg first comes down to 6 mm above the hole top, else None."""
    lifted = False
    for i in trace:
        lifted |= i["grasped"] and i["depth"] < -0.02
        if lifted and i["touch"] and i["depth"] > -0.006 and i["xy_dist"] < 0.03:
            return i["xy_dist"] * 1000
    return None


def rollout(env, policy, seed, on_step=None):
    obs = env.reset(seed)
    policy.reset()
    trace = []
    while env.t < C.MAX_STEPS:
        a = policy(obs)
        obs, info = env.step(a)
        trace.append(info)
        if on_step:
            on_step(obs, info)
        if info["success"]:
            break
    return trace


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=C.OUTPUTS / "train/act_peg/checkpoints/last/pretrained_model")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--conditions", nargs="+", default=None, choices=["id", "ood"])
    ap.add_argument("--n", type=int, help="default: 30 for val (seeds 50000-50029), 50 for test")
    ap.add_argument("--n-action-steps", type=int)
    ap.add_argument("--ensemble", type=float)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.n = a.n or (30 if a.split == "val" else 50)
    a.conditions = a.conditions or (["id"] if a.split == "val" else ["id", "ood"])
    a.ckpt = a.ckpt.resolve()  # 'last' is a moving symlink: pin and record the real step
    policy = Policy(a.ckpt, a.n_action_steps, a.ensemble)
    start = VAL_SEED_START if a.split == "val" else C.EVAL_SEED_START
    out = C.OUTPUTS / "eval"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.split}_{a.ckpt.parent.name}{'_' + a.tag if a.tag else ''}"
    if a.split == "test" and (out / f"{name}.json").exists():
        sys.exit(f"{name} already evaluated; the test split is not meant to be re-run")
    rows, summary = [], {"ckpt": str(a.ckpt.relative_to(ROOT)), "split": a.split,
                         "n_action_steps": policy.policy.config.n_action_steps, "ensemble": a.ensemble}
    for cond in a.conditions:
        env = PegInHoleEnv(region_scale=1.0 if cond == "id" else C.OOD_SCALE)
        t0 = time.time()
        for s in range(start + COND_OFFSET[cond], start + COND_OFFSET[cond] + a.n):
            tr = rollout(env, policy, s)
            i = tr[-1]
            rows.append({"condition": cond, "seed": s, "success": int(i["success"]),
                         "time_s": i["t"] / C.CONTROL_HZ, "failure": "" if i["success"] else classify(tr),
                         "insert_xy_mm": insertion_error(tr),
                         "final_xy_mm": round(i["xy_dist"] * 1000, 2), "final_depth_mm": round(i["depth"] * 1000, 2),
                         "max_wall_pen_mm": round(max(x["wall_pen"] for x in tr) * 1000, 2),
                         "peg_x": round(tr[0]["peg_pos"][0], 4), "peg_y": round(tr[0]["peg_pos"][1], 4),
                         "hole_x": round(i["hole_pos"][0], 4), "hole_y": round(i["hole_pos"][1], 4)})
        env.close()
        r = [x for x in rows if x["condition"] == cond]
        ok = [x for x in r if x["success"]]
        lo, hi = wilson(len(ok), len(r))
        e = [x["insert_xy_mm"] for x in r if x["insert_xy_mm"] is not None]
        summary[cond] = {"insert_xy_mm": {"n": len(e), "mean": float(np.mean(e)) if e else None,
                                          "median": float(np.median(e)) if e else None}, "success": len(ok), "n": len(r), "rate": len(ok) / len(r), "wilson95": [lo, hi],
                         "mean_time_s": float(np.mean([x["time_s"] for x in ok])) if ok else None,
                         "failures": dict(Counter(x["failure"] for x in r if not x["success"]))}
        print(f"{cond}: {len(ok)}/{len(r)} = {len(ok) / len(r):.1%}  95% CI [{lo:.1%}, {hi:.1%}]  "
              f"mean time {summary[cond]['mean_time_s']}  failures {summary[cond]['failures']}  insert xy {summary[cond]['insert_xy_mm']}  "
              f"({time.time() - t0:.0f} s)", flush=True)
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader(); w.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
