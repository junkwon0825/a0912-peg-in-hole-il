"""VLA bonus: evaluate a SmolVLA+LoRA checkpoint on the language task.

Paired design: every layout seed (LANG_VAL_SEED_START + k) is run once with each command, so both commands see
the same scenes. Metrics per command: (1) target selection = the first peg lifted is the commanded one,
(2) insertion success (base success criteria on the commanded peg), plus wrong-peg insertions.
    python scripts/vla_evaluate.py --ckpt outputs/train/vla_smolvla/checkpoints/last/pretrained_model --n 20
"""
import argparse
import csv
import importlib.util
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
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors

from peginhole import config as C
from peginhole.env_lang import LANG_VAL_SEED_START, TASKS, LangPegEnv

spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts/06_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)  # wilson(), classify()
RENAME = {"observation.images.front": "observation.images.camera1",
          "observation.images.wrist": "observation.images.camera2"}


class VLAPolicy:
    def __init__(self, path, dataset_root, n_action_steps=None, device="cuda"):
        self.device = torch.device(device)
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = Path(path)
        cfg.device = device
        if n_action_steps:
            cfg.n_action_steps = n_action_steps
        meta = LeRobotDatasetMetadata("local/a0912_peg_lang", root=dataset_root)
        self.policy = make_policy(cfg, ds_meta=meta, rename_map=RENAME)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": RENAME}})

    def reset(self):
        self.policy.reset()

    def __call__(self, obs, task):
        a = predict_action(obs, self.policy, self.device, self.pre, self.post, use_amp=False, task=task)
        return a.squeeze().cpu().numpy()


def rollout(env, policy, seed, target):
    obs = env.reset(seed, target)
    policy.reset()
    trace = []
    while env.t < C.MAX_STEPS:
        obs, info = env.step(policy(obs, TASKS[target]))
        trace.append(info)
        if info["success"]:
            break
    return trace


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=C.OUTPUTS / "datasets/peg_lang")
    ap.add_argument("--n", type=int, default=20, help="layouts; each is run with both commands")
    ap.add_argument("--start", type=int, default=LANG_VAL_SEED_START)
    ap.add_argument("--n-action-steps", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.ckpt = a.ckpt.resolve()
    policy = VLAPolicy(a.ckpt, a.dataset_root, a.n_action_steps)
    env = LangPegEnv()
    rows, t0 = [], time.time()
    for s in range(a.start, a.start + a.n):
        for target in TASKS:
            t1 = time.time()
            tr = rollout(env, policy, s, target)
            i = tr[-1]
            rows.append({"seed": s, "target": target, "first_lifted": i["first_lifted"] or "",
                         "picked_target": "" if i["picked_target"] is None else int(i["picked_target"]),
                         "success": int(i["success"]), "other_inserted": int(i["other_inserted"]),
                         "failure": "" if i["success"] else ev.classify(tr), "time_s": i["t"] / C.CONTROL_HZ,
                         "final_xy_mm": round(i["xy_dist"] * 1000, 2), "wall_s": round(time.time() - t1, 1)})
            print(rows[-1], flush=True)
    summary = {"ckpt": str(a.ckpt.relative_to(ROOT)), "seeds": [a.start, a.start + a.n - 1],
               "n_action_steps": a.n_action_steps, "seconds": round(time.time() - t0)}
    for target in list(TASKS) + ["all"]:
        r = [x for x in rows if target in ("all", x["target"])]
        pick = sum(x["picked_target"] == 1 for x in r)
        ok = sum(x["success"] for x in r)
        summary[target] = {
            "n": len(r), "picked_target": pick, "picked_target_rate": pick / len(r),
            "picked_target_wilson95": ev.wilson(pick, len(r)), "lifted_none": sum(x["first_lifted"] == "" for x in r),
            "success": ok, "success_rate": ok / len(r), "success_wilson95": ev.wilson(ok, len(r)),
            "wrong_peg_inserted": sum(x["other_inserted"] for x in r),
            "failures": dict(Counter(x["failure"] for x in r if not x["success"]))}
        print(target, summary[target], flush=True)
    out = C.OUTPUTS / "eval"
    name = f"vla_{a.ckpt.parent.name}{'_' + a.tag if a.tag else ''}"
    with open(out / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader(); w.writerows(rows)
    (out / f"{name}.json").write_text(json.dumps(summary, indent=1))
