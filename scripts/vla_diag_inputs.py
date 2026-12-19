"""VLA diagnosis (no retraining): (a) dataset frame vs live render, (b) offline action error on dataset episodes,
(c) closed-loop on training seeds. Uses the same VLAPolicy/predict_action path as vla_evaluate.py.
    python scripts/vla_diag_inputs.py --ckpts 100000 300000 --episodes 0 1 51
Writes outputs/eval/vla_diag_inputs.json
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from peginhole import config as C
from peginhole.env_lang import TASKS, LangPegEnv

spec = importlib.util.spec_from_file_location("ve", ROOT / "scripts/vla_evaluate.py")
ve = importlib.util.module_from_spec(spec); spec.loader.exec_module(ve)
DS = C.OUTPUTS / "datasets/peg_lang"
JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]


def to_obs(item):  # dataset item (CHW float) -> env-style obs (HWC uint8 / float32 state), as the robot loop gives
    o = {"observation.state": item["observation.state"].numpy().astype(np.float32)}
    for c in ("front", "wrist"):
        o[f"observation.images.{c}"] = (item[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["100000", "300000"])
    ap.add_argument("--episodes", nargs="+", type=int, default=[0, 1, 51])
    a = ap.parse_args()
    ds = LeRobotDataset("local/a0912_peg_lang", root=DS)
    seeds = json.load(open(DS / "collection_stats.json"))["seeds"]
    ep_seed = {}  # episodes were saved in collection order: seeds sorted ascending
    for i, s in enumerate(sorted(seeds["red"] + seeds["blue"])):
        ep_seed[i] = (s, "red" if s in seeds["red"] else "blue")
    env = LangPegEnv()
    out = {"episodes": {e: ep_seed[e] for e in a.episodes}}
    # (a) dataset (AV1-decoded) frame vs live render of the same state, frame 0 of each episode
    img = {}
    for e in a.episodes:
        s, tgt = ep_seed[e]
        live = env.reset(s, tgt)
        item = ds[int(ds.meta.episodes["dataset_from_index"][e])]
        assert item["task"] == TASKS[tgt], (item["task"], tgt)
        d = to_obs(item)
        img[e] = {c: {"mean_abs_px": float(np.abs(d[k].astype(int) - live[k].astype(int)).mean()),
                      "shape_ds": list(d[k].shape), "shape_live": list(live[k].shape)}
                  for c, k in (("front", "observation.images.front"), ("wrist", "observation.images.wrist"))}
        img[e]["state_max_abs"] = float(np.abs(d["observation.state"] - live["observation.state"]).max())
    out["image_vs_live"] = img
    print(json.dumps(img), flush=True)
    for ck in a.ckpts:
        pol = ve.VLAPolicy(ROOT / f"outputs/checkpoints/vla_keep/{ck}/pretrained_model", DS)
        # (b) offline: every frame, fresh chunk, first action vs dataset action
        off = {}
        for e in a.episodes:
            lo, hi = int(ds.meta.episodes["dataset_from_index"][e]), int(ds.meta.episodes["dataset_to_index"][e])
            err = []
            for i in range(lo, hi):
                it = ds[i]
                pol.reset()
                err.append(np.abs(pol(to_obs(it), it["task"]) - it["action"].numpy()))
            err = np.array(err)
            off[e] = {"frames": hi - lo, "mean_abs": dict(zip(JOINTS, err.mean(0).round(4).tolist())),
                      "max_abs": dict(zip(JOINTS, err.max(0).round(4).tolist()))}
            print(ck, "offline", e, off[e], flush=True)
        # (c) closed loop on training seeds with their training command
        cl = []
        for tgt in ("red", "blue"):
            for s in seeds[tgt][:5]:
                i = ve.rollout(env, pol, s, tgt)[-1]
                cl.append({"seed": s, "target": tgt, "first_lifted": i["first_lifted"],
                           "grasped_target": i["first_lifted"] == tgt, "success": bool(i["success"])})
                print(ck, cl[-1], flush=True)
        out[ck] = {"offline": off, "closed_loop": cl,
                   "closed_loop_grasped_target": sum(x["grasped_target"] for x in cl),
                   "closed_loop_success": sum(x["success"] for x in cl), "n": len(cl)}
    (C.OUTPUTS / "eval/vla_diag_inputs.json").write_text(json.dumps(out, indent=1, default=str))
