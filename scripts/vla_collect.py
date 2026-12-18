"""VLA bonus: collect successful expert episodes of the language task into a separate local LeRobotDataset.

Seeds from LANG_TRAIN_SEEDS; command = red for even seeds, blue for odd ones, until --per-color of each are stored.
Every frame's `task` field holds the command string.
    python scripts/vla_collect.py --per-color 50
"""
import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from peginhole import gl  # noqa: F401
import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from peginhole import config as C
from peginhole.env_lang import LANG_TRAIN_SEEDS, TASKS, LangPegEnv
from peginhole.expert_lang import rollout

spec = importlib.util.spec_from_file_location("collect", ROOT / "scripts/04_collect_dataset.py")
col = importlib.util.module_from_spec(spec)
spec.loader.exec_module(col)  # features(): same state/action/camera layout as the ACT dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-color", type=int, default=50)
    ap.add_argument("--root", type=Path, default=C.OUTPUTS / "datasets" / "peg_lang")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.root.exists():
        if not a.overwrite:
            sys.exit(f"{a.root} exists; pass --overwrite to replace it")
        shutil.rmtree(a.root)
    ds = LeRobotDataset.create("local/a0912_peg_lang", fps=C.CONTROL_HZ, features=col.features(), root=a.root,
                               robot_type="doosan_a0912_robotiq_2f85", use_videos=True,
                               image_writer_threads=8, rgb_encoder=RGBEncoderConfig(crf=23))
    env = LangPegEnv()
    t0, seed = time.time(), LANG_TRAIN_SEEDS[0]
    kept = {"red": [], "blue": []}
    dropped, lengths = [], []
    while min(len(v) for v in kept.values()) < a.per_color:
        assert seed <= LANG_TRAIN_SEEDS[1], "ran out of seeds"
        target = "red" if seed % 2 == 0 else "blue"
        if len(kept[target]) >= a.per_color:
            seed += 1
            continue
        task = TASKS[target]

        def record(obs, action, info, phase):
            ds.add_frame({**obs, "action": action, "task": task})

        try:
            info, n = rollout(env, seed, target, record)
            ok = info["success"] and info["first_lifted"] == target and not info["other_inserted"]
        except RuntimeError as e:  # IK failure
            print(seed, e)
            ok = False
        if ok:
            ds.save_episode()
            kept[target].append(seed)
            lengths.append(n)
        else:
            ds.clear_episode_buffer()
            dropped.append(seed)
        seed += 1
        k = sum(len(v) for v in kept.values())
        if ok and k % 10 == 0:
            print(f"{k} episodes, {time.time() - t0:.0f} s", flush=True)
    ds.finalize()
    env.close()
    stats = {"per_color": a.per_color, "attempts": sum(len(v) for v in kept.values()) + len(dropped),
             "dropped_seeds": dropped, "mean_length": float(np.mean(lengths)), "min_length": min(lengths),
             "max_length": max(lengths), "total_frames": int(sum(lengths)), "seconds": round(time.time() - t0, 1),
             "seeds": kept, "tasks": TASKS}
    (a.root / "collection_stats.json").write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k != "seeds"})
