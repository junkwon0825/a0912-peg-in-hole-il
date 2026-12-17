"""Collect successful expert episodes into a local LeRobotDataset (nothing is uploaded)."""
import argparse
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
from peginhole.env import PegInHoleEnv
from peginhole.expert import rollout

REPO_ID = "local/a0912_peg_in_hole"
NAMES = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]


def features():
    f = {k: {"dtype": "float32", "shape": (7,), "names": NAMES} for k in ("observation.state", "action")}
    for c in C.CAMERAS:
        f[f"observation.images.{c}"] = {"dtype": "video", "shape": (C.IMG_H, C.IMG_W, 3),
                                        "names": ["height", "width", "channels"]}
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=150, help="number of successful episodes to store")
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--root", type=Path, default=C.OUTPUTS / "datasets" / "peg_in_hole")
    ap.add_argument("--noise", action="store_true", help="DART-style: execute disturbed actions, store the clean ones")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.root.exists():
        if not a.overwrite:
            sys.exit(f"{a.root} exists; pass --overwrite to replace it")
        shutil.rmtree(a.root)

    ds = LeRobotDataset.create(REPO_ID, fps=C.CONTROL_HZ, features=features(), root=a.root,
                               robot_type="doosan_a0912_robotiq_2f85", use_videos=True,
                               image_writer_threads=8, rgb_encoder=RGBEncoderConfig(crf=23))
    env = PegInHoleEnv()
    t0, seed, kept, lengths, dropped = time.time(), a.start_seed, [], [], []

    def record(obs, action, info, phase):
        ds.add_frame({**obs, "action": action, "task": C.TASK})

    while len(kept) < a.episodes:
        assert C.TRAIN_SEEDS[0] <= seed <= C.TRAIN_SEEDS[1], "ran out of training seeds"
        info, trace = rollout(env, seed, record, a.noise)
        if info["success"]:
            ds.save_episode()
            kept.append(seed)
            lengths.append(len(trace))
        else:
            ds.clear_episode_buffer()
            dropped.append(seed)
        seed += 1
        if len(kept) % 10 == 0:
            print(f"{len(kept)}/{a.episodes} episodes, {time.time() - t0:.0f} s", flush=True)
    ds.finalize()
    env.close()
    stats = {"noise": a.noise, "attempts": len(kept) + len(dropped), "saved": len(kept), "dropped_seeds": dropped,
             "mean_length": float(np.mean(lengths)), "min_length": min(lengths), "max_length": max(lengths),
             "total_frames": int(sum(lengths)), "seconds": round(time.time() - t0, 1), "episode_seeds": kept}
    (a.root / "collection_stats.json").write_text(json.dumps(stats, indent=1))
    print({k: v for k, v in stats.items() if k != "episode_seeds"})
