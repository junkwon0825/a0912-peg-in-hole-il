"""VLA diagnosis: closed-loop on TRAINING layouts, with the trained command and with the swapped one.
    python scripts/vla_diag_trainseeds.py 300000
"""
import sys, importlib.util, json
from pathlib import Path
ROOT = Path("/home/jun0/projects/a0912-peg-in-hole-il"); sys.path.insert(0, str(ROOT/"src"))
from peginhole import gl  # noqa
spec = importlib.util.spec_from_file_location("ve", ROOT/"scripts/vla_evaluate.py"); ve = importlib.util.module_from_spec(spec); spec.loader.exec_module(ve)
from peginhole.env_lang import LangPegEnv
ck = sys.argv[1]
pol = ve.VLAPolicy(ROOT/f"outputs/checkpoints/vla_keep/{ck}/pretrained_model", ROOT/"outputs/datasets/peg_lang")
env = LangPegEnv()
st = json.load(open(ROOT/"outputs/datasets/peg_lang/collection_stats.json")) if (ROOT/"outputs/datasets/peg_lang/collection_stats.json").exists() else None
seeds = st["seeds"] if st else {"red": [20000, 20002, 20004, 20006, 20008], "blue": [20001, 20003, 20005, 20007, 20009]}
for tgt in ("red", "blue"):
    for s in seeds[tgt][:5]:
        i = ve.rollout(env, pol, s, tgt)[-1]
        # same layout, other command (unseen pairing)
        o = "blue" if tgt == "red" else "red"
        j = ve.rollout(env, pol, s, o)[-1]
        print(ck, s, "trained cmd", tgt, "first", i["first_lifted"], "succ", i["success"], "| swapped cmd", o, "first", j["first_lifted"], "succ", j["success"], flush=True)
