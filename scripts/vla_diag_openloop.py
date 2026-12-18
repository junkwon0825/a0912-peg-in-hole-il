"""VLA diagnosis: open-loop action error along an expert rollout on a training seed (fresh chunk every 5 steps).
    python scripts/vla_diag_openloop.py 20000 red
"""
import sys, importlib.util, numpy as np
from pathlib import Path
ROOT = Path("/home/jun0/projects/a0912-peg-in-hole-il"); sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"scripts"))
from peginhole import gl  # noqa
spec = importlib.util.spec_from_file_location("ve", ROOT/"scripts/vla_evaluate.py"); ve = importlib.util.module_from_spec(spec); spec.loader.exec_module(ve)
from peginhole.env_lang import LangPegEnv, TASKS
from peginhole.expert_lang import rollout
pol = ve.VLAPolicy(ROOT/"outputs/checkpoints/vla_keep/300000/pretrained_model", ROOT/"outputs/datasets/peg_lang")
env = LangPegEnv()
seed, target = int(sys.argv[1]), sys.argv[2]
errs = []
def cb(obs, action, info, phase):
    if env.t % 5: return
    pol.reset(); p = pol(obs, TASKS[target])
    errs.append((env.t, phase, np.abs(p - action)))
    if env.t % 20 == 0: print(env.t, phase, "expert", np.round(action, 3), "policy", np.round(p, 3), flush=True)
rollout(env, seed, target, cb)
e = np.array([x[2] for x in errs]); print("mean abs err per dim", np.round(e.mean(0), 4))
