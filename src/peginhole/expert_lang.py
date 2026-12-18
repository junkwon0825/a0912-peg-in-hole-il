"""Scripted expert for the language task: the unchanged Expert, run on LangPegEnv with a commanded target."""
import numpy as np

from . import config as C
from .expert import Expert


def rollout(env, seed, target, on_step=None):
    """Like expert.rollout (no noise). on_step(obs, action, info_after, phase) with obs taken BEFORE the action."""
    obs = env.reset(seed, target)
    ex = Expert(env)
    info = env.info()
    n = 0
    for a in ex.actions():
        phase = ex.phase
        nxt, info = env.step(a)
        if on_step:
            on_step(obs, a, info, phase)
        obs, n = nxt, n + 1
        if env.t >= C.MAX_STEPS:
            break
    return info, n
