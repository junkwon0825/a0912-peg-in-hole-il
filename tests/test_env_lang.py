"""Language-task env: judging which peg went into the hole; the base env must be untouched."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from peginhole import config as C
from peginhole.env import PegInHoleEnv
from peginhole.env_lang import LangPegEnv


@pytest.fixture(scope="module")
def env():
    e = LangPegEnv(render=False)
    yield e
    e.close()


def put_in_hole(env, target, color, settle=20):
    env.reset(20000, target)
    keep = (env.peg_bid, env.peg_gid, env.peg_qadr)
    env._point(color)
    h = env.hole_pos
    env.set_peg([h[0], h[1], h[2] - 0.025 + C.PEG_HEIGHT / 2])
    env.peg_bid, env.peg_gid, env.peg_qadr = keep
    for _ in range(settle):
        _, info = env.step(np.r_[env.d.qpos[env.qadr], 0.0])
    return info


@pytest.mark.parametrize("target", ["red", "blue"])
def test_commanded_peg_in_hole_is_success(env, target):
    i = put_in_hole(env, target, target)
    assert i["success"] and not i["other_inserted"], i


@pytest.mark.parametrize("target,other", [("red", "blue"), ("blue", "red")])
def test_wrong_peg_in_hole_is_failure(env, target, other):
    i = put_in_hole(env, target, other)
    assert not i["success"] and i["other_inserted"], i


def test_layout_independent_of_target(env):
    env.reset(20001, "red")
    a = {c: env.d.xpos[env.ids[c][0]].copy() for c in ("red", "blue")}
    env.reset(20001, "blue")
    b = {c: env.d.xpos[env.ids[c][0]].copy() for c in ("red", "blue")}
    assert all(np.allclose(a[c], b[c]) for c in a)


def test_base_env_unchanged():
    e = PegInHoleEnv(render=False)
    assert e.m.nbody == LangPegEnv(render=False).m.nbody - 1
    assert np.allclose(e.m.geom("hole_px").rgba, [0.10, 0.30, 0.75, 1])
