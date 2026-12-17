import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from peginhole import config as C
from peginhole.env import PegInHoleEnv


@pytest.fixture(scope="module")
def env():
    e = PegInHoleEnv(render=False)
    yield e
    e.close()


def place(env, offset, quat=(1, 0, 0, 0), grip=0.0, settle=20):
    """Teleport the peg relative to the hole axis (z = peg bottom rel. to hole top) and simulate."""
    env.reset(0)
    h = env.hole_pos
    env.set_peg([h[0] + offset[0], h[1] + offset[1], h[2] + offset[2] + C.PEG_HEIGHT / 2], quat)
    a = np.r_[C.HOME_Q, grip]
    for _ in range(settle):
        _, info = env.step(a)
    return info


def test_inserted_is_success(env):
    i = place(env, (0, 0, -0.025))
    assert i["success"], i


def test_on_top_is_failure(env):
    i = place(env, (0.015, 0, 0.001))  # resting across the rim
    assert not i["success"]
    assert not i["criteria"]["depth"], i


def test_hovering_above_is_failure(env):
    env.reset(0)
    h = env.hole_pos
    env.set_peg([h[0], h[1], h[2] + .005 + C.PEG_HEIGHT / 2])
    mujoco.mj_forward(env.m, env.d)
    assert not env.info()["success"]


def test_on_table_is_failure(env):
    env.reset(0)
    assert not env.info()["success"]
    # beside the fixture: bottom is 40 mm below the hole top, but xy must reject it
    i = place(env, (0.06, 0, -C.HOLE_TOP_Z))
    assert i["criteria"]["depth"] and not i["criteria"]["xy"] and not i["success"]


def test_gripper_closed_is_failure(env):
    i = place(env, (0, 0, -0.025), grip=1.0)
    assert i["criteria"]["depth"] and not i["criteria"]["released"] and not i["success"]


def test_timeout_is_failure(env):
    place(env, (0, 0, -0.025))
    env.t = C.MAX_STEPS
    _, i = env.step(np.r_[C.HOME_Q, 0])
    assert not i["success"]


def test_reset_is_deterministic_and_in_region(env):
    for s in range(200):
        env.reset(s)
        p, h = env.peg_pos, env.hole_pos
        assert np.abs(p[:2] - C.PEG_CENTER).max() <= C.REGION_SIZE / 2 + 1e-3
        assert np.abs(h[:2] - C.HOLE_CENTER).max() <= C.REGION_SIZE / 2 + 1e-9
    a = env.reset(7)["observation.state"]; p = env.peg_pos
    b = env.reset(7)["observation.state"]
    assert np.array_equal(a, b) and np.array_equal(p, env.peg_pos)
