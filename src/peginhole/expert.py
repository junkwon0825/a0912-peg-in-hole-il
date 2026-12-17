"""Scripted expert: TCP waypoints -> min-jerk interpolation -> DLS IK -> absolute joint targets at 20 Hz.

Uses privileged simulator state (peg/hole pose); the learned policy only sees images and joint state.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import config as C
from .ik import DLSIK, down_rotation

GRASP_H = 0.050       # TCP height above the peg bottom (pads cover the upper half, clear of the fixture)
CLEARANCE = 0.10      # approach / lift / transfer height
PRE_INSERT = 0.005    # peg bottom above the hole top
INSERT_DEPTH = 0.025  # peg bottom below the hole top when released
DT = 1.0 / C.CONTROL_HZ


class Expert:
    def __init__(self, env):
        self.env = env
        self.ik = DLSIK(env.m)
        self.phase = "init"

    def _move(self, target, v_peak, grip, t_min=0.4):
        """Min-jerk TCP move; peak speed of a min-jerk profile is 1.875 * distance / T."""
        p0, R0 = self.ik.fk(self.q)
        T = max(t_min, 1.875 * np.linalg.norm(target - p0) / v_peak)
        n = int(np.ceil(T / DT))
        rot = Slerp([0, 1], Rotation.from_matrix([R0, self.R]))
        for k in range(1, n + 1):
            s = k / n
            a = s**3 * (10 - 15 * s + 6 * s * s)
            yield self._cmd(p0 + a * (target - p0), rot(a).as_matrix(), grip)

    def _cmd(self, pos, R, grip):
        self.q, ep, er = self.ik.solve(pos, R, self.q)
        if ep > 1e-3 or er > 1e-2:
            raise RuntimeError(f"IK failed at {pos}: {ep:.4f} m, {er:.4f} rad")
        return np.r_[self.q, grip].astype(np.float32)

    def _hold(self, seconds, grip):
        for _ in range(int(round(seconds / DT))):
            yield np.r_[self.q, grip].astype(np.float32)

    def actions(self):
        """Generator of actions; call env.step(action) between next() calls (feedback is read lazily)."""
        env = self.env
        self.q = env.d.qpos[env.qadr].copy()
        self.R = down_rotation(C.TCP_YAW)
        up = np.array([0, 0, CLEARANCE])
        peg = env.peg_pos
        grasp = np.array([peg[0], peg[1], peg[2] - C.PEG_HEIGHT / 2 + GRASP_H])

        self.phase = "approach"
        yield from self._move(grasp + up, 0.45, 0.0)
        self.phase = "descend"
        yield from self._move(grasp, 0.25, 0.0)
        self.phase = "grasp"
        yield from self._hold(0.15, 0.0)
        yield from self._hold(0.5, 1.0)
        self.phase = "lift"
        yield from self._move(grasp + up, 0.30, 1.0)

        def tcp_for(bottom_z):
            """TCP target that puts the held peg's bottom centre on the hole axis at height bottom_z."""
            bottom = env.peg_pos - env.peg_axis * np.sign(env.peg_axis[2]) * C.PEG_HEIGHT / 2
            return np.array([*env.hole_pos[:2], bottom_z]) + (env.tcp - bottom)

        top = env.hole_pos[2]
        self.phase = "transfer"
        yield from self._move(tcp_for(top + CLEARANCE), 0.45, 1.0)
        self.phase = "align"
        yield from self._move(tcp_for(top + PRE_INSERT), 0.25, 1.0)
        yield from self._hold(0.15, 1.0)
        yield from self._move(tcp_for(top + PRE_INSERT), 0.05, 1.0, t_min=0.2)  # fine correction
        self.phase = "insert"
        yield from self._move(tcp_for(top - INSERT_DEPTH), 0.08, 1.0)
        yield from self._hold(0.1, 1.0)
        self.phase = "release"
        yield from self._hold(0.4, 0.0)
        self.phase = "retreat"
        p, _ = self.ik.fk(self.q)
        yield from self._move(p + up, 0.30, 0.0)
        self.phase = "done"
        yield from self._hold(0.5, 0.0)


def rollout(env, seed, on_step=None):
    """Run the expert once. on_step(obs, action, info_after, phase) with obs taken BEFORE the action."""
    obs = env.reset(seed)
    ex = Expert(env)
    trace, info = [], env.info()
    for a in ex.actions():
        phase = ex.phase
        nxt, info = env.step(a)
        if on_step:
            on_step(obs, a, info, phase)
        trace.append((phase, info))
        obs = nxt
        if env.t >= C.MAX_STEPS:
            break
    return info, trace
