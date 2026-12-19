"""Seeded smooth synthetic episodes. Joint trajectories stay inside nominal limits."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.registry import Embodiment


def _smooth(rng: np.random.Generator, t: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum of two sines per channel, in [-1, 1] with weights 0.6 + 0.4."""
    f = rng.uniform(0.05, 0.4, size=(2,) + shape)
    p = rng.uniform(0.0, 2 * np.pi, size=(2,) + shape)
    tt = t.reshape((-1,) + (1,) * len(shape))
    return 0.6 * np.sin(2 * np.pi * f[0] * tt + p[0]) + 0.4 * np.sin(2 * np.pi * f[1] * tt + p[1])


def make_episode(embodiment: Embodiment, n_steps: int, seed: int, joint_amp: float = 0.8, rot_scale: float = 0.5) -> dict:
    """joint_amp: joint swing as a fraction of half the limit range. rot_scale: per-axis rotvec scale.

    Default rot_scale 0.5 gives |rotvec| <= 0.5*sqrt(3) rad, about 50 deg. rot_scale = pi/sqrt(3) gives <= 180 deg.
    """
    if n_steps < 3:
        raise ValueError("n_steps must be >= 3")
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps) / embodiment.control_hz
    lo = np.array([lo for lo, _ in embodiment.joint_limits])
    hi = np.array([hi for _, hi in embodiment.joint_limits])
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    q = mid + joint_amp * half * _smooth(rng, t, (embodiment.dof,))  # stays within [lo, hi] for amp <= 1
    rotvec = rot_scale * _smooth(rng, t, (3,))  # |rotvec| <= rot_scale*sqrt(3)
    xyzw = Rotation.from_rotvec(rotvec).as_quat(canonical=True)
    ee_quat = xyzw if embodiment.quat_convention == "xyzw" else xyzw[:, [3, 0, 1, 2]]
    return {"t": t, "q": q, "ee_quat": ee_quat, "task": f"synthetic_{embodiment.id}"}
