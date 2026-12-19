"""Own forward kinematics over the joint tree, 4x4 homogeneous, numpy and scipy only.
Coordinates are keyed by the child link name, so joints are matched across formats by child (joint names may differ)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.ir import Joint, RobotModelIR


def joint_transform(j: Joint, q: float) -> np.ndarray:
    """Parent-link -> child-link transform for joint j at coordinate q (rad or m)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", j.origin_rpy).as_matrix()  # URDF rpy: extrinsic x-y-z
    T[:3, 3] = j.origin_xyz
    if j.type == "fixed":
        return T
    ax = np.asarray(j.axis, float)
    ax = ax / np.linalg.norm(ax)
    M = np.eye(4)
    if j.type == "revolute":
        M[:3, :3] = Rotation.from_rotvec(ax * q).as_matrix()
    else:
        M[:3, 3] = ax * q
    return T @ M


def link_poses(ir: RobotModelIR, q_by_child: dict[str, float]) -> dict[str, np.ndarray]:
    """Link name -> 4x4 pose in the root frame. Missing coordinates are 0."""
    poses = {ir.root(): np.eye(4)}
    pending = list(ir.joints)
    while pending:
        ready = [j for j in pending if j.parent in poses]
        if not ready:
            raise ValueError("joint tree is disconnected or cyclic")
        for j in ready:
            poses[j.child] = poses[j.parent] @ joint_transform(j, q_by_child.get(j.child, 0.0))
        pending = [j for j in pending if j.child not in poses]
    return poses


def path_links(ir: RobotModelIR, link: str) -> list[str]:
    """Link names from the root down to `link`, inclusive."""
    parent = {j.child: j.parent for j in ir.joints}
    out = [link]
    while out[-1] in parent:
        out.append(parent[out[-1]])
    return out[::-1]


def sample_q(ir: RobotModelIR, rng: np.random.Generator) -> dict[str, float]:
    """One random configuration, keyed by child link. Uses the model's own limits, else +-pi (rev) or +-0.1 m (prism)."""
    q = {}
    for j in ir.joints:
        if j.type == "fixed":
            continue
        if j.lower is not None and j.upper is not None:
            lo, hi = j.lower, j.upper
        elif j.type == "revolute":
            lo, hi = -np.pi, np.pi
        else:
            lo, hi = -0.1, 0.1
        q[j.child] = float(rng.uniform(lo, hi))
    return q
