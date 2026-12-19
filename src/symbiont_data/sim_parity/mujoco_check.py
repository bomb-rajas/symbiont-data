"""Live MuJoCo cross-check: compile the IR as MJCF, compare MuJoCo's kinematics and inertia with our own.
Requires the `mujoco` package (optional extra). Joints are mapped by name through mj_name2id."""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.fk import link_poses, sample_q
from symbiont_data.sim_parity.ir import RobotModelIR
from symbiont_data.sim_parity.mjcf import write_mjcf

TOL_POS_M = 1e-6
TOL_ROT_DEG = 1e-4


def mujoco_check(ir: RobotModelIR, n_samples: int = 50, seed: int = 0) -> dict:
    m = mujoco.MjModel.from_xml_string(write_mjcf(ir))
    d = mujoco.MjData(m)
    max_mass = max_com = max_inertia = 0.0
    for l in ir.links:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l.name)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[bid])
        R = R.reshape(3, 3)
        max_mass = max(max_mass, abs(m.body_mass[bid] - l.mass))
        max_com = max(max_com, float(np.linalg.norm(m.body_ipos[bid] - l.com)))
        max_inertia = max(max_inertia, float(np.abs(R @ np.diag(m.body_inertia[bid]) @ R.T - l.inertia).max()))
    rng = np.random.default_rng(seed)
    max_pos = max_rot = 0.0
    for _ in range(n_samples):
        q = sample_q(ir, rng)
        for j in ir.joints:
            if j.type == "fixed":
                continue
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            d.qpos[m.jnt_qposadr[jid]] = q[j.child]
        mujoco.mj_kinematics(m, d)
        poses = link_poses(ir, q)
        for l in ir.links:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l.name)
            max_pos = max(max_pos, float(np.linalg.norm(d.xpos[bid] - poses[l.name][:3, 3])))
            R_mj = Rotation.from_quat(d.xquat[bid], scalar_first=True).as_matrix()
            max_rot = max(max_rot, float(np.degrees(Rotation.from_matrix(R_mj.T @ poses[l.name][:3, :3]).magnitude())))
    ok = (max_pos < TOL_POS_M and max_rot < TOL_ROT_DEG and max_mass < 1e-9 and max_com < 1e-9 and max_inertia < 1e-9)
    return {"ok": bool(ok), "mujoco_version": mujoco.__version__, "n_samples": n_samples, "max_pos_m": max_pos,
            "max_rot_deg": max_rot, "max_mass_err": max_mass, "max_com_err": max_com, "max_inertia_err": max_inertia}
