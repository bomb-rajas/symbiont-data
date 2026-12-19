"""Test fixture: a 6-DoF arm plus a fixed flange, as a RobotModelIR.
PLACEHOLDER GEOMETRY: masses, inertias, offsets and limits are invented for testing. This is not any real robot.
Axes are positive principal axes so the USD token encoding can hold them."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.ir import Joint, Link, RobotModelIR


def assert_same_model(a, b):
    """Exact field equality for a round trip through the same format (no tolerance beyond float noise)."""
    for la, lb in zip(a.links, b.links):
        assert la.name == lb.name and np.isclose(la.mass, lb.mass, rtol=0, atol=1e-15)
        assert np.allclose(la.com, lb.com, atol=1e-15) and np.allclose(la.inertia, lb.inertia, atol=1e-15)
    for ja, jb in zip(a.joints, b.joints):
        assert (ja.name, ja.type, ja.parent, ja.child) == (jb.name, jb.type, jb.parent, jb.child)
        assert np.allclose(ja.origin_xyz, jb.origin_xyz, atol=1e-15)
        if ja.type != "fixed":  # a fixed joint has no axis; the reader's default is not meaningful
            assert np.allclose(ja.axis, jb.axis, atol=1e-15)
        assert ja.lower == jb.lower and ja.upper == jb.upper and ja.effort == jb.effort and ja.velocity == jb.velocity


def _inertia(mass: float, principal, rpy) -> np.ndarray:
    R = Rotation.from_euler("xyz", rpy).as_matrix()
    return R @ np.diag(mass * np.asarray(principal, float)) @ R.T


def arm6() -> RobotModelIR:
    specs = [  # name, mass, com, principal (per kg), inertia orientation rpy
        ("base_link", 2.0, (0.0, 0.0, 0.05), (0.012, 0.010, 0.008), (0.05, 0.10, -0.07)),
        ("link_1", 1.5, (0.0, 0.01, 0.10), (0.014, 0.011, 0.009), (0.10, 0.00, 0.30)),
        ("link_2", 1.2, (0.10, 0.00, 0.12), (0.013, 0.012, 0.007), (-0.20, 0.15, 0.10)),
        ("link_3", 1.0, (0.12, 0.00, 0.00), (0.011, 0.010, 0.006), (0.30, -0.10, 0.25)),
        ("link_4", 0.8, (0.00, 0.02, 0.04), (0.009, 0.008, 0.005), (0.00, 0.20, -0.30)),
        ("link_5", 0.5, (0.00, 0.00, 0.03), (0.006, 0.005, 0.004), (0.15, 0.05, 0.40)),
        ("link_6", 0.3, (0.00, 0.00, 0.02), (0.004, 0.003, 0.002), (-0.10, 0.25, 0.00)),
        ("flange", 0.05, (0.00, 0.00, 0.01), (0.0010, 0.0009, 0.0006), (0.00, 0.00, 0.00)),
    ]
    links = [Link(n, m, np.array(c, float), _inertia(m, p, r)) for n, m, c, p, r in specs]
    joints = [
        Joint("joint_1", "revolute", "base_link", "link_1", np.array([0, 0, 0.10]), np.zeros(3), np.array([0, 0, 1.0]), -2.9, 2.9, 30.0, 2.0),
        Joint("joint_2", "revolute", "link_1", "link_2", np.array([0, 0.02, 0.05]), np.array([0.1, 0, 0]), np.array([0, 1.0, 0]), -1.5, 1.5, 25.0, 2.0),
        Joint("joint_3", "revolute", "link_2", "link_3", np.array([0, 0, 0.30]), np.array([0, 0, 0.2]), np.array([0, 1.0, 0]), -2.5, 2.5, 20.0, 2.5),
        Joint("joint_4", "revolute", "link_3", "link_4", np.array([0.25, 0, 0]), np.zeros(3), np.array([1.0, 0, 0]), -3.0, 3.0, 10.0, 3.0),
        Joint("joint_5", "revolute", "link_4", "link_5", np.array([0.05, 0, 0]), np.array([0.3, -0.2, 0.5]), np.array([0, 1.0, 0]), -1.7, 1.7, 8.0, 3.0),
        Joint("joint_6", "revolute", "link_5", "link_6", np.array([0, 0, 0.12]), np.zeros(3), np.array([0, 0, 1.0]), -3.1, 3.1, 5.0, 4.0),
        Joint("flange_joint", "fixed", "link_6", "flange", np.array([0, 0, 0.05]), np.zeros(3)),
    ]
    return RobotModelIR("placeholder_arm6", [links[0], *links[1:]], joints)
