import math

import numpy as np

from symbiont_data.ingest.lerobot_v3 import read_v3, write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import REGISTRY, get


def test_ur5e_registered_and_consistent():
    e = get("ur5e_6dof")
    assert "ur5e_6dof" in REGISTRY
    assert e.dof == len(e.joint_names) == len(e.joint_limits) == 6
    assert e.joint_names[0] == "shoulder_pan_joint" and e.joint_names[-1] == "wrist_3_joint"
    assert e.quat_convention == "xyzw"
    assert e.provenance and "nominal" in e.provenance.lower()
    assert "STUB" not in e.provenance
    assert all(lo == -hi and math.isclose(hi, 2 * math.pi) for lo, hi in e.joint_limits)


def test_ur5e_fingerprint_differs_from_others():
    fps = {get(i).fingerprint() for i in ("so101_6dof", "franka_panda_7dof", "ur5e_6dof")}
    assert len(fps) == 3


def test_ur5e_roundtrip_through_v3(tmp_path):
    emb = get("ur5e_6dof")
    eps = [make_episode(emb, 120, seed=s) for s in range(3)]
    write_v3(tmp_path / "ur5e", eps, emb)
    info, back = read_v3(tmp_path / "ur5e")
    assert info["features"]["observation.state"]["shape"] == [6]
    assert len(back) == 3
    for a, b in zip(eps, back):
        assert np.array_equal(a["q"].astype(np.float32), b["q"])
        assert np.array_equal(a["ee_quat"], b["ee_quat"])
