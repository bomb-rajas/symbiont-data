import copy
import math

import numpy as np
import pytest

from sim_parity_fixture import arm6
from symbiont_data.sim_parity.audit import audit_parity
from symbiont_data.sim_parity.usda import read_usda, write_usda


def test_usda_roundtrip_matches_within_float_noise():
    a = arm6()
    back = read_usda(write_usda(a))
    expected = copy.deepcopy(a)
    for j in expected.joints:  # USD cannot carry effort or velocity limits
        j.effort = j.velocity = None
    assert audit_parity(expected, back, n_samples=50)["pass"]
    for ja, jb in zip(expected.joints, back.joints):
        assert (ja.name, ja.type, ja.parent, ja.child) == (jb.name, jb.type, jb.parent, jb.child)
        if ja.lower is not None:
            assert (jb.lower, jb.upper) == pytest.approx((ja.lower, ja.upper), abs=1e-12)


def test_revolute_limits_are_written_in_degrees():
    text = write_usda(arm6())
    assert f"float physics:lowerLimit = {math.degrees(-2.9):.17g}" in text
    assert 'token physics:axis = "Y"' in text and "PhysicsFixedJoint" in text


def test_rotated_principal_frame_roundtrips_inertia():
    a = arm6()
    back = read_usda(write_usda(a))
    for la, lb in zip(a.links, back.links):
        assert np.allclose(la.inertia, lb.inertia, atol=1e-12)


def test_non_principal_axis_is_refused():
    ir = arm6()
    ir.joints[0].axis = np.array([0.0, 0.0, -1.0])  # negative sign cannot be a USD axis token
    with pytest.raises(ValueError, match="positive principal axis"):
        write_usda(ir)


def test_nonidentity_joint_local_rot1_is_refused():
    text = write_usda(arm6()).replace("quatf physics:localRot1 = (1, 0, 0, 0)", "quatf physics:localRot1 = (0, 1, 0, 0)", 1)
    with pytest.raises(ValueError, match="must be identity"):
        read_usda(text)


def test_output_is_deterministic():
    assert write_usda(arm6()) == write_usda(arm6())
