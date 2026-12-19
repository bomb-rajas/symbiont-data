import pytest
from pydantic import ValidationError

from symbiont_data.registry import REGISTRY, Embodiment, get


def _base_kwargs():
    return dict(
        id="toy_2dof", version="1.0.0", dof=2, joint_names=("a", "b"),
        joint_limits=((-1.0, 1.0), (0.0, 2.0)), quat_convention="wxyz",
        control_hz=30.0, action_space="joint_position", provenance="test",
    )


def test_builtins_consistent():
    # aloha_bimanual_14dof is a STUB (placeholder names/limits), so it is excluded from the consistency count
    for eid in ("so101_6dof", "franka_panda_7dof"):
        e = get(eid)
        assert e.dof == len(e.joint_names) == len(e.joint_limits)
    assert get("so101_6dof").dof == 6
    assert get("franka_panda_7dof").dof == 7
    assert get("franka_panda_7dof").quat_convention == "xyzw"
    assert set(REGISTRY) >= {"so101_6dof", "franka_panda_7dof", "aloha_bimanual_14dof"}


def test_aloha_is_marked_stub():
    assert "STUB" in get("aloha_bimanual_14dof").provenance


def test_fingerprint_stable_and_sensitive():
    e = get("so101_6dof")
    assert e.fingerprint() == get("so101_6dof").fingerprint()
    assert len(e.fingerprint()) == 64
    assert e.model_copy(update={"control_hz": 60.0}).fingerprint() != e.fingerprint()


def test_frozen():
    e = Embodiment(**_base_kwargs())
    with pytest.raises(ValidationError):
        e.dof = 3


def test_rejects_bad_convention_and_shapes():
    kw = _base_kwargs()
    with pytest.raises(ValidationError):
        Embodiment(**{**kw, "quat_convention": "xyz"})
    with pytest.raises(ValidationError):
        Embodiment(**{**kw, "dof": 3})
    with pytest.raises(ValidationError):
        Embodiment(**{**kw, "joint_limits": ((1.0, -1.0), (0.0, 2.0))})
    with pytest.raises(ValidationError):
        Embodiment(**{**kw, "version": "1.0"})


def test_get_unknown_raises():
    with pytest.raises(KeyError):
        get("no_such_robot")
