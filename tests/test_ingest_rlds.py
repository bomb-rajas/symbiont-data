import numpy as np
import pytest

from symbiont_data.ingest.lerobot_v3 import read_v3
from symbiont_data.ingest.rlds import read_rlds_dir, rlds_to_lerobot_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get

EMB = get("so101_6dof")


def _steps(T, dof=EMB.dof, task="pick the cube", targets=None, ee=True):
    """One RLDS episode as arrays. action defaults to next-step joint target (write_v3 convention)."""
    state = np.linspace(0.0, 0.5, T * dof).reshape(T, dof)
    action = targets if targets is not None else np.concatenate([state[1:], state[-1:]])
    is_first = np.zeros(T, bool); is_first[0] = True
    is_last = np.zeros(T, bool); is_last[-1] = True
    out = {
        "observation/state": state,
        "action": action,
        "is_first": is_first,
        "is_last": is_last,
        "is_terminal": is_last.copy(),
        "language_instruction": np.array([task] * T),
    }
    if ee:
        out["observation/ee_quat"] = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
    return out


def _write(root, episodes):
    root.mkdir(parents=True, exist_ok=True)
    for i, steps in enumerate(episodes):
        np.savez(root / f"episode_{i:06d}.npz", **steps)
    return root


def test_reads_episodes_in_order_with_language(tmp_path):
    root = _write(tmp_path / "rlds", [_steps(4, task="a"), _steps(3, task="b")])
    eps = read_rlds_dir(root)
    assert [e["language_instruction"] for e in eps] == ["a", "b"]
    assert eps[0]["observation/state"].shape == (4, EMB.dof)
    assert bool(eps[1]["is_last"][-1]) is True


def test_empty_dir_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="episode_"):
        read_rlds_dir(tmp_path / "empty")


def test_tfrecord_files_refused_with_clear_message(tmp_path):
    root = _write(tmp_path / "rlds", [_steps(3)])
    (root / "train.tfrecord").write_bytes(b"\x00")
    with pytest.raises(ValueError, match="TFRecord.*not supported"):
        read_rlds_dir(root)


@pytest.mark.parametrize("mutate, msg", [
    (lambda s: s.update(is_first=np.r_[False, s["is_first"][1:]]), "exactly one is_first"),
    (lambda s: s.update(is_last=np.zeros_like(s["is_last"])), "exactly one is_last"),
    (lambda s: s.update(is_terminal=np.ones_like(s["is_terminal"])), "is_terminal"),
    (lambda s: s.update(language_instruction=np.array(["a"] + ["b"] * (len(s["is_first"]) - 1))), "language_instruction"),
    (lambda s: s.update(action=s["action"][:-1]), "action has"),
    (lambda s: s.pop("observation/state"), "observation/state"),
])
def test_step_schema_violations_are_named(tmp_path, mutate, msg):
    steps = _steps(5)
    mutate(steps)
    root = _write(tmp_path / "bad", [steps])
    with pytest.raises(ValueError, match=msg):
        read_rlds_dir(root)


def test_converts_to_lerobot_v3_roundtrip(tmp_path):
    src = [make_episode(EMB, 30, seed=s) for s in range(2)]
    eps = []
    for ep in src:  # store as RLDS steps; action is the next joint target, as write_v3 derives it
        T = len(ep["t"])
        steps = _steps(T, task=ep["task"], targets=np.concatenate([ep["q"][1:], ep["q"][-1:]]), ee=False)
        steps["observation/state"] = ep["q"]
        steps["observation/ee_quat"] = ep["ee_quat"]
        eps.append(steps)
    root = _write(tmp_path / "rlds", eps)

    out = tmp_path / "v3"
    rlds_to_lerobot_v3(root, out, EMB)
    info, back = read_v3(out)
    assert info["robot_type"] == "so101_6dof"
    assert len(back) == 2
    for a, b in zip(src, back):
        np.testing.assert_array_equal(a["q"].astype(np.float32), b["q"])
        np.testing.assert_array_equal(a["ee_quat"], b["ee_quat"])
        assert b["task"] == "synthetic_so101_6dof"


def test_non_joint_target_action_refused_not_lost(tmp_path):
    steps = _steps(6)
    steps["action"] = steps["action"] + 0.01  # e.g. a delta or EE command: write_v3 would replace it
    root = _write(tmp_path / "delta", [steps])
    with pytest.raises(ValueError, match="not the next observation/state"):
        rlds_to_lerobot_v3(root, tmp_path / "out", EMB)


def test_non_finite_state_refused_before_writing(tmp_path):
    steps = _steps(4)
    steps["observation/state"][1, 0] = np.nan
    root = _write(tmp_path / "nan", [steps])
    with pytest.raises(ValueError, match="non-finite"):
        rlds_to_lerobot_v3(root, tmp_path / "out", EMB)
    assert not (tmp_path / "out").exists()


def test_missing_ee_quat_is_refused(tmp_path):
    root = _write(tmp_path / "noee", [_steps(4, ee=False)])
    with pytest.raises(ValueError, match="observation/ee_quat"):
        rlds_to_lerobot_v3(root, tmp_path / "out", EMB)


def test_dof_mismatch_is_refused(tmp_path):
    root = _write(tmp_path / "dof", [_steps(4, dof=EMB.dof + 1, ee=True)])
    with pytest.raises(ValueError, match="dof"):
        rlds_to_lerobot_v3(root, tmp_path / "out", EMB)
