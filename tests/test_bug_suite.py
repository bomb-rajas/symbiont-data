from pathlib import Path

import numpy as np
import pytest

from symbiont_data.forensics import bug_suite as bs
from symbiont_data.ingest.lerobot_reader import read_lerobot_v3
from symbiont_data.registry import get

REAL_ROOT = Path(__file__).resolve().parents[1] / "data/svla_so101_pickplace"
IDS = ("so101_6dof", "franka_panda_7dof", "ur5e_6dof")


def _ep(emb_id, seed=0, n=300):
    return bs.synthetic_episode(emb_id, n, seed=seed)


def _copy(ep):
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in ep.items()}


@pytest.mark.parametrize("emb_id", IDS)
def test_clean_episodes_flag_nothing(emb_id):
    emb = get(emb_id)
    for seed in range(3):
        ep = _ep(emb_id, seed)
        flags = {b: bs.detect(b, ep, emb, lag_ref=1) for b in bs.BUG_TYPES if bs.applicable(b, emb, ep)}
        assert not any(flags.values()), flags


@pytest.mark.parametrize("emb_id", IDS)
def test_each_injected_bug_is_flagged_by_its_detector(emb_id):
    emb = get(emb_id)
    ep = _ep(emb_id)
    for b in bs.BUG_TYPES:
        if b == "quat_swap" or not bs.applicable(b, emb, ep):
            continue  # random reorders can be undecidable; see test_classic_quat_swap_is_flagged
        out = bs.inject(ep, b, emb, np.random.default_rng(7))
        assert bs.detect(b, out, emb, lag_ref=1), f"{emb_id}: detector missed {b}"


@pytest.mark.parametrize("emb_id", IDS)
def test_classic_quat_swap_is_flagged(emb_id):
    # the single wxyz<->xyzw reorder the easy arm uses; a random reorder may be undecidable (hard arm recall 0.3)
    emb = get(emb_id)
    ep = _ep(emb_id)
    out = _copy(ep)
    out["ee_quat"] = ep["ee_quat"][:, [1, 2, 3, 0] if emb.quat_convention == "wxyz" else [3, 0, 1, 2]]
    assert bs.detect("quat_swap", out, emb, lag_ref=1) and not bs.detect("quat_swap", ep, emb, lag_ref=1)


@pytest.mark.parametrize("bug", bs.BUG_TYPES)
def test_inject_copies_and_keeps_rows_aligned(bug):
    emb = get("so101_6dof")
    ep = _ep("so101_6dof")
    before = _copy(ep)
    out = bs.inject(ep, bug, emb, np.random.default_rng(3))
    for k, v in before.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, ep[k]), f"{bug} mutated input {k}"
    rows = {len(out[k]) for k in ("t", "q", "action", "ee_quat") if k in out}
    assert len(rows) == 1, f"{bug}: row counts disagree {rows}"


def test_duplicate_and_dropout_counters_are_separate():
    emb = get("so101_6dof")
    ep = _ep("so101_6dof")
    dup = bs.inject(ep, "duplicate_timestamp", emb, np.random.default_rng(1))
    drop = bs.inject(ep, "timestamp_dropout", emb, np.random.default_rng(1))
    assert len(dup["t"]) == len(ep["t"]) + 1 and len(drop["t"]) == len(ep["t"]) - 1
    assert bs.detect("duplicate_timestamp", dup, emb, 1) and not bs.detect("timestamp_dropout", dup, emb, 1)
    assert bs.detect("timestamp_dropout", drop, emb, 1) and not bs.detect("duplicate_timestamp", drop, emb, 1)


def test_longest_frozen_run_needs_moving_command():
    q = np.array([[1, 2], [1, 2], [1, 2], [3, 4], [3, 4]], dtype=float)
    moving = np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], dtype=float)
    still = np.zeros((5, 2))
    assert bs.longest_frozen_run(q, moving) == 3  # rows 0-2 held while command moved on rows 1-2
    assert bs.longest_frozen_run(q, still) == 1  # command still too: not frozen
    assert bs.longest_frozen_run(np.array([[np.nan], [np.nan]]), np.array([[0.0], [1.0]])) == 1


def test_best_lag_recovers_state_delay():
    ep = _ep("so101_6dof")
    assert bs.best_lag(ep) == 1  # synthetic action is q[t+1] exactly
    shifted = bs.inject(ep, "lag_shift", get("so101_6dof"), np.random.default_rng(0))
    assert bs.best_lag(shifted) == 1 + bs.LAG_SHIFT
    assert bs.longest_frozen_run(shifted["q"], shifted["action"]) == 1  # no edge-padded repeats
    assert len(shifted["q"]) == len(shifted["action"]) == len(shifted["t"]) == len(ep["t"]) - bs.LAG_SHIFT


def test_gripper_flip_changes_state_only_and_is_flagged():
    emb = get("so101_6dof")
    ep = _ep("so101_6dof")
    out = bs.inject(ep, "gripper_flip", emb, np.random.default_rng(0))
    assert np.array_equal(out["action"], ep["action"])
    g = emb.joint_names.index("gripper")
    assert np.allclose(out["q"][:, g] + ep["q"][:, g], ep["q"][:, g].max() + ep["q"][:, g].min())
    assert bs.detect("gripper_flip", out, emb, 1) and not bs.detect("gripper_flip", ep, emb, 1)
    assert not bs.applicable("gripper_flip", get("franka_panda_7dof"), _ep("franka_panda_7dof"))


def test_offset_bias_is_flagged_and_clean_is_not():
    emb = get("franka_panda_7dof")
    ep = _ep("franka_panda_7dof")
    assert not bs.detect("offset_drift", ep, emb, 1)
    assert bs.detect("offset_drift", bs.inject(ep, "offset_drift", emb, np.random.default_rng(2)), emb, 1)


def test_frozen_injection_is_flagged():
    emb = get("so101_6dof")
    ep = _ep("so101_6dof")
    out = bs.inject(ep, "frozen_frames", emb, np.random.default_rng(4))
    assert bs.longest_frozen_run(out["q"], out["action"]) == bs.FROZEN_LEN + 1
    assert bs.detect("frozen_frames", out, emb, 1) and not bs.detect("frozen_frames", ep, emb, 1)


def test_inapplicable_inject_raises():
    with pytest.raises(ValueError):
        bs.inject(_ep("franka_panda_7dof"), "gripper_flip", get("franka_panda_7dof"), np.random.default_rng(0))


def test_evaluate_is_deterministic_on_small_synthetic_corpus():
    eps = [(_ep(IDS[i % 3], seed=i, n=200), get(IDS[i % 3])) for i in range(6)]
    a, b = bs.evaluate(eps), bs.evaluate(eps)
    assert a == b
    assert set(a["per_bug"]) == set(bs.BUG_TYPES)
    assert a["overall"]["tp"] + a["overall"]["fn"] == sum(
        1 for ep, emb in eps for x in bs.BUG_TYPES if bs.applicable(x, emb, ep)
    )


@pytest.mark.skipif(not (REAL_ROOT / "meta/info.json").is_file(), reason="real svla dataset not present under data/")
def test_real_slice_is_deterministic():
    eps = [(ep, get("so101_6dof")) for ep in read_lerobot_v3(REAL_ROOT)[:5]]
    bugs = tuple(b for b in bs.BUG_TYPES if b != "quat_swap")  # svla has no ee_quat
    assert bs.evaluate(eps, bugs=bugs) == bs.evaluate(eps, bugs=bugs)


def test_offset_detector_ignores_gripper_flip():
    emb = get("so101_6dof")
    ep = _ep("so101_6dof")
    flipped = bs.inject(ep, "gripper_flip", emb, np.random.default_rng(3))
    assert not bs.detect("offset_drift", flipped, emb, lag_ref=1)
