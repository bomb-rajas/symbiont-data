import numpy as np
import pytest

from symbiont_data.forensics.checks import count_nonfinite, detect_timestamp_issues, detect_unit_drift
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get


def test_unit_drift_flags_degrees_not_clean():
    for emb_id in ("so101_6dof", "franka_panda_7dof"):
        emb = get(emb_id)
        for seed in range(8):
            q = make_episode(emb, 200, seed=seed)["q"]
            assert not detect_unit_drift(q, emb.joint_limits).flagged
            v = detect_unit_drift(np.rad2deg(q), emb.joint_limits)
            assert v.flagged and v.suspected_unit == "deg" and v.ratio > 10


def test_unit_drift_ignores_single_glitch_row():
    emb = get("so101_6dof")
    q = make_episode(emb, 200, seed=1)["q"].copy()
    q[100, :] = 50.0  # one spike row across all joints, radians stream otherwise clean
    v = detect_unit_drift(q, emb.joint_limits)
    assert not v.flagged and v.suspected_unit == "rad"


def test_timestamp_clean_uniform_not_flagged():
    t = np.arange(300) / 30.0
    r = detect_timestamp_issues(t)
    assert not r.flagged and r.dropped_frames == 0


def test_timestamp_dropout_counted():
    t = np.arange(300) / 30.0
    keep = np.ones(300, bool)
    keep[100:103] = False  # 3 consecutive frames dropped
    r = detect_timestamp_issues(t[keep])
    assert r.flagged and r.dropped_frames == 3


def test_timestamp_duplicates_and_nonmonotonic():
    t = np.arange(50) / 10.0
    t_dup = np.insert(t, 10, t[10])
    assert detect_timestamp_issues(t_dup).duplicates == 1
    t_bad = t.copy()
    t_bad[20] = t_bad[19] - 0.01
    assert detect_timestamp_issues(t_bad).non_monotonic >= 1


def test_count_nonfinite():
    q = np.zeros((10, 2))
    q[3:5, 0] = np.nan
    assert count_nonfinite(q) == 2
    assert count_nonfinite(np.zeros((4, 4))) == 0


def _from_steps(steps):
    return np.concatenate([[0.0], np.cumsum(steps)])


def test_timestamp_nonmonotonic_flagged_and_leaves_apparent_gap():
    t = np.arange(50) / 10.0
    t[20] = t[19] - 0.01  # backward step: 1.9 -> 1.89, then 1.89 -> 2.1 looks like a 0.21 s gap
    r = detect_timestamp_issues(t)
    assert r.non_monotonic == 1 and r.flagged
    assert r.dropped_frames == 1  # known artifact: the reversal is also counted as one missing frame


def test_gap_near_factor_below_is_not_flagged():
    steps = np.full(100, 0.1)
    steps[50] = 0.14  # 1.4x median, under gap_factor 1.5
    r = detect_timestamp_issues(_from_steps(steps))
    assert r.dropped_frames == 0 and not r.flagged


def test_gap_near_factor_above_counts_one_dropped_frame():
    steps = np.full(100, 0.1)
    steps[50] = 0.16  # 1.6x median: over gap_factor 1.5, rounds to one missing frame
    r = detect_timestamp_issues(_from_steps(steps))
    assert r.dropped_frames == 1 and r.flagged


def test_gap_factor_below_rounding_still_counts():
    steps = np.full(100, 0.1)
    steps[50] = 0.13  # 1.3x median, over gap_factor 1.2: counted as one missing frame, not silently 0
    r = detect_timestamp_issues(_from_steps(steps), gap_factor=1.2)
    assert r.dropped_frames == 1 and r.flagged


def test_limits_in_unit_converts_registry_rad_to_deg():
    from symbiont_data.forensics.checks import limits_in_unit

    emb = get("so101_6dof")
    np.testing.assert_allclose(limits_in_unit(emb, "rad"), emb.joint_limits)
    np.testing.assert_allclose(limits_in_unit(emb, "deg")[5], (0.0, np.rad2deg(1.75)))
    with pytest.raises(ValueError):
        limits_in_unit(emb, "m")


def test_state_action_lag_finds_known_shift():
    from symbiont_data.forensics.checks import state_action_lag

    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(3):
        s = np.cumsum(rng.normal(size=(200, 2)), axis=0)
        a = np.concatenate([s[3:], np.repeat(s[-1:], 3, axis=0)])  # action leads state by 3 frames
        pairs.append((s, a))
    mae = state_action_lag(pairs, max_lag=6)
    assert mae.shape == (7, 2)
    assert np.all(mae.argmin(axis=0) == 3)
    assert np.all(mae[3] < 1e-12)
