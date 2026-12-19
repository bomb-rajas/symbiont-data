import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.forensics.quaternion import detect_quat_swap, fix_quat_swap, slerp_resample
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get


def _angle_between(a_xyzw, b_xyzw):
    return float((Rotation.from_quat(a_xyzw).inv() * Rotation.from_quat(b_xyzw)).magnitude())


def test_slerp_endpoints_and_midpoint_xyzw():
    alpha = 1.2
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = Rotation.from_rotvec([0.0, 0.0, alpha]).as_quat()
    out = slerp_resample([0.0, 1.0], np.stack([q0, q1]), [0.0, 0.5, 1.0], convention="xyzw")
    assert _angle_between(q0, out[0]) < 1e-9
    assert _angle_between(q1, out[2]) < 1e-9
    # midpoint is half the geodesic angle from the start
    assert abs(_angle_between(q0, out[1]) - alpha / 2) < 1e-9


def test_slerp_midpoint_wxyz_matches_xyzw():
    alpha = 0.7
    q1 = Rotation.from_rotvec([alpha, 0.0, 0.0]).as_quat()
    xyzw = np.stack([[0.0, 0.0, 0.0, 1.0], q1])
    wxyz = xyzw[:, [3, 0, 1, 2]]
    a = slerp_resample([0.0, 2.0], xyzw, [1.0], convention="xyzw")
    b = slerp_resample([0.0, 2.0], wxyz, [1.0], convention="wxyz")
    np.testing.assert_allclose(a[0], b[0][[1, 2, 3, 0]], atol=1e-12)
    assert abs(_angle_between(xyzw[0], a[0]) - alpha / 2) < 1e-9


def test_slerp_antipodal_identical():
    ep = make_episode(get("so101_6dof"), 120, seed=3)
    t_new = np.linspace(0.0, ep["t"][-1], 500)
    a = slerp_resample(ep["t"], ep["ee_quat"], t_new, convention="wxyz")
    flipped = ep["ee_quat"].copy()
    flipped[::2] *= -1  # alternate signs: same rotations, different hemisphere
    b = slerp_resample(ep["t"], flipped, t_new, convention="wxyz")
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_swap_detected_and_fixed_both_conventions():
    for emb_id in ("so101_6dof", "franka_panda_7dof"):
        emb = get(emb_id)
        for seed in range(8):
            clean = make_episode(emb, 200, seed=seed)["ee_quat"]
            v = detect_quat_swap(clean, declared=emb.quat_convention)
            assert not v.swapped, (emb_id, seed, v)
            other = "xyzw" if emb.quat_convention == "wxyz" else "wxyz"
            # stored as the other convention: same rotation, components permuted
            corrupt = clean[:, [1, 2, 3, 0]] if emb.quat_convention == "wxyz" else clean[:, [3, 0, 1, 2]]
            v2 = detect_quat_swap(corrupt, declared=emb.quat_convention)
            assert v2.swapped and v2.guess == other, (emb_id, seed, v2)
            np.testing.assert_allclose(
                fix_quat_swap(corrupt, declared=emb.quat_convention, guess=other), clean, atol=1e-12
            )


def _const_stream_wxyz(axis, deg, T=200):
    axis = np.asarray(axis, dtype=float)
    xyzw = Rotation.from_rotvec(np.deg2rad(deg) * axis / np.linalg.norm(axis)).as_quat(canonical=True)
    return np.tile(xyzw[[3, 0, 1, 2]], (T, 1))


def test_known_failure_clean_150deg_stream_flagged():
    # Pinned failure (README, Quaternion detection): a clean wxyz stream at 150 deg about a z-dominant
    # axis is reported as swapped. Fixing this needs an FK or range prior, not a threshold tweak.
    v = detect_quat_swap(_const_stream_wxyz([0.2, 0.3, 0.93], 150.0), declared="wxyz")
    assert v.verdict == "swapped" and v.guess == "xyzw" and v.swapped


def test_180deg_about_x_is_undecidable():
    # wxyz = (0, 1, 0, 0): neither hypothesis has a dominant scalar, so the verdict abstains
    v = detect_quat_swap(_const_stream_wxyz([1.0, 0.0, 0.0], 180.0), declared="wxyz")
    assert v.verdict == "undecidable" and v.guess is None and not v.swapped
