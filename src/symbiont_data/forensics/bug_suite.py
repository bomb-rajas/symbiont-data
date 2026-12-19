"""Nine-bug forensic suite: the four legacy bug types plus duplicate timestamps, frozen state, gripper polarity
flip, action-state lag shift and constant offset. Injection and detection are deterministic.

usage: python -m symbiont_data.forensics.bug_suite   (prints a synthetic table and, if present, the real svla table)

Injections are scale-free: offsets are fractions of each joint's own span, frozen/lag are counted in frames.
Lag and offset detectors take a reference lag from the clean episodes (median best lag), not from labels.
"""

from __future__ import annotations

import itertools
import math
from itertools import groupby
from pathlib import Path

import numpy as np

from symbiont_data.forensics.checks import (
    count_nonfinite, detect_timestamp_issues, detect_unit_drift, state_action_lag,
)
from symbiont_data.forensics.fault_injection import _metrics, format_table
from symbiont_data.forensics.quaternion import detect_quat_swap
from symbiont_data.ingest.lerobot_reader import read_lerobot_v3
from symbiont_data.ingest.lerobot_v3 import _next_targets
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import Embodiment, get

BUG_TYPES = (
    "quat_swap", "deg_rad", "nan_burst", "timestamp_dropout",
    "duplicate_timestamp", "frozen_frames", "gripper_flip", "lag_shift", "offset_drift",
)
LAG_SHIFT = 4  # frames the state trails the action
MAX_LAG = 10
LAG_TOL = 2  # frames of deviation from the reference lag that count as a shift
FROZEN_LEN = 6  # frames the state is held in the injection
FROZEN_RUN = 3  # rows of state held while the command moves (counting the first) that count as frozen
OFFSET_FRAC = 0.15  # injected bias as a fraction of the joint's peak-to-peak
OFFSET_THR = 0.1  # detector: |mean(action - state)| / joint peak-to-peak; set above the clean svla maximum (0.084)
MIN_SPAN_FRAC = 0.1  # a joint or gripper must move this fraction of the largest joint span to be judged
SYNTH_ROT = math.pi / math.sqrt(3)  # rotations up to 180 deg (quat misfire region); see README
_PERMS = [list(p) for p in itertools.permutations(range(4)) if p != (0, 1, 2, 3)]
REAL_ROOT = Path(__file__).resolve().parents[3] / "data/svla_so101_pickplace"


def synthetic_episode(emb_id: str, n_steps: int, seed: int, rot_scale: float = 0.5) -> dict:
    """Synthetic episode with action = next-step target, as write_v3 stores it."""
    emb = get(emb_id)
    ep = make_episode(emb, n_steps, seed=seed, rot_scale=rot_scale)
    ep["action"] = _next_targets(ep["q"])
    return ep


def _gripper(emb: Embodiment) -> int | None:
    return emb.joint_names.index("gripper") if "gripper" in emb.joint_names else None


def applicable(bug: str, emb: Embodiment, ep: dict) -> bool:
    if bug == "quat_swap":
        return "ee_quat" in ep
    if bug == "gripper_flip":
        return _gripper(emb) is not None
    return True


def _drop_or_insert(out: dict, idx: np.ndarray) -> dict:
    """Apply one row-index map to every row-aligned array (t, q, action, ee_quat)."""
    for key in ("t", "q", "action", "ee_quat"):
        if key in out:
            out[key] = out[key][idx]
    return out


def inject(ep: dict, bug: str, emb: Embodiment, rng: np.random.Generator) -> dict:
    """Return a corrupted copy. State-only bugs leave `action` untouched, so the action-vs-state detectors see them."""
    if not applicable(bug, emb, ep):
        raise ValueError(f"{bug} is not applicable to {emb.id}")
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
    T = len(out["t"])
    def interior() -> int:
        return int(rng.integers(T // 4, T - T // 4))
    if bug == "quat_swap":
        out["ee_quat"] = out["ee_quat"][:, _PERMS[int(rng.integers(len(_PERMS)))]]
    elif bug == "deg_rad":  # logging unit bug: command and state both in degrees
        out["q"] = np.rad2deg(out["q"])
        out["action"] = np.rad2deg(out["action"])
    elif bug == "nan_burst":
        length = int(rng.integers(3, 11))
        start = int(rng.integers(0, T - length))
        out["q"][start:start + length] = np.nan
    elif bug == "timestamp_dropout":
        out = _drop_or_insert(out, np.delete(np.arange(T), interior()))
    elif bug == "duplicate_timestamp":  # the row is repeated with the same t
        k = interior()
        out = _drop_or_insert(out, np.insert(np.arange(T), k + 1, k))
    elif bug == "frozen_frames":
        k = interior()
        out["q"][k:k + FROZEN_LEN] = out["q"][k - 1]
    elif bug == "gripper_flip":
        g = _gripper(emb)
        col = out["q"][:, g]
        out["q"][:, g] = col.max() + col.min() - col  # mirror about the episode's own gripper range
    elif bug == "lag_shift":  # state row i carries the reading from frame i, LAG_SHIFT frames late
        q = out["q"][: T - LAG_SHIFT]
        out = _drop_or_insert(out, np.arange(LAG_SHIFT, T))
        out["q"] = q
    elif bug == "offset_drift":
        joints = [j for j in range(emb.dof) if j != _gripper(emb)]  # the detector does not judge the gripper
        j = joints[int(rng.integers(len(joints)))]
        out["q"][:, j] += OFFSET_FRAC * np.ptp(out["q"][:, j])
    else:
        raise ValueError(f"unknown bug type {bug!r}")
    return out


def best_lag(ep: dict, max_lag: int = MAX_LAG) -> int:
    """Frame lag k minimising mean |action[t] - state[t+k]| summed over joints."""
    return int(np.argmin(state_action_lag([(ep["q"], ep["action"])], max_lag).sum(axis=1)))


def longest_frozen_run(q, action) -> int:
    """Most consecutive rows where the state repeats the previous row while the command changed.

    A still arm repeats both, so only a held state against a command that moved on every joint counts.
    Exact equality; NaN never matches. shortcut: all-joint command motion, so one stationary joint hides a freeze.
    """
    q, action = np.asarray(q, dtype=float), np.asarray(action, dtype=float)
    held = np.r_[False, np.all(q[1:] == q[:-1], axis=1)] & np.r_[False, np.all(action[1:] != action[:-1], axis=1)]
    return max((len(list(g)) + 1 for k, g in groupby(held) if k), default=1)


def _finite(ep: dict) -> bool:
    return bool(np.isfinite(ep["q"]).all() and np.isfinite(ep["action"]).all())


def _judged(q: np.ndarray) -> np.ndarray:
    span = np.ptp(q, axis=0)
    return span >= MIN_SPAN_FRAC * span.max()


def _gripper_flipped(ep: dict, emb: Embodiment, lag: int) -> bool:
    g = _gripper(emb)
    if g is None or not _judged(ep["q"])[g]:
        return False  # an idle gripper has no sign to test
    a, s = ep["action"][: len(ep["q"]) - lag, g], ep["q"][lag:, g]
    return bool(np.corrcoef(a, s)[0, 1] < 0)  # a state mirrored against the command anti-correlates


def _offset(ep: dict, emb: Embodiment) -> bool:
    q, lag = ep["q"], best_lag(ep)  # episode's own lag, so a lag shift does not read as an offset
    resid = np.mean(ep["action"][: len(q) - lag] - q[lag:], axis=0)
    judged = _judged(q)
    g = _gripper(emb)  # gripper flips shift its residual; exclude the column so flips do not read as offsets
    if g is not None:
        judged[g] = False
    return bool(np.max(np.abs(resid[judged]) / np.ptp(q, axis=0)[judged]) > OFFSET_THR)


def detect(bug: str, ep: dict, emb: Embodiment, lag_ref: int) -> bool:
    """Per-bug verdict. Lag/gripper/offset detectors abstain on non-finite input (the nan detector owns it).
    shortcut: offset detector ignores the gripper joint entirely, so a gripper offset is a miss, not a flag."""
    if bug == "quat_swap":
        if "ee_quat" not in ep:
            return False
        q = ep["ee_quat"]
        return bool(detect_quat_swap(q[np.all(np.isfinite(q), axis=1)], emb.quat_convention).swapped)
    if bug == "deg_rad":
        return bool(detect_unit_drift(ep["q"], emb.joint_limits).flagged)
    if bug == "nan_burst":
        return count_nonfinite(ep["q"], ep["action"]) > 0
    if bug == "timestamp_dropout":
        return detect_timestamp_issues(ep["t"]).dropped_frames > 0
    if bug == "duplicate_timestamp":
        return detect_timestamp_issues(ep["t"]).duplicates > 0
    if bug == "frozen_frames":
        return longest_frozen_run(ep["q"], ep["action"]) >= FROZEN_RUN
    if not _finite(ep):
        return False
    if bug == "lag_shift":
        return abs(best_lag(ep) - lag_ref) >= LAG_TOL
    if bug == "gripper_flip":
        return _gripper_flipped(ep, emb, lag_ref)
    if bug == "offset_drift":
        return _offset(ep, emb)
    raise ValueError(f"unknown bug type {bug!r}")


def evaluate(episodes, bugs=BUG_TYPES, seed: int = 0) -> dict:
    """episodes: [(clean episode, embodiment)]. Each episode gives one clean case plus one injected case per applicable bug.

    For bug X, positives are cases labelled X; every other case (clean or another bug) is a negative.
    The lag reference is the median best lag over the clean episodes.
    """
    lag_ref = int(np.median([best_lag(ep) for ep, _ in episodes]))
    counts = {b: dict(tp=0, fp=0, fn=0, tn=0) for b in bugs}
    for i, (ep, emb) in enumerate(episodes):
        cases = [(None, ep)]
        for j, b in enumerate(bugs):
            if applicable(b, emb, ep):
                cases.append((b, inject(ep, b, emb, np.random.default_rng([seed, i, j]))))
        for label, case in cases:
            for b in bugs:
                truth, pred = label == b, detect(b, case, emb, lag_ref)
                key = ("tp" if pred else "fn") if truth else ("fp" if pred else "tn")
                counts[b][key] += 1
    overall = {k: sum(counts[b][k] for b in bugs) for k in ("tp", "fp", "fn", "tn")}
    return {"per_bug": {b: _metrics(counts[b]) for b in bugs}, "overall": _metrics(overall), "lag_ref": lag_ref}


SYNTH_IDS = ("so101_6dof", "franka_panda_7dof", "ur5e_6dof")


def main() -> int:
    n = 100
    synth = [(synthetic_episode(SYNTH_IDS[i % 3], 300, seed=i, rot_scale=SYNTH_ROT), get(SYNTH_IDS[i % 3]))
             for i in range(n)]
    m = evaluate(synth)
    print(f"SYNTHETIC ({n} episodes, round-robin {'/'.join(SYNTH_IDS)}, rotations to 180 deg; "
          f"circular for joint-level bugs; lag_ref={m['lag_ref']})")
    print(format_table(m))
    if not (REAL_ROOT / "meta/info.json").is_file():
        print("real data not found: download steps in README")
        return 0
    real = [(ep, get("so101_6dof")) for ep in read_lerobot_v3(REAL_ROOT)]
    m = evaluate(real, bugs=tuple(b for b in BUG_TYPES if b != "quat_swap"))
    print(f"REAL svla_so101_pickplace ({len(real)} episodes; no ee_quat so quat_swap not applicable; "
          f"rad limits from registry; lag_ref={m['lag_ref']})")
    print(format_table(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
