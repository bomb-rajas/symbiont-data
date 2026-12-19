"""Quaternion checks. SciPy stores quaternions as xyzw; embodiments may declare wxyz."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _to_xyzw(q: np.ndarray, conv: str) -> np.ndarray:
    return q[:, [1, 2, 3, 0]] if conv == "wxyz" else q


def _from_xyzw(q: np.ndarray, conv: str) -> np.ndarray:
    return q[:, [3, 0, 1, 2]] if conv == "wxyz" else q


UNDECIDABLE_GAP = 0.1  # |frac_wxyz - frac_xyzw| below this: neither order is clearly scalar-dominant


@dataclass(frozen=True)
class QuatVerdict:
    declared: str
    guess: str | None  # None when verdict == "undecidable"
    confidence: float  # 1 - min_frac/max_frac over the two hypotheses' scalar-dominance fractions, in [0, 1]
    swapped: bool
    nonunit_max_dev: float  # max | |q| - 1 | over the input rows
    verdict: str  # "ok" | "swapped" | "undecidable"


def detect_quat_swap(q, declared: str = "wxyz", threshold: float = 0.5) -> QuatVerdict:
    """Guess the component order from scalar dominance.

    Geodesic step sizes cannot discriminate: permuting components is an isometry of S^3, so every
    consecutive angle is unchanged under either reading. shortcut: assumes rotations within ~90 deg
    of identity (scalar part is the largest component); clean wxyz streams start misfiring as "swapped"
    near 100 deg (README, Quaternion detection); upgrade: check FK parity against URDF in sim_parity.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 4 or q.shape[0] < 3:
        raise ValueError("expected a [T,4] quaternion stream with T >= 3")
    if not np.all(np.isfinite(q)):
        raise ValueError("non-finite quaternion; drop NaN rows before calling")
    frac = {
        "wxyz": float(np.mean(np.abs(q[:, 0]) >= np.max(np.abs(q[:, 1:]), axis=1))),
        "xyzw": float(np.mean(np.abs(q[:, 3]) >= np.max(np.abs(q[:, :3]), axis=1))),
    }
    nonunit = float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0)))
    lo, hi = min(frac.values()), max(frac.values())
    if hi - lo < UNDECIDABLE_GAP:
        return QuatVerdict(declared, None, 0.0, False, nonunit, "undecidable")
    guess = max(frac, key=frac.get)
    confidence = 1.0 - lo / hi  # hi >= UNDECIDABLE_GAP > 0 here
    swapped = guess != declared and confidence >= threshold
    return QuatVerdict(declared, guess, confidence, swapped, nonunit, "swapped" if swapped else "ok")


def fix_quat_swap(q, declared: str, guess: str) -> np.ndarray:
    """Reinterpret the stored columns as `guess` and rewrite them in `declared` order."""
    q = np.asarray(q, dtype=float)
    return _from_xyzw(_to_xyzw(q, guess), declared)


def slerp_resample(t, quats, t_new, convention: str = "wxyz") -> np.ndarray:
    """Geodesic SLERP on a strictly increasing time base. Output uses `convention` and w>=0 (xyzw canonical)."""
    t = np.asarray(t, dtype=float)
    t_new = np.asarray(t_new, dtype=float)
    q = _to_xyzw(np.asarray(quats, dtype=float), convention)
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")
    if t_new.min() < t[0] or t_new.max() > t[-1]:
        raise ValueError("t_new must lie inside [t[0], t[-1]]")
    # shortest path: flip each sample into the hemisphere of its predecessor
    d = np.einsum("ij,ij->i", q[1:], q[:-1])
    sign = np.concatenate([[1.0], np.cumprod(np.where(d < 0, -1.0, 1.0))])
    out = Slerp(t, Rotation.from_quat(q * sign[:, None]))(t_new).as_quat(canonical=True)
    return _from_xyzw(out, convention)
