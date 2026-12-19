"""Unit-drift, timestamp and non-finite checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriftVerdict:
    flagged: bool
    ratio: float  # median over joints of max|q| / max|limit|
    suspected_unit: str


def detect_unit_drift(q, limits, threshold: float = 1.5) -> DriftVerdict:
    """Flag joint streams whose magnitudes exceed the joint limits: degrees stored as radians ONLY.

    Radians stored as degrees (values ~57x too small) are not detected. ratio is the median over joints
    of p99|q| / max|limit|. The 99th percentile (not max) keeps one glitch row from flagging a clean stream.
    shortcut: needs roughly T >= 100 rows for p99 to ignore a single spike row; upgrade: rolling-window median.
    """
    q = np.asarray(q, dtype=float)
    lim = np.asarray(limits, dtype=float)
    mag = np.maximum(np.abs(lim[:, 0]), np.abs(lim[:, 1]))
    mag = np.where(mag > 0, mag, 1.0)
    ratio = float(np.nanmedian(np.nanpercentile(np.abs(q), 99, axis=0) / mag))
    flagged = ratio > threshold
    return DriftVerdict(flagged, ratio, "deg" if flagged else "rad")


@dataclass(frozen=True)
class TimestampReport:
    non_monotonic: int
    duplicates: int
    dropped_frames: int
    flagged: bool


def detect_timestamp_issues(t, gap_factor: float = 1.5) -> TimestampReport:
    """Count backward steps, zero steps, and missing frames. Nominal period is the median of positive steps.

    A step longer than gap_factor * period counts as at least one dropped frame, so gap_factor < 1.5
    still flags (rounding alone would count a 1.3x step as zero dropped frames).
    """
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    non_mono = int(np.sum(dt < 0))
    dup = int(np.sum(dt == 0))
    pos = dt[dt > 0]
    dropped = 0
    if pos.size:
        med = float(np.median(pos))
        gaps = dt > gap_factor * med
        dropped = int(np.sum(np.maximum(np.round(dt[gaps] / med) - 1, 1)))
    return TimestampReport(non_mono, dup, dropped, non_mono > 0 or dup > 0 or dropped > 0)


def count_nonfinite(*arrays) -> int:
    return int(sum(np.size(a) - np.count_nonzero(np.isfinite(np.asarray(a, dtype=float))) for a in arrays))


def limits_in_unit(emb, unit: str) -> np.ndarray:
    """Registry joint limits (stored in emb.units['angle']) converted to 'rad' or 'deg'."""
    lim = np.asarray(emb.joint_limits, dtype=float)
    src = emb.units["angle"]
    if src == unit:
        return lim
    if (src, unit) == ("rad", "deg"):
        return np.rad2deg(lim)
    if (src, unit) == ("deg", "rad"):
        return np.deg2rad(lim)
    raise ValueError(f"cannot convert angle limits from {src!r} to {unit!r}")


def state_action_lag(pairs, max_lag: int = 15) -> np.ndarray:
    """Mean |action[t] - state[t+k]| per lag k and joint, pooled over (state, action) episode pairs.

    Shape (max_lag+1, dof). Pairs never cross episode boundaries. Needs every episode longer than max_lag.
    """
    tot, cnt = None, np.zeros(max_lag + 1)
    for s, a in pairs:
        s, a = np.asarray(s, dtype=float), np.asarray(a, dtype=float)
        if tot is None:
            tot = np.zeros((max_lag + 1, s.shape[1]))
        for k in range(max_lag + 1):
            d = np.abs(a[: len(a) - k] - s[k:])
            tot[k] += d.sum(axis=0)
            cnt[k] += len(d)
    if tot is None or not np.all(cnt > 0):
        raise ValueError("no usable (state, action) pairs for the requested max_lag")
    return tot / cnt[:, None]
