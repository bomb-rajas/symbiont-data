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
    """Flag joint streams whose magnitudes exceed the joint limits (degrees stored as radians)."""
    q = np.asarray(q, dtype=float)
    lim = np.asarray(limits, dtype=float)
    mag = np.maximum(np.abs(lim[:, 0]), np.abs(lim[:, 1]))
    mag = np.where(mag > 0, mag, 1.0)
    ratio = float(np.nanmedian(np.nanmax(np.abs(q), axis=0) / mag))
    flagged = ratio > threshold
    return DriftVerdict(flagged, ratio, "deg" if flagged else "rad")


@dataclass(frozen=True)
class TimestampReport:
    non_monotonic: int
    duplicates: int
    dropped_frames: int
    flagged: bool


def detect_timestamp_issues(t, gap_factor: float = 1.5) -> TimestampReport:
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    non_mono = int(np.sum(dt < 0))
    dup = int(np.sum(dt == 0))
    pos = dt[dt > 0]
    dropped = 0
    if pos.size:
        med = float(np.median(pos))
        gaps = dt > gap_factor * med
        dropped = int(np.sum(np.round(dt[gaps] / med) - 1))
    return TimestampReport(non_mono, dup, dropped, non_mono > 0 or dup > 0 or dropped > 0)


def count_nonfinite(*arrays) -> int:
    return int(sum(np.size(a) - np.count_nonzero(np.isfinite(np.asarray(a, dtype=float))) for a in arrays))
