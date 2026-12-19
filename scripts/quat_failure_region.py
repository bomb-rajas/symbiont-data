"""Measure where the scalar-dominance quaternion detector misfires on CLEAN wxyz streams.

Each stream is one constant rotation (T identical rows) about a random axis, stored wxyz and declared wxyz.
Any "swapped" verdict is a false positive; "undecidable" is the explicit abstain verdict.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from symbiont_data.forensics.quaternion import detect_quat_swap  # noqa: E402

SEED, T, N_PER_ANGLE = 0, 200, 500


def main() -> None:
    rng = np.random.default_rng(SEED)
    print(f"seed={SEED} T={T} streams_per_angle={N_PER_ANGLE} declared=wxyz (all clean)")
    print(f"{'angle':>6}{'swapped(FP)':>13}{'undecidable':>13}{'ok':>8}")
    for deg in range(0, 181, 10):
        counts = {"swapped": 0, "undecidable": 0, "ok": 0}
        for _ in range(N_PER_ANGLE):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            xyzw = Rotation.from_rotvec(np.deg2rad(deg) * axis).as_quat(canonical=True)
            q = np.tile(xyzw[[3, 0, 1, 2]], (T, 1))  # wxyz storage
            counts[detect_quat_swap(q, "wxyz").verdict] += 1
        n = N_PER_ANGLE
        print(f"{deg:>6}{counts['swapped'] / n:>13.3f}{counts['undecidable'] / n:>13.3f}{counts['ok'] / n:>8.3f}")


if __name__ == "__main__":
    main()
