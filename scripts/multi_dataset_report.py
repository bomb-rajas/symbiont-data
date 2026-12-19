"""One markdown table across every LeRobot v3 dataset folder under a datasets directory. Exit 0 if none found.

usage: multi_dataset_report.py [datasets_dir]   (default: the `datasets/` folder next to the repo)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from symbiont_data.forensics.dataset_report import summarize  # noqa: E402

DEFAULT_DIR = REPO.parent / "datasets"


def _video_cell(videos) -> tuple[str, str, str, str]:
    if videos is None:
        return "skipped", "-", "-", "-"
    if not videos:
        return "none", "-", "-", "-"
    if not all(v["episodes"] for v in videos.values()):
        return "missing files", "-", "-", "-"
    mism = sum(v["count_mismatch_eps"] for v in videos.values())
    drift = np.nanmax([v["max_drift_s"] for v in videos.values()]) * 1000
    frozen = max(v["frozen_max"] for v in videos.values())
    issues = sum(len(v["issues"]) for v in videos.values())
    return f"{len(videos)} ({'/'.join(sorted({v['codec'] for v in videos.values()}))})", str(mism), f"{drift:.3f}", (
        f"{frozen:.3f}; issues {issues}")


def row(s: dict) -> str:
    ts = s["ts_non_monotonic"] + s["ts_duplicates"] + s["ts_dropped"]
    streams, mism, drift, frozen = _video_cell(s["videos"])
    sem = "ranges overlap" if s["action_state_overlap"] else "unconfirmed (ranges disjoint)"
    cells = [
        s["dataset"], s["robot_type"], str(s["dof"]), f"{s['fps']:g}", str(s["episodes"]), str(s["frames"]),
        str(s["nonfinite"]), f"{ts} (flagged eps {s['ts_flagged_eps']})",
        f"{s['lag_best_k']} ({s['lag_best_ms']:.0f} ms)", sem, streams, mism, drift, frozen,
    ]
    return "| " + " | ".join(cells) + " |"


def main(argv: list[str]) -> int:
    base = Path(argv[1]) if len(argv) > 1 else DEFAULT_DIR
    roots = sorted(p.parent.parent for p in base.glob("*/meta/info.json")) if base.is_dir() else []
    if not roots:
        print("no datasets found: download steps in README")
        return 0
    print("| dataset | robot_type | dof | fps | episodes | frames | non-finite | timestamp issues | "
          "action-state best k | action semantics | video streams (codec) | video count-mismatch eps | "
          "max drift ms | frozen max; video issues |")
    print("|" + "---|" * 14)
    for r in roots:
        print(row(summarize(r)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
