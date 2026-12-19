"""Forensics report for one real LeRobot v3.0 dataset root. Exit 0 if the data is absent.

usage: real_data_report.py [dataset_root]   (default: data/svla_so101_pickplace inside the repo)
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from symbiont_data.forensics.dataset_report import summarize  # noqa: E402

DEFAULT_ROOT = REPO / "data/svla_so101_pickplace"


def _dist(x, fmt: str = ".0f") -> str:
    x = np.asarray(x, dtype=float)
    return f"min {x.min():{fmt}} / median {np.median(x):{fmt}} / max {x.max():{fmt}}"


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else DEFAULT_ROOT
    if not (root / "meta/info.json").is_file():
        print("data not found: download steps in README")
        return 0
    s = summarize(root)
    fps = s["fps"]
    print(f"dataset: {s['dataset']}  codebase_version={s['codebase_version']}  robot_type={s['robot_type']}  fps={fps:g}")
    print(f"episodes={s['episodes']} frames={s['frames']} tasks={s['tasks']} dof={s['dof']} "
          f"ee_quat={'yes' if s['has_ee_quat'] else 'absent'}")
    print(f"{'check':<28}result")
    print(f"{'joint names':<28}{'match so101_6dof' if s['registry_match'] else 'no registry match (unconfirmed)'}")
    print(f"{'non-finite values':<28}{s['nonfinite']} (state, action, timestamp)")
    if "unit" in s:
        u = s["unit"]
        print(f"{'unit vs rad limits':<28}ratio {u['ratio_rad']:.2f} (threshold 1.5) -> flagged={u['flagged_rad']}"
              + (" -> rad expectation violated" if u["flagged_rad"] else " -> rad expectation not violated"))
        print(f"{'unit vs deg limits':<28}ratio {u['ratio_deg']:.2f} -> flagged={u['flagged_deg']}"
              + (" -> degree expectation violated" if u["flagged_deg"] else " -> degree expectation not violated"))
        print(f"{'unit verdict':<28}ambiguous: degrees vs normalized range (+-100)")
    else:
        print(f"{'unit vs registry limits':<28}not applicable (unconfirmed; no registry embodiment matches)")
    hits = ", ".join(f"{n} action={a} state={q}" for n, (a, q) in s["frames_at_100"].items() if a or q) or "none"
    print(f"{'frames at exactly +-100':<28}{hits}")
    print(f"{'timestamp non-monotonic':<28}{s['ts_non_monotonic']}")
    print(f"{'timestamp duplicates':<28}{s['ts_duplicates']}")
    print(f"{'timestamp dropped frames':<28}{s['ts_dropped']} (episodes flagged: {s['ts_flagged_eps']})")
    print(f"{'dt vs 1/fps':<28}median dt {s['dt_median_s']:.6f}s (1/fps={1 / fps:.6f}), "
          f"max |dt-1/fps| {s['dt_max_dev_s']:.2e}s")
    sem = "" if s["action_state_overlap"] else "; action semantics unconfirmed (action and state ranges disjoint)"
    print(f"{'action vs state lag':<28}best k={s['lag_best_k']} frames ({s['lag_best_ms']:.0f} ms), "
          f"MAE lag0={s['lag_mae_lag0']:.3f}, best={s['lag_mae_best']:.3f} (raw units, max_lag used {s['lag_max_used']})"
          f"{sem}")
    print(f"{'  per-episode median k':<28}{s['lag_per_ep_median']:.0f} frames")
    print(f"{'frames per episode':<28}min {s['ep_len_min']} / median {s['ep_len_median']:.0f} / max {s['ep_len_max']}")
    print(f"{'duration s per episode':<28}min {s['ep_len_min'] / fps:.2f} / median {s['ep_len_median'] / fps:.2f} / "
          f"max {s['ep_len_max'] / fps:.2f} (frames / fps)")
    if s["videos"] is None:
        print(f"{'video':<28}skipped")
    for key, v in (s["videos"] or {}).items():
        if not v["episodes"]:
            print(f"video {key}: no files on disk")
            for msg in v["issues"]:
                print(f"{'  issue':<28}{msg}")
            continue
        decl = "declared" if v["declared"] else "not declared"
        print(f"video {key} ({v['files']} file(s))")
        print(f"{'  codec / size / fps':<28}{v['codec']} {v['width']}x{v['height']} {v['stream_fps']:g} fps ({decl})")
        print(f"{'  frames':<28}decoded {v['decoded']} vs meta {v['meta_frames']}, "
              f"episodes with count mismatch {v['count_mismatch_eps']}")
        print(f"{'  drift / span / frozen':<28}max drift {v['max_drift_s'] * 1000:.3f} ms, max span err "
              f"{v['max_span_err_s']:.2e} s, frozen median {v['frozen_median']:.3f} max {v['frozen_max']:.3f} "
              f"(exact-equality lower bound)")
        for msg in v["issues"]:
            print(f"{'  issue':<28}{msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
