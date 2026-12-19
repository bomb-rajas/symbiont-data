"""Forensics report on the downloaded real LeRobot v3.0 dataset (data/svla_so101_pickplace). Exit 0 if absent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from symbiont_data.forensics.checks import (  # noqa: E402
    count_nonfinite, detect_timestamp_issues, detect_unit_drift, limits_in_unit, state_action_lag,
)
from symbiont_data.ingest.lerobot_reader import read_lerobot_v3  # noqa: E402
from symbiont_data.registry import get  # noqa: E402

DEFAULT_ROOT = REPO / "data/svla_so101_pickplace"
MAX_LAG = 15


def _dist(x, fmt: str = ".0f") -> str:
    x = np.asarray(x, dtype=float)
    return f"min {x.min():{fmt}} / median {np.median(x):{fmt}} / max {x.max():{fmt}}"


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else DEFAULT_ROOT
    if not (root / "meta/info.json").is_file():
        print("data not found: download steps in README")
        return 0
    rel = root.resolve().relative_to(REPO) if root.resolve().is_relative_to(REPO) else root
    info = json.loads((root / "meta/info.json").read_text())
    so101 = get("so101_6dof")
    eps = read_lerobot_v3(root)
    fps = float(info["fps"])
    q = np.concatenate([e["q"] for e in eps]).astype(float)
    act = np.concatenate([e["action"] for e in eps]).astype(float)
    t_all = np.concatenate([e["t"] for e in eps])
    names = [n.removesuffix(".pos") for n in info["features"]["observation.state"]["names"]]

    print(f"dataset: {rel}  codebase_version={info['codebase_version']}  robot_type={info['robot_type']}  fps={fps:g}")
    print(f"episodes={len(eps)} frames={len(q)} tasks={sorted({e['task'] for e in eps})}")
    print(f"{'check':<28}result")
    print(f"{'joint names':<28}{'match so101_6dof' if names == list(so101.joint_names) else f'MISMATCH {names}'}"
          f" (after stripping .pos)")
    print(f"{'robot_type vs registry':<28}info.json says {info['robot_type']!r}; registry id {so101.id!r} (reported, not a bug)")
    print(f"{'non-finite values':<28}{count_nonfinite(q, act, t_all)} (state, action, timestamp)")

    # units: unit is ambiguous (degrees, or a LeRobot normalized +-100 range). Registry limits are radians.
    lim_deg = limits_in_unit(so101, "deg")
    v_rad = detect_unit_drift(q, so101.joint_limits)
    v_deg = detect_unit_drift(q, lim_deg)
    print(f"{'unit vs rad limits':<28}ratio {v_rad.ratio:.2f} (threshold 1.5) -> flagged={v_rad.flagged}"
          + (" -> rad expectation violated" if v_rad.flagged else " -> rad expectation not violated"))
    print(f"{'unit vs deg limits':<28}ratio {v_deg.ratio:.2f} -> flagged={v_deg.flagged}"
          + (" -> degree expectation violated" if v_deg.flagged else " -> degree expectation not violated"))
    # normalized-range reading: frames sitting exactly on +-100, per joint (action, state)
    at100 = {n: (int(np.sum(np.abs(act[:, j]) == 100.0)), int(np.sum(np.abs(q[:, j]) == 100.0)))
             for j, n in enumerate(names)}
    hits = ", ".join(f"{n} action={a} state={s}" for n, (a, s) in at100.items() if a or s) or "none"
    print(f"{'frames at exactly +-100':<28}{hits}")
    print(f"{'unit verdict':<28}ambiguous: degrees vs normalized range (+-100)")
    print("per joint (limit columns: registry rad limits converted to deg; unit ambiguous, so values are raw):")
    print(f"  {'joint':<14}{'min':>9}{'max':>9}{'p99|q|':>9}{'lim lo':>9}{'lim hi':>9}{'out-of-lim':>12}")
    for j, n in enumerate(names):
        lo, hi = lim_deg[j]
        out = int(np.sum((q[:, j] < lo) | (q[:, j] > hi)))
        print(f"  {n:<14}{q[:, j].min():>9.2f}{q[:, j].max():>9.2f}{np.percentile(np.abs(q[:, j]), 99):>9.2f}"
              f"{lo:>9.2f}{hi:>9.2f}{out:>12d}")
    print("out-of-lim counts are an artefact of the unit ambiguity (limits are in deg, data may be normalized), not a finding")

    # timestamps: per episode, so restarts at each episode boundary are not counted as backward steps
    reps = [detect_timestamp_issues(e["t"]) for e in eps]
    dt = np.concatenate([np.diff(e["t"]) for e in eps])
    print(f"{'timestamp non-monotonic':<28}{sum(r.non_monotonic for r in reps)}")
    print(f"{'timestamp duplicates':<28}{sum(r.duplicates for r in reps)}")
    print(f"{'timestamp dropped frames':<28}{sum(r.dropped_frames for r in reps)} (episodes flagged: {sum(r.flagged for r in reps)})")
    print(f"{'dt vs 1/fps':<28}median dt {np.median(dt):.6f}s (1/fps={1 / fps:.6f}), max |dt-1/fps| {np.max(np.abs(dt - 1 / fps)):.2e}s"
          " (float32 timestamps)")
    print(f"{'episode start t0':<28}max |t[0]| {max(abs(e['t'][0]) for e in eps):.2e}s")

    # state vs action: action[t] should be matched by state[t+k] for some k >= 0
    mae = state_action_lag([(e["q"], e["action"]) for e in eps], MAX_LAG)
    best_k = mae.mean(axis=1).argmin()
    per_ep_best = [int(state_action_lag([(e["q"], e["action"])], MAX_LAG).mean(axis=1).argmin()) for e in eps]
    print(f"{'action vs state lag':<28}best k={best_k} frames ({best_k / fps * 1000:.0f} ms); "
          f"mean MAE lag0={mae[0].mean():.3f}, lag{best_k}={mae[best_k].mean():.3f} (raw units)")
    print(f"{'  per-episode best k':<28}{_dist(per_ep_best)} frames; "
          f"histogram {dict(sorted({k: per_ep_best.count(k) for k in set(per_ep_best)}.items()))}")
    gj = names.index("gripper")
    print(f"{'  gripper best k':<28}{int(mae[:, gj].argmin())} frames; MAE lag0={mae[0, gj]:.3f}, "
          f"best={mae[:, gj].min():.3f}")
    print(f"{'  per-joint best k':<28}{dict(zip(names, mae.argmin(axis=0).tolist()))}")

    # per-episode summary
    frames = [len(e["t"]) for e in eps]
    print(f"{'frames per episode':<28}{_dist(frames)}")
    print(f"{'duration s per episode':<28}{_dist(np.array(frames) / fps, '.2f')} (frames / fps)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
