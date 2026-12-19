"""Per-dataset numbers for the real-data reports. Every value is computed from the files on disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from symbiont_data.forensics.checks import count_nonfinite, detect_timestamp_issues, detect_unit_drift, limits_in_unit, state_action_lag
from symbiont_data.forensics.video import check_videos
from symbiont_data.ingest.lerobot_reader import joint_names, read_lerobot_v3, read_meta
from symbiont_data.registry import get

MAX_LAG = 15
SO101 = get("so101_6dof")


def _short(names, dof: int) -> list[str]:
    """Joint names without the LeRobot ".pos" suffix; generic j0.. names when the dataset declares none."""
    return [n.removesuffix(".pos") for n in names] if names else [f"j{j}" for j in range(dof)]


def summarize(root, video: bool = True) -> dict:
    root = Path(root)
    info, _ = read_meta(root)
    eps = read_lerobot_v3(root)
    fps = float(info["fps"])
    names = joint_names(info)
    q = np.concatenate([e["q"] for e in eps]).astype(float)
    act = np.concatenate([e["action"] for e in eps]).astype(float)
    t_all = np.concatenate([e["t"] for e in eps])
    lengths = np.array([len(e["t"]) for e in eps])

    # lag: a clamped max_lag keeps short episodes usable; state_action_lag needs every episode longer than max_lag
    lag_used = int(min(MAX_LAG, lengths.min() - 1))
    mae = state_action_lag([(e["q"], e["action"]) for e in eps], lag_used)
    best_k = int(mae.mean(axis=1).argmin())
    per_ep_k = [int(state_action_lag([(e["q"], e["action"])], lag_used).mean(axis=1).argmin()) for e in eps]
    # action semantics are unconfirmed if any joint's action range is disjoint from its state range
    overlap = bool(np.all((act.min(0) <= q.max(0)) & (q.min(0) <= act.max(0))))

    reps = [detect_timestamp_issues(e["t"]) for e in eps]
    dt = np.concatenate([np.diff(e["t"]) for e in eps])
    s = {
        "dataset": root.name, "codebase_version": info["codebase_version"], "robot_type": info["robot_type"],
        "dof": q.shape[1], "joint_names": names, "fps": fps, "episodes": len(eps), "frames": len(q),
        "tasks": len({e["task"] for e in eps}), "ep_len_min": int(lengths.min()),
        "ep_len_median": float(np.median(lengths)), "ep_len_max": int(lengths.max()),
        "has_ee_quat": "ee_quat" in eps[0], "nonfinite": count_nonfinite(q, act, t_all),
        "ts_non_monotonic": sum(r.non_monotonic for r in reps), "ts_duplicates": sum(r.duplicates for r in reps),
        "ts_dropped": sum(r.dropped_frames for r in reps), "ts_flagged_eps": sum(r.flagged for r in reps),
        "dt_median_s": float(np.median(dt)), "dt_max_dev_s": float(np.max(np.abs(dt - 1 / fps))),
        "lag_max_used": lag_used, "lag_best_k": best_k, "lag_best_ms": best_k / fps * 1000,
        "lag_mae_lag0": float(mae[0].mean()), "lag_mae_best": float(mae[best_k].mean()),
        "lag_per_ep_median": float(np.median(per_ep_k)), "action_state_overlap": overlap,
        "frames_at_100": {n: (int(np.sum(np.abs(act[:, j]) == 100.0)), int(np.sum(np.abs(q[:, j]) == 100.0)))
                          for j, n in enumerate(_short(names, q.shape[1]))},
        "registry_match": names is not None and [n.removesuffix(".pos") for n in names] == list(SO101.joint_names),
        "videos": check_videos(root) if video else None,
    }
    if s["registry_match"]:
        lim_deg = limits_in_unit(SO101, "deg")
        v_rad, v_deg = detect_unit_drift(q, SO101.joint_limits), detect_unit_drift(q, lim_deg)
        s["unit"] = {"ratio_rad": v_rad.ratio, "flagged_rad": v_rad.flagged, "ratio_deg": v_deg.ratio,
                     "flagged_deg": v_deg.flagged, "limits_deg": lim_deg.tolist()}
    return s
