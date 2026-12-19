"""Dataset diff: episode adds/removals/changes by (index, content hash), per-joint marginal drift on observation.state,
and a schema diff of info.json features and fps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from symbiont_data.ingest.lerobot_reader import joint_names, read_lerobot_v3


def episode_hash(ep: dict) -> str:
    h = hashlib.sha256(str(ep.get("task", "")).encode())
    for k in ("t", "q", "action", "ee_quat"):
        if k in ep:
            h.update(np.ascontiguousarray(ep[k]).tobytes())
    return h.hexdigest()


def _schema(info: dict) -> dict:
    return {"fps": info.get("fps"), "features": {k: {"dtype": v.get("dtype"), "shape": v.get("shape")}
                                                 for k, v in info.get("features", {}).items()}}


def diff_schema(a: dict, b: dict) -> dict:
    sa, sb = _schema(a), _schema(b)
    fa, fb = sa["features"], sb["features"]
    return {"fps": (sa["fps"], sb["fps"]) if sa["fps"] != sb["fps"] else None,
            "added_features": sorted(fb.keys() - fa.keys()), "removed_features": sorted(fa.keys() - fb.keys()),
            "changed_features": {k: [fa[k], fb[k]] for k in sorted(fa.keys() & fb.keys()) if fa[k] != fb[k]}}


def diff_episodes(a: list[dict], b: list[dict]) -> dict:
    """Episodes are matched by position, not identity: removing episode 0 marks every later episode as changed."""
    ha, hb = [episode_hash(e) for e in a], [episode_hash(e) for e in b]
    common = min(len(ha), len(hb))
    return {"added": list(range(len(ha), len(hb))), "removed": list(range(len(hb), len(ha))),
            "changed": [i for i in range(common) if ha[i] != hb[i]],
            "unchanged": sum(ha[i] == hb[i] for i in range(common))}


def diff_joints(a: list[dict], b: list[dict], names: list[str]) -> dict:
    """Per-joint KS statistic and Wasserstein distance between pooled observation.state columns."""
    if not a or not b:
        return {}
    qa = np.concatenate([e["q"] for e in a])
    qb = np.concatenate([e["q"] for e in b])
    if qa.shape[1] != qb.shape[1]:  # comparing joint j of one arm with joint j of another would be meaningless
        raise ValueError(f"joint count differs: {qa.shape[1]} vs {qb.shape[1]}; per-joint drift not computed")
    out = {}
    for j in range(qa.shape[1]):
        ks = ks_2samp(qa[:, j], qb[:, j])  # shortcut: frames are autocorrelated, no p-value; upgrade: effective sample size
        out[names[j] if j < len(names) else f"joint_{j}"] = {
            "ks": float(ks.statistic), "wasserstein": float(wasserstein_distance(qa[:, j], qb[:, j]))}
    return out


def diff_datasets(a_root, b_root) -> dict:
    a_root, b_root = Path(a_root), Path(b_root)
    info_a, info_b = (json.loads((r / "meta/info.json").read_text()) for r in (a_root, b_root))
    ea, eb = read_lerobot_v3(a_root), read_lerobot_v3(b_root)
    names = joint_names(info_a) or []
    return {"schema": diff_schema(info_a, info_b), "episodes": diff_episodes(ea, eb),
            "joints": diff_joints(ea, eb, names)}
