"""Seeded fault injection and detector evaluation."""

from __future__ import annotations

import itertools
import math

import numpy as np

from symbiont_data.forensics.checks import count_nonfinite, detect_timestamp_issues, detect_unit_drift
from symbiont_data.forensics.quaternion import detect_quat_swap
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import Embodiment, get

BUG_TYPES = ("quat_swap", "deg_rad", "nan_burst", "timestamp_dropout")
# all 23 non-identity reorderings of 4 components; the hard arm draws from these
_NON_IDENTITY_PERMS = [list(p) for p in itertools.permutations(range(4)) if p != (0, 1, 2, 3)]


def inject(ep: dict, bug: str, embodiment: Embodiment, rng: np.random.Generator, hard: bool = False) -> dict:
    """hard=True: any reordering for quat_swap, and single-frame dropouts. Easy arm keeps the original single bug."""
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in ep.items()}
    T = len(out["t"])
    if bug == "quat_swap":
        # same rotations stored in another component order, still labelled as declared
        if hard:
            perm = _NON_IDENTITY_PERMS[int(rng.integers(len(_NON_IDENTITY_PERMS)))]
        else:
            perm = [1, 2, 3, 0] if embodiment.quat_convention == "wxyz" else [3, 0, 1, 2]
        out["ee_quat"] = out["ee_quat"][:, perm]
    elif bug == "deg_rad":
        out["q"] = np.rad2deg(out["q"])
    elif bug == "nan_burst":
        length = int(rng.integers(3, 11))
        start = int(rng.integers(0, T - length))
        out["q"][start:start + length] = np.nan
    elif bug == "timestamp_dropout":
        k = 1 if hard else int(rng.integers(1, 4))
        start = int(rng.integers(T // 4, T - T // 4 - k))
        keep = np.ones(T, dtype=bool)
        keep[start:start + k] = False
        for key in ("t", "q", "ee_quat"):
            out[key] = out[key][keep]
    else:
        raise ValueError(f"unknown bug type {bug!r}")
    return out


def detect_all(ep: dict, embodiment: Embodiment) -> dict[str, bool]:
    finite = np.all(np.isfinite(ep["ee_quat"]), axis=1)  # NaN rows are the nan_burst detector's job
    return {
        "quat_swap": detect_quat_swap(ep["ee_quat"][finite], embodiment.quat_convention).swapped,
        "deg_rad": detect_unit_drift(ep["q"], embodiment.joint_limits).flagged,
        "nan_burst": count_nonfinite(ep["q"], ep["ee_quat"]) > 0,
        "timestamp_dropout": detect_timestamp_issues(ep["t"]).flagged,
    }


def make_corpus(n_episodes: int = 100, n_steps: int = 300, seed: int = 0, hard: bool = False):
    """Alternate so101 / panda; half the episodes get one random bug. Returns (episode, embodiment, label).

    Easy arm: rotations within ~50 deg, joints swing 80% of range, one quat order. Circular by construction:
    the detectors' assumptions match the generator. Hard arm: rotations up to 180 deg, joints swing 5% of
    range (degree-valued joints then sit near the limit-ratio threshold), quat reorderings from all 23 perms.
    """
    rng = np.random.default_rng(seed)
    embs = [get("so101_6dof"), get("franka_panda_7dof")]
    corrupt = set(rng.permutation(n_episodes)[: n_episodes // 2].tolist())
    gen = dict(joint_amp=0.05, rot_scale=math.pi / math.sqrt(3)) if hard else {}
    corpus = []
    for i in range(n_episodes):
        emb = embs[i % 2]
        ep = make_episode(emb, n_steps, seed=seed * 10007 + i, **gen)
        label = None
        if i in corrupt:
            label = BUG_TYPES[int(rng.integers(len(BUG_TYPES)))]
            ep = inject(ep, label, emb, rng, hard=hard)
        corpus.append((ep, emb, label))
    return corpus


def _metrics(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {**c, "precision": precision, "recall": recall, "f1": f1, "fpr": fpr}


def evaluate(corpus) -> dict:
    """Per-bug confusion counts. Negatives for bug X are every episode whose label is not X."""
    counts = {b: dict(tp=0, fp=0, fn=0, tn=0) for b in BUG_TYPES}
    for ep, emb, label in corpus:
        flags = detect_all(ep, emb)
        for b in BUG_TYPES:
            truth, pred = label == b, flags[b]
            if truth and pred:
                counts[b]["tp"] += 1
            elif truth:
                counts[b]["fn"] += 1
            elif pred:
                counts[b]["fp"] += 1
            else:
                counts[b]["tn"] += 1
    overall = {k: sum(counts[b][k] for b in BUG_TYPES) for k in ("tp", "fp", "fn", "tn")}
    return {"per_bug": {b: _metrics(counts[b]) for b in BUG_TYPES}, "overall": _metrics(overall)}


def format_table(metrics: dict) -> str:
    rows = [f"{'bug':<20}{'TP':>4}{'FP':>5}{'FN':>5}{'TN':>5}{'prec':>8}{'recall':>8}{'F1':>8}{'FPR':>8}"]
    for name, m in list(metrics["per_bug"].items()) + [("OVERALL", metrics["overall"])]:
        rows.append(
            f"{name:<20}{m['tp']:>4}{m['fp']:>5}{m['fn']:>5}{m['tn']:>5}"
            f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{m['fpr']:>8.3f}"
        )
    return "\n".join(rows)
