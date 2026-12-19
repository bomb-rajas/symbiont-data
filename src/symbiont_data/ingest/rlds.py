"""RLDS-style step episodes over a documented npz layout. Real TFRecord reading is NOT built (no tensorflow).

Layout: <root>/episode_NNNNNN.npz, one file per episode, read in sorted name order. Arrays per episode (T steps):
  observation/<name>    (T, ...) numeric; observation/state is required
  observation/ee_quat   (T, 4), optional here, required for conversion
  action                (T, ...) numeric
  is_first, is_last, is_terminal   (T,) bool; is_first only at step 0, is_last only at step T-1,
                                   is_terminal only at step T-1
  language_instruction  (T,) unicode, identical in every step (the episode task)

Conversion to LeRobot v3 (rlds_to_lerobot_v3) assumes, and does not check:
  - t = arange(T) / embodiment.control_hz, because RLDS steps carry no timestamps;
  - observation/ee_quat is already in embodiment.quat_convention.
It does check that action equals the next observation/state (last step repeats), because write_v3 derives action
from the state and would otherwise silently replace the recorded action.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from symbiont_data.ingest.lerobot_v3 import write_v3
from symbiont_data.registry import Embodiment

REQUIRED = ("observation/state", "action", "is_first", "is_last", "is_terminal", "language_instruction")


def _check_episode(arrays: dict, where: str) -> str:
    """Validate one episode's arrays; return its language_instruction string."""
    for key in REQUIRED:
        if key not in arrays:
            raise ValueError(f"{where}: missing key {key!r}")
    T = len(arrays["is_first"])
    for key, arr in arrays.items():
        if len(arr) != T:
            raise ValueError(f"{where}: {key} has {len(arr)} steps, is_first has {T}")
    for key in ("is_first", "is_last", "is_terminal"):
        if arrays[key].dtype != bool:
            raise ValueError(f"{where}: {key} must be bool, got {arrays[key].dtype}")
    if int(arrays["is_first"].sum()) != 1 or not arrays["is_first"][0]:
        raise ValueError(f"{where}: must have exactly one is_first, at step 0")
    if int(arrays["is_last"].sum()) != 1 or not arrays["is_last"][-1]:
        raise ValueError(f"{where}: must have exactly one is_last, at the final step")
    if arrays["is_terminal"][:-1].any():
        raise ValueError(f"{where}: is_terminal may be True only on the final step")
    lang = np.asarray(arrays["language_instruction"]).astype(str)
    distinct = set(lang.tolist())
    if len(distinct) != 1:
        raise ValueError(f"{where}: language_instruction must be the same in every step, got {len(distinct)} values")
    text = distinct.pop()
    if not text.strip():
        raise ValueError(f"{where}: language_instruction must be non-empty")
    return text


def read_rlds_dir(root) -> list[dict]:
    root = Path(root)
    shards = sorted(root.glob("*.tfrecord*"))
    if shards:
        raise ValueError(
            f"{root}: TFRecord shards are not supported; convert to episode_NNNNNN.npz (see rlds.py docstring)")
    files = sorted(root.glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"{root}: no episode_*.npz files")
    episodes = []
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        task = _check_episode(arrays, str(p))
        episodes.append({**arrays, "language_instruction": task})
    return episodes


def rlds_to_lerobot_v3(rlds_root, out_root, embodiment: Embodiment, *, action_atol: float = 1e-6) -> None:
    """Convert an npz RLDS directory to a LeRobot v3 layout. All checks run before anything is written."""
    episodes = []
    for ep in read_rlds_dir(rlds_root):
        where = f"{rlds_root} task={ep['language_instruction']!r}"
        q = np.asarray(ep["observation/state"], dtype=float)
        if q.ndim != 2 or q.shape[1] != embodiment.dof:
            raise ValueError(f"{where}: observation/state has shape {q.shape}, embodiment dof is {embodiment.dof}")
        if "observation/ee_quat" not in ep:
            raise ValueError(f"{where}: missing observation/ee_quat, which write_v3 requires")
        quat = np.asarray(ep["observation/ee_quat"], dtype=float)
        if quat.shape != (len(q), 4):
            raise ValueError(f"{where}: observation/ee_quat has shape {quat.shape}, expected {(len(q), 4)}")
        action = np.asarray(ep["action"], dtype=float)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(action))):
            raise ValueError(f"{where}: non-finite values in observation/state or action")
        if action.shape != q.shape:
            raise ValueError(f"{where}: action has shape {action.shape}, expected {q.shape}")
        target = np.concatenate([q[1:], q[-1:]])  # write_v3 convention: last target repeats
        dev = float(np.abs(action - target).max())
        if dev > action_atol:
            raise ValueError(
                f"{where}: action is not the next observation/state (max abs deviation {dev:.3g}); "
                "write_v3 would replace it, so conversion is refused")
        episodes.append({
            "t": np.arange(len(q)) / embodiment.control_hz, "q": q, "ee_quat": quat,
            "task": ep["language_instruction"],
        })
    write_v3(out_root, episodes, embodiment)
