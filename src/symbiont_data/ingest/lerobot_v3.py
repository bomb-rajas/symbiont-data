"""LeRobotDataset v3.0-style layout writer/reader, not validated against the lerobot library. No videos are written."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from symbiont_data.registry import Embodiment

CODEBASE_VERSION = "v3.0"
CHUNK_SIZE = 1000  # max data files per chunk directory (LeRobot chunks_size)
FILE_FRAMES = 1_000_000  # frame budget per data file; whole episodes only, rollover when exceeded
DATA_FILES_SIZE_IN_MB = 100  # declared metadata only; rollover is by frame budget, not bytes
VIDEO_FILES_SIZE_IN_MB = 500  # declared metadata only; no videos are written


def _stats(a: np.ndarray) -> dict:
    a = a.reshape(len(a), -1)
    return {
        "min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
        "std": a.std(0).tolist(), "count": [int(len(a))],
    }


def _fixed(col, width: int) -> np.ndarray:
    return col.combine_chunks().flatten().to_numpy().reshape(-1, width)


def _assign_files(lengths: list[int], file_frames: int) -> list[tuple[int, int]]:
    """(chunk, file) per episode. Whole episodes go into a file until its frame budget would be exceeded."""
    out, c, f, used = [], 0, 0, 0
    for n in lengths:
        if used and used + n > file_frames:
            f, used = f + 1, 0
            if f == CHUNK_SIZE:
                c, f = c + 1, 0
        out.append((c, f))
        used += n
    return out


def _next_targets(q: np.ndarray) -> np.ndarray:
    """Action = next-step joint target; the last frame repeats."""
    return np.concatenate([q[1:], q[-1:]])


def write_v3(root, episodes: list[dict], embodiment: Embodiment, file_frames: int = FILE_FRAMES) -> None:
    root = Path(root)
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    tasks = list(dict.fromkeys(ep["task"] for ep in episodes))
    dof = embodiment.dof

    lengths = [len(ep["t"]) for ep in episodes]
    starts = np.concatenate([[0], np.cumsum(lengths)])
    where = _assign_files(lengths, file_frames)
    ep_rows = [{
        "episode_index": e, "data/chunk_index": c, "data/file_index": f,
        "dataset_from_index": int(starts[e]), "dataset_to_index": int(starts[e + 1]),
        "length": lengths[e], "tasks": [episodes[e]["task"]],
    } for e, (c, f) in enumerate(where)]

    q = np.concatenate([ep["q"] for ep in episodes]).astype(np.float32)
    action = np.concatenate([_next_targets(ep["q"]) for ep in episodes]).astype(np.float32)
    quat = np.concatenate([ep["ee_quat"] for ep in episodes])
    t = np.concatenate([ep["t"] for ep in episodes])
    frame = np.concatenate([np.arange(n) for n in lengths]).astype(np.int64)
    ep_idx = np.concatenate([np.full(n, e) for e, n in enumerate(lengths)]).astype(np.int64)
    index = np.arange(starts[-1], dtype=np.int64)
    task_idx = np.concatenate([np.full(n, tasks.index(ep["task"])) for n, ep in zip(lengths, episodes)]).astype(np.int64)

    # one parquet per (chunk, file); episodes are contiguous so each file is a row slice
    for c, f in sorted(set(where)):
        eps_in = [e for e, w in enumerate(where) if w == (c, f)]
        lo, hi = starts[eps_in[0]], starts[eps_in[-1] + 1]
        table = pa.table({
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(q[lo:hi].ravel()), dof),
            "action": pa.FixedSizeListArray.from_arrays(pa.array(action[lo:hi].ravel()), dof),
            "observation.ee_quat": pa.FixedSizeListArray.from_arrays(pa.array(quat[lo:hi].ravel()), 4),
            "timestamp": pa.array(t[lo:hi]),
            "frame_index": pa.array(frame[lo:hi]),
            "episode_index": pa.array(ep_idx[lo:hi]),
            "index": pa.array(index[lo:hi]),
            "task_index": pa.array(task_idx[lo:hi]),
        })
        out = root / f"data/chunk-{c:03d}/file-{f:03d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)
    pd.DataFrame(ep_rows).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(
        root / "meta/tasks.parquet"
    )

    names_quat = ["x", "y", "z", "w"] if embodiment.quat_convention == "xyzw" else ["w", "x", "y", "z"]
    fps = embodiment.control_hz
    stats = {
        "observation.state": _stats(q), "action": _stats(action), "observation.ee_quat": _stats(quat),
        "timestamp": _stats(t), "frame_index": _stats(frame), "episode_index": _stats(ep_idx),
        "index": _stats(index), "task_index": _stats(task_idx),
    }
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": embodiment.id,
        "total_episodes": len(episodes),
        "total_frames": int(starts[-1]),
        "total_tasks": len(tasks),
        "fps": fps,
        "splits": {"train": f"0:{len(episodes)}"},
        "chunks_size": CHUNK_SIZE,
        "data_files_size_in_mb": DATA_FILES_SIZE_IN_MB,
        "video_files_size_in_mb": VIDEO_FILES_SIZE_IN_MB,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [dof], "names": list(embodiment.joint_names), "fps": fps},
            "action": {"dtype": "float32", "shape": [dof], "names": list(embodiment.joint_names), "fps": fps},
            "observation.ee_quat": {"dtype": "float64", "shape": [4], "names": names_quat, "fps": fps},
            "timestamp": {"dtype": "float64", "shape": [1], "fps": fps},
            "frame_index": {"dtype": "int64", "shape": [1], "fps": fps},
            "episode_index": {"dtype": "int64", "shape": [1], "fps": fps},
            "index": {"dtype": "int64", "shape": [1], "fps": fps},
            "task_index": {"dtype": "int64", "shape": [1], "fps": fps},
        },
        # extra namespace; LeRobot readers ignore unknown top-level keys under this name
        "symbiont": {
            "embodiment_id": embodiment.id,
            "embodiment_version": embodiment.version,
            "embodiment_fingerprint": embodiment.fingerprint(),
            "quat_convention": embodiment.quat_convention,
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=2))


def read_v3(root) -> tuple[dict, list[dict]]:
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != CODEBASE_VERSION:
        raise ValueError(f"expected codebase_version {CODEBASE_VERSION}, got {info['codebase_version']}")
    dof = len(info["features"]["observation.state"]["names"])
    ep_meta = pd.read_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    files = sorted({(int(c), int(f)) for c, f in zip(ep_meta["data/chunk_index"], ep_meta["data/file_index"])})
    data = pa.concat_tables([
        pq.read_table(root / info["data_path"].format(chunk_index=c, file_index=f)) for c, f in files
    ])
    q = _fixed(data["observation.state"], dof)
    action = _fixed(data["action"], dof)
    quat = _fixed(data["observation.ee_quat"], 4)
    t = data["timestamp"].to_numpy()
    episodes = []
    for row in ep_meta.itertuples(index=False):
        s, e = int(row.dataset_from_index), int(row.dataset_to_index)
        episodes.append({
            "t": t[s:e].copy(), "q": q[s:e].copy(), "action": action[s:e].copy(),
            "ee_quat": quat[s:e].copy(), "task": str(row.tasks[0]),
        })
    return info, episodes
