"""LeRobotDataset v3.0 layout writer/reader. Videos are not written (no videos/ dir)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from symbiont_data.registry import Embodiment

CODEBASE_VERSION = "v3.0"
CHUNK_SIZE = 1000


def _stats(a: np.ndarray) -> dict:
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(), "std": a.std(0).tolist()}


def _fixed(col, width: int) -> np.ndarray:
    return col.combine_chunks().flatten().to_numpy().reshape(-1, width)


def write_v3(root, episodes: list[dict], embodiment: Embodiment) -> None:
    root = Path(root)
    for sub in ("meta/episodes/chunk-000", "data/chunk-000"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    tasks = list(dict.fromkeys(ep["task"] for ep in episodes))
    dof = embodiment.dof

    ep_rows, cursor = [], 0
    for e, ep in enumerate(episodes):
        n = len(ep["t"])
        ep_rows.append({
            "episode_index": e, "data/chunk_index": 0, "data/file_index": 0,
            "dataset_from_index": cursor, "dataset_to_index": cursor + n,
            "length": n, "tasks": [ep["task"]],
        })
        cursor += n

    q = np.concatenate([ep["q"] for ep in episodes])
    quat = np.concatenate([ep["ee_quat"] for ep in episodes])
    t = np.concatenate([ep["t"] for ep in episodes])
    frame = np.concatenate([np.arange(len(ep["t"])) for ep in episodes])
    ep_idx = np.concatenate([np.full(len(ep["t"]), e) for e, ep in enumerate(episodes)])
    task_idx = np.concatenate([np.full(len(ep["t"]), tasks.index(ep["task"])) for ep in episodes])

    table = pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(q.ravel()), dof),
        "observation.ee_quat": pa.FixedSizeListArray.from_arrays(pa.array(quat.ravel()), 4),
        "timestamp": pa.array(t),
        "frame_index": pa.array(frame, pa.int64()),
        "episode_index": pa.array(ep_idx, pa.int64()),
        "index": pa.array(np.arange(cursor), pa.int64()),
        "task_index": pa.array(task_idx, pa.int64()),
    })
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")
    pd.DataFrame(ep_rows).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(
        root / "meta/tasks.parquet"
    )

    names_quat = ["x", "y", "z", "w"] if embodiment.quat_convention == "xyzw" else ["w", "x", "y", "z"]
    stats = {"observation.state": _stats(q), "observation.ee_quat": _stats(quat), "timestamp": _stats(t[:, None])}
    info = {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": embodiment.id,
        "total_episodes": len(episodes),
        "total_frames": cursor,
        "total_tasks": len(tasks),
        "fps": embodiment.control_hz,
        "chunks_size": CHUNK_SIZE,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": None,
        "features": {
            "observation.state": {"dtype": "float64", "shape": [dof], "names": list(embodiment.joint_names)},
            "observation.ee_quat": {"dtype": "float64", "shape": [4], "names": names_quat},
            "timestamp": {"dtype": "float64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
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
    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    q = _fixed(data["observation.state"], dof)
    quat = _fixed(data["observation.ee_quat"], 4)
    t = data["timestamp"].to_numpy()
    episodes = []
    for row in ep_meta.itertuples(index=False):
        s, e = int(row.dataset_from_index), int(row.dataset_to_index)
        episodes.append({
            "t": t[s:e].copy(), "q": q[s:e].copy(), "ee_quat": quat[s:e].copy(), "task": str(row.tasks[0]),
        })
    return info, episodes
