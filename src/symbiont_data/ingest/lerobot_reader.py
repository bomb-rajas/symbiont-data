"""Reader for real LeRobot v3.0 datasets: list-typed columns, optional ee_quat, boundaries from meta/episodes.

Episodes are returned as the same plain dicts as read_v3 (keys t, q, action, task; ee_quat only when the column exists).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from symbiont_data.ingest.lerobot_v3 import CODEBASE_VERSION


def _matrix(col, width: int, name: str) -> np.ndarray:
    arr = col.combine_chunks()
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False)
    if not np.all(lens == width):
        raise ValueError(f"column {name!r}: every row must have {width} values, got lengths {sorted(set(lens.tolist()))}")
    return arr.flatten().to_numpy().reshape(-1, width)


def joint_names(info: dict) -> list[str] | None:
    """observation.state names: a list (svla) or {"motors": [...]} (koch, aloha, pusht, xarm); None if absent."""
    names = info["features"]["observation.state"].get("names")
    if isinstance(names, dict):
        names = names.get("motors")
    return list(names) if isinstance(names, list) else None


def read_meta(root) -> tuple[dict, pd.DataFrame]:
    """info.json (version-checked) and the episode table from meta/episodes, sorted by episode_index."""
    root = Path(root)
    info_path = root / "meta/info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"{info_path} not found; expected a LeRobot dataset root with meta/info.json")
    info = json.loads(info_path.read_text())
    if info.get("codebase_version") != CODEBASE_VERSION:
        raise ValueError(
            f"{root}: codebase_version is {info.get('codebase_version')!r}; this reader supports {CODEBASE_VERSION!r} only"
        )
    ep_files = sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet"))
    if not ep_files:
        raise FileNotFoundError(f"{root}: no meta/episodes/chunk-*/file-*.parquet episode metadata")
    meta = pd.concat([pd.read_parquet(p) for p in ep_files], ignore_index=True).sort_values("episode_index")
    if len(meta) != info["total_episodes"]:
        raise ValueError(f"{root}: meta/episodes has {len(meta)} rows, info.json says {info['total_episodes']}")
    return info, meta


def read_lerobot_v3(root) -> list[dict]:
    root = Path(root)
    info, meta = read_meta(root)

    tables = []
    for c, f in sorted({(int(c), int(f)) for c, f in zip(meta["data/chunk_index"], meta["data/file_index"])}):
        p = root / info["data_path"].format(chunk_index=c, file_index=f)
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing (referenced by meta/episodes)")
        tables.append(pq.read_table(p))
    data = pa.concat_tables(tables)

    dof = int(info["features"]["observation.state"]["shape"][0])  # len(names) is 1 for {"motors": [...]} names
    names = joint_names(info)
    if names is not None and len(names) != dof:
        raise ValueError(f"{root}: observation.state has {len(names)} names but shape says {dof}")
    # boundaries are global `index` ranges; sort once so each episode is a contiguous slice
    gidx = data["index"].to_numpy()
    order = np.argsort(gidx, kind="stable")
    data = data.take(pa.array(order))
    gidx = gidx[order]
    ep_col = data["episode_index"].to_numpy()
    frame_col = data["frame_index"].to_numpy()
    t = data["timestamp"].to_numpy().astype(np.float64)
    q = _matrix(data["observation.state"], dof, "observation.state")
    action = _matrix(data["action"], dof, "action")
    quat = _matrix(data["observation.ee_quat"], 4, "observation.ee_quat") if "observation.ee_quat" in data.column_names else None

    episodes = []
    for row in meta.itertuples(index=False):
        s, e = int(row.dataset_from_index), int(row.dataset_to_index)
        lo, hi = np.searchsorted(gidx, s), np.searchsorted(gidx, e)
        if hi - lo != int(row.length) or e - s != int(row.length):
            raise ValueError(f"episode {row.episode_index}: boundaries [{s},{e}) hold {hi - lo} rows, meta length {row.length}")
        if not np.all(ep_col[lo:hi] == row.episode_index):
            raise ValueError(f"episode {row.episode_index}: episode_index column disagrees with meta/episodes")
        if not np.array_equal(frame_col[lo:hi], np.arange(hi - lo)):
            raise ValueError(f"episode {row.episode_index}: frame_index does not restart at 0 or is not contiguous")
        ep = {"t": t[lo:hi], "q": q[lo:hi], "action": action[lo:hi], "task": str(row.tasks[0])}
        if quat is not None:
            ep["ee_quat"] = quat[lo:hi]
        episodes.append(ep)
    return episodes
