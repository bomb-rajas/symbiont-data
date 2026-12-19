"""Raw teleop logs (CSV, JSON, MCAP) to the canonical episode dict {t, q, task, flags, source}.

Units are declared by the caller and never inferred. Output: t in seconds rebased to 0, q in radians (T, dof).
Schema problems (missing columns, non-numeric cells, ragged rows, bad units) raise TeleopSchemaError. Data-quality
problems (NaN or inf joints, non-increasing timestamps, samples outside joint limits) are kept and listed in flags,
so the forensics checks can still see them.
shortcut: the gripper is one of the joint columns and is converted with angle_unit; percent or mm gripper logs are not converted, upgrade with a gripper unit map.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from symbiont_data.registry import Embodiment

ANGLE_UNITS = {"rad": 1.0, "deg": math.pi / 180.0}
TIME_UNITS = {"s": 1.0, "ms": 1e-3, "ns": 1e-9}


class TeleopSchemaError(ValueError):
    """Schema problem in a raw teleop log. The message names the file and the column or row."""


def _scale(value, table: dict[str, float], kind: str) -> float:
    if value not in table:
        raise ValueError(f"{kind} must be one of {sorted(table)} (declared, not inferred); got {value!r}")
    return table[value]


def _floats(values, source: str, what: str) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError) as e:
        raise TeleopSchemaError(f"{source}: {what} must be numbers: {e}") from None


def build_episode(t_raw, joints: dict, embodiment: Embodiment, *, angle_unit: str, time_unit: str,
                  task: str, source: str, ignored: list[str] | tuple[str, ...] = ()) -> dict:
    """Validate parsed columns and convert to the canonical episode dict. Shared by all teleop readers."""
    sa = _scale(angle_unit, ANGLE_UNITS, "angle_unit")
    st = _scale(time_unit, TIME_UNITS, "time_unit")
    if not isinstance(task, str) or not task.strip():
        raise TeleopSchemaError(f"{source}: task must be a non-empty string")
    names = list(embodiment.joint_names)
    missing = [n for n in names if n not in joints]
    if missing:
        raise TeleopSchemaError(f"{source}: missing joint columns {missing}")

    t = _floats(t_raw, source, "timestamp") * st
    if len(t) < 2:
        raise TeleopSchemaError(f"{source}: need at least 2 samples, got {len(t)}")
    if not np.all(np.isfinite(t)):
        raise TeleopSchemaError(f"{source}: timestamp contains non-finite values")
    n = len(t)
    q = np.empty((n, len(names)))
    for k, name in enumerate(names):
        col = _floats(joints[name], source, f"column {name!r}")
        if len(col) != n:
            raise TeleopSchemaError(f"{source}: column {name!r} has {len(col)} samples, timestamp has {n}")
        q[:, k] = col * sa

    flags = []
    if angle_unit != "rad":
        flags.append(f"angle_unit={angle_unit}->rad")
    if time_unit != "s":
        flags.append(f"time_unit={time_unit}->s")
    if t[0] != 0.0:
        flags.append(f"t0_offset={t[0]:.6f}s")
        t = t - t[0]
    dt_bad = int((np.diff(t) <= 0).sum())
    if dt_bad:
        flags.append(f"nonmonotonic_dt={dt_bad}")
    lo = np.array([lo for lo, _ in embodiment.joint_limits])
    hi = np.array([hi for _, hi in embodiment.joint_limits])
    for k, name in enumerate(names):
        nf = int((~np.isfinite(q[:, k])).sum())
        if nf:
            flags.append(f"nonfinite={name}:{nf}")
        over = int(((q[:, k] < lo[k]) | (q[:, k] > hi[k])).sum())
        if over:
            flags.append(f"out_of_limit={name}:{over}")
    if ignored:
        flags.append("ignored_columns=" + ",".join(ignored))
    return {"t": t, "q": q, "task": task, "flags": flags, "source": source}


def load_teleop_csv(path, embodiment: Embodiment, *, angle_unit: str, time_unit: str, task: str) -> dict:
    path = Path(path)
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader, [])]
        rows = list(reader)
    if "timestamp" not in header:
        raise TeleopSchemaError(f"{path}: missing 'timestamp' column; header is {header}")
    for i, row in enumerate(rows):
        if len(row) != len(header):
            raise TeleopSchemaError(f"{path}: data row {i + 1} has {len(row)} cells, header has {len(header)}")
    idx = {h: i for i, h in enumerate(header)}

    def column(name: str) -> list[float]:
        out = []
        for i, row in enumerate(rows):
            cell = row[idx[name]]
            try:
                out.append(float(cell))
            except ValueError:
                raise TeleopSchemaError(
                    f"{path}: data row {i + 1}, column {name!r}: {cell!r} is not a number") from None
        return out

    names = set(embodiment.joint_names)
    joints = {n: column(n) for n in embodiment.joint_names if n in idx}
    ignored = [h for h in header if h != "timestamp" and h not in names]
    return build_episode(column("timestamp"), joints, embodiment, angle_unit=angle_unit, time_unit=time_unit,
                         task=task, source=str(path), ignored=ignored)


def load_teleop_json(path, embodiment: Embodiment) -> dict:
    """JSON object with keys task, angle_unit, time_unit, timestamp (list), joints ({name: list}). All required."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise TeleopSchemaError(f"{path}: invalid JSON: {e}") from None
    if not isinstance(doc, dict):
        raise TeleopSchemaError(f"{path}: top level must be an object")
    for key in ("task", "angle_unit", "time_unit", "timestamp", "joints"):
        if key not in doc:
            raise TeleopSchemaError(f"{path}: missing key {key!r}")
    if not isinstance(doc["joints"], dict):
        raise TeleopSchemaError(f"{path}: 'joints' must be an object of {{name: list}}")
    ignored = sorted(set(doc["joints"]) - set(embodiment.joint_names))
    joints = {k: v for k, v in doc["joints"].items() if k in embodiment.joint_names}
    return build_episode(doc["timestamp"], joints, embodiment, angle_unit=doc["angle_unit"],
                         time_unit=doc["time_unit"], task=doc["task"], source=str(path), ignored=ignored)


def load_teleop_mcap(path, topic: str, embodiment: Embodiment, *, angle_unit: str, task: str) -> dict:
    """One topic of JSON messages; payload is {joint_name: value}. Time is MCAP log_time, always nanoseconds."""
    try:
        from mcap.reader import make_reader
    except ImportError as e:
        raise ImportError("MCAP reading needs the optional extra: pip install 'symbiont-data[teleop]'") from e
    path = Path(path)
    stamps: list[int] = []
    cols: dict[str, list[float]] = {}
    with path.open("rb") as f:
        for _schema, channel, message in make_reader(f).iter_messages(topics=[topic]):
            if channel.message_encoding != "json":
                raise TeleopSchemaError(
                    f"{path}: topic {topic!r} has message_encoding {channel.message_encoding!r}; only 'json' is supported")
            stamps.append(message.log_time)
            for k, v in json.loads(message.data).items():
                cols.setdefault(k, []).append(v)
    if not stamps:
        raise TeleopSchemaError(f"{path}: no messages on topic {topic!r}")
    names = set(embodiment.joint_names)
    ignored = sorted(set(cols) - names)
    joints = {k: v for k, v in cols.items() if k in names}
    return build_episode(stamps, joints, embodiment, angle_unit=angle_unit, time_unit="ns", task=task,
                         source=f"{path}[{topic}]", ignored=ignored)
