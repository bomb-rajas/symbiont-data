"""Typed, immutable embodiment registry.

Joint limits below are NOMINAL approximations, not calibrated values.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SEMVER = r"^\d+\.\d+\.\d+$"


class Embodiment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    version: str = Field(pattern=SEMVER)
    dof: int = Field(gt=0)
    joint_names: tuple[str, ...]
    joint_limits: tuple[tuple[float, float], ...]  # (lo, hi) in radians
    quat_convention: Literal["wxyz", "xyzw"]
    control_hz: float = Field(gt=0)
    action_space: Literal["joint_position", "ee_delta"]
    cameras: tuple[str, ...] = ()
    base_frame: str = "base_link"  # ROS REP-103 naming
    units: dict[str, str] = Field(default_factory=lambda: {"angle": "rad", "length": "m", "time": "s"})
    provenance: str

    @model_validator(mode="after")
    def _check_shapes(self):
        if len(self.joint_names) != self.dof or len(self.joint_limits) != self.dof:
            raise ValueError(f"{self.id}: dof={self.dof} but joint_names/joint_limits lengths differ")
        if any(lo >= hi for lo, hi in self.joint_limits):
            raise ValueError(f"{self.id}: every joint limit must satisfy lo < hi")
        return self

    def fingerprint(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


_SO101 = Embodiment(
    id="so101_6dof",
    version="1.0.0",
    dof=6,
    joint_names=("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
    joint_limits=((-1.92, 1.92), (-1.75, 1.75), (-1.69, 1.69), (-1.66, 1.66), (-2.74, 2.84), (0.0, 1.75)),
    quat_convention="wxyz",
    control_hz=30.0,
    action_space="joint_position",
    cameras=("wrist", "front"),
    provenance="SO-101 arm: 5 joints + gripper. Limits are nominal, not calibrated.",
)

_FRANKA = Embodiment(
    id="franka_panda_7dof",
    version="1.0.0",
    dof=7,
    joint_names=tuple(f"panda_joint{i}" for i in range(1, 8)),
    joint_limits=(
        (-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698),
        (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973),
    ),
    quat_convention="xyzw",
    control_hz=50.0,
    action_space="joint_position",
    cameras=("wrist",),
    provenance="Franka Panda 7-DoF. Limits are nominal datasheet-style values; control rate is a recording setting.",
)

_ALOHA = Embodiment(
    id="aloha_bimanual_14dof",
    version="0.1.0",
    dof=14,
    joint_names=tuple(
        f"{side}_{name}"
        for side in ("left", "right")
        for name in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
    ),
    joint_limits=((-3.14, 3.14),) * 14,
    quat_convention="xyzw",
    control_hz=50.0,
    action_space="joint_position",
    cameras=("top", "left_wrist", "right_wrist"),
    provenance="STUB: names and limits are placeholders; no real data validated.",
)

_UR5E = Embodiment(
    id="ur5e_6dof",
    version="1.0.0",
    dof=6,
    joint_names=(
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    ),
    joint_limits=((-2 * math.pi, 2 * math.pi),) * 6,
    quat_convention="xyzw",
    control_hz=500.0,
    action_space="joint_position",
    cameras=("wrist",),
    provenance="UR5e 6-DoF arm. Joint limits are nominal (+-2 pi, controller default), not checked against a datasheet; control rate is a recording setting.",
)

REGISTRY: dict[str, Embodiment] = {e.id: e for e in (_SO101, _FRANKA, _ALOHA, _UR5E)}


def get(embodiment_id: str) -> Embodiment:
    try:
        return REGISTRY[embodiment_id]
    except KeyError:
        raise KeyError(f"unknown embodiment {embodiment_id!r}; known: {sorted(REGISTRY)}") from None
