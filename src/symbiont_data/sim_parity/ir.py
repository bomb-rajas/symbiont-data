"""Format-neutral robot model: links with inertial properties, joints forming a tree. SI units, radians."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

JointType = Literal["revolute", "prismatic", "fixed"]


@dataclass
class Link:
    name: str
    mass: float
    com: np.ndarray  # (3,) metres, link frame
    inertia: np.ndarray  # (3, 3) kg m^2 about the COM, link frame


@dataclass
class Joint:
    name: str
    type: JointType
    parent: str
    child: str
    origin_xyz: np.ndarray  # (3,) parent-link frame -> joint frame
    origin_rpy: np.ndarray  # (3,) extrinsic x-y-z roll/pitch/yaw, as URDF
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    lower: float | None = None  # rad (revolute) or m (prismatic)
    upper: float | None = None
    effort: float | None = None  # not representable in MJCF or USD: None there
    velocity: float | None = None  # not representable in MJCF or USD: None there


@dataclass
class RobotModelIR:
    name: str
    links: list[Link]
    joints: list[Joint]

    def link(self, name: str) -> Link:
        return next(l for l in self.links if l.name == name)

    def root(self) -> str:
        children = {j.child for j in self.joints}
        roots = [l.name for l in self.links if l.name not in children]
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        return roots[0]

    def total_mass(self) -> float:
        return float(sum(l.mass for l in self.links))
