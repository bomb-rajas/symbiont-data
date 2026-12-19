"""Deterministic USDA emitter and parser for a minimal UsdPhysics articulation: Xform links with PhysicsMassAPI,
Physics{Revolute,Prismatic,Fixed}Joint prims. No pxr dependency.
shortcut: no pxr, own parser handles only the subset we emit; upgrade: usd-core
Conventions: joint limits are degrees for revolute (USD), metres for prismatic; localRot is quatf (w, x, y, z);
physics:axis is a token X|Y|Z, so only positive principal axes are representable."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.ir import Joint, Link, RobotModelIR

_JOINT_PRIMS = {"PhysicsRevoluteJoint": "revolute", "PhysicsPrismaticJoint": "prismatic", "PhysicsFixedJoint": "fixed"}
_TYPE_PRIMS = {v: k for k, v in _JOINT_PRIMS.items()}
_AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
_DEF = re.compile(r'^def (\w+) "([^"]+)"')
_ATTR = re.compile(r"^(rel|point3f|quatf|float3|float|token)\s+(physics:\w+)\s*=\s*(.+)$")


def _f(x) -> str:
    return f"{float(x):.17g}"


def _tuple(vals) -> str:
    return "(" + ", ".join(_f(v) for v in vals) + ")"


def _quat(rpy) -> list[float]:
    return list(Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True))


def _principal(I) -> tuple[np.ndarray, list[float]]:
    """Principal moments and the orientation (w, x, y, z) of the principal frame, det forced to +1."""
    vals, vecs = np.linalg.eigh(np.asarray(I, float))
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] = -vecs[:, 0]
    return vals, list(Rotation.from_matrix(vecs).as_quat(scalar_first=True))


def _axis_token(axis) -> str:
    a = np.asarray(axis, float)
    for tok, unit in _AXES.items():
        if np.allclose(a, unit, atol=1e-12):
            return tok
    raise ValueError(f"USD physics:axis is a token X|Y|Z; axis {a.tolist()} is not a positive principal axis")


def write_usda(ir: RobotModelIR) -> str:
    out = ['#usda 1.0', '(', f'    defaultPrim = "{ir.name}"', '    upAxis = "Z"', '    metersPerUnit = 1', ')', '',
           f'def Xform "{ir.name}"', '{']
    for l in ir.links:
        vals, quat = _principal(l.inertia)
        out += [f'    def Xform "{l.name}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])', '    {',
                f'        float physics:mass = {_f(l.mass)}',
                f'        point3f physics:centerOfMass = {_tuple(l.com)}',
                f'        float3 physics:diagonalInertia = {_tuple(vals)}',
                f'        quatf physics:principalAxes = {_tuple(quat)}', '    }']
    for j in ir.joints:
        out += [f'    def {_TYPE_PRIMS[j.type]} "{j.name}"', '    {',
                f'        rel physics:body0 = </{ir.name}/{j.parent}>',
                f'        rel physics:body1 = </{ir.name}/{j.child}>',
                f'        point3f physics:localPos0 = {_tuple(j.origin_xyz)}',
                f'        quatf physics:localRot0 = {_tuple(_quat(j.origin_rpy))}',
                '        point3f physics:localPos1 = (0, 0, 0)',
                '        quatf physics:localRot1 = (1, 0, 0, 0)']
        if j.type != "fixed":
            out.append(f'        token physics:axis = "{_axis_token(j.axis)}"')
        if j.type == "revolute":
            if j.lower is not None:
                out += [f'        float physics:lowerLimit = {_f(np.degrees(j.lower))}',
                        f'        float physics:upperLimit = {_f(np.degrees(j.upper))}']
        elif j.type == "prismatic" and j.lower is not None:
            out += [f'        float physics:lowerLimit = {_f(j.lower)}', f'        float physics:upperLimit = {_f(j.upper)}']
        out.append('    }')
    out += ['}', '']
    return "\n".join(out)


def _parse_value(v: str):
    v = v.strip()
    if v.startswith("("):
        return [float(x) for x in v.strip("()").split(",")]
    if v.startswith("<"):
        return v.strip("<>").split("/")[-1]
    if v.startswith('"'):
        return v.strip('"')
    return float(v)


def read_usda(src) -> RobotModelIR:
    text = src if isinstance(src, str) and src.lstrip().startswith("#usda") else Path(src).read_text()
    stack: list[tuple[str, str, dict]] = []
    prims = []
    for raw in text.splitlines():
        line = raw.strip()
        m = _DEF.match(line)
        if m:
            stack.append((m.group(1), m.group(2), {}))
            prims.append(stack[-1])
            continue
        if line == "}" and stack:
            stack.pop()
            continue
        a = _ATTR.match(line)
        if a and stack:
            stack[-1][2][a.group(2)] = _parse_value(a.group(3))
    robot_name = prims[0][1]
    links = []
    for _, name, at in (p for p in prims[1:] if p[0] == "Xform" and "physics:mass" in p[2]):
        vals = np.array(at["physics:diagonalInertia"], float)
        w, x, y, z = at["physics:principalAxes"]
        R = Rotation.from_quat([x, y, z, w]).as_matrix()
        links.append(Link(name, float(at["physics:mass"]), np.array(at["physics:centerOfMass"], float),
                          R @ np.diag(vals) @ R.T))
    joints = []
    for kind, name, at in prims[1:]:
        if kind not in _JOINT_PRIMS:
            continue
        if at.get("physics:localRot1", [1, 0, 0, 0]) != [1, 0, 0, 0] or at.get("physics:localPos1", [0, 0, 0]) != [0, 0, 0]:
            raise ValueError(f"joint {name!r}: localPos1/localRot1 must be identity in this subset")
        jtype = _JOINT_PRIMS[kind]
        w, x, y, z = at["physics:localRot0"]
        rpy = Rotation.from_quat([x, y, z, w]).as_euler("xyz")
        axis = np.array(_AXES[at["physics:axis"]], float) if jtype != "fixed" else np.array([0.0, 0.0, 1.0])
        lo = up = None
        if "physics:lowerLimit" in at:
            scale = np.pi / 180.0 if jtype == "revolute" else 1.0
            lo, up = at["physics:lowerLimit"] * scale, at["physics:upperLimit"] * scale
        joints.append(Joint(name, jtype, at["physics:body0"], at["physics:body1"], np.array(at["physics:localPos0"], float),
                            rpy, axis, lo, up))
    return RobotModelIR(robot_name, links, joints)
