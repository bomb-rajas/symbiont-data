"""MJCF reader and writer (MuJoCo XML) for the IR. Angles are radians (<compiler angle="radian"/>), orientations are
quaternions in MuJoCo's wxyz order, inertia is fullinertia = ixx iyy izz ixy ixz iyz in the body frame.
A fixed joint has no <joint> element in MJCF, so the reader names it "" (the name is not representable)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.ir import Joint, Link, RobotModelIR

_HINGE_TO_TYPE = {"hinge": "revolute", "slide": "prismatic"}


def _f(x) -> str:
    return f"{float(x):.17g}"


def _vec(text: str | None, default) -> np.ndarray:
    return np.array([float(x) for x in text.split()], float) if text else np.array(default, float)


def _quat_to_rot(q_wxyz) -> np.ndarray:
    return Rotation.from_quat(q_wxyz, scalar_first=True).as_matrix()


def _inertia(inertial) -> np.ndarray:
    if inertial.get("fullinertia") is not None:
        if inertial.get("quat") is not None or inertial.get("diaginertia") is not None:
            raise ValueError("fullinertia with quat/diaginertia is not supported")
        ixx, iyy, izz, ixy, ixz, iyz = (float(x) for x in inertial.get("fullinertia").split())
        return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
    if inertial.get("diaginertia") is None:
        raise ValueError("inertial needs fullinertia or diaginertia")
    R = _quat_to_rot(_vec(inertial.get("quat"), (1, 0, 0, 0))) if inertial.get("quat") else np.eye(3)
    return R @ np.diag(_vec(inertial.get("diaginertia"), (0, 0, 0))) @ R.T


def read_mjcf(src) -> RobotModelIR:
    """Read an MJCF from a file path or from an XML string (a string starting with '<')."""
    text = src if isinstance(src, str) and src.lstrip().startswith("<") else Path(src).read_text()
    root = ET.fromstring(text)
    comp = root.find("compiler")
    angle = comp.get("angle", "degree") if comp is not None else "degree"  # MuJoCo's default is degree
    if angle not in ("degree", "radian"):
        raise ValueError(f"compiler angle {angle!r} not supported")
    deg = np.pi / 180.0 if angle == "degree" else 1.0
    tops = root.find("worldbody").findall("body")
    if len(tops) != 1:
        raise ValueError(f"expected one root body under worldbody, found {len(tops)}")
    links, joints = [], []

    def walk(body, parent: str | None) -> None:
        name = body.get("name")
        pos = _vec(body.get("pos"), (0, 0, 0))
        quat = _vec(body.get("quat"), (1, 0, 0, 0))
        if body.get("euler") is not None or body.get("axisangle") is not None or body.get("xyaxes") is not None:
            raise ValueError(f"body {name!r}: only quat orientation is supported (euler semantics are not mapped)")
        ine = body.find("inertial")
        if ine is None:
            raise ValueError(f"body {name!r} has no <inertial>")
        links.append(Link(name, float(ine.get("mass")), _vec(ine.get("pos"), (0, 0, 0)), _inertia(ine)))
        jels = body.findall("joint")
        if len(jels) > 1:
            raise ValueError(f"body {name!r}: more than one joint is not supported")
        if jels and parent is None:
            raise ValueError(f"body {name!r}: a joint on the root body is not supported (it would be dropped)")
        if parent is not None:
            if jels:
                je = jels[0]
                if np.any(_vec(je.get("pos"), (0, 0, 0)) != 0):
                    raise ValueError(f"joint {je.get('name')!r}: nonzero joint pos is not representable in the IR")
                jtype = _HINGE_TO_TYPE.get(je.get("type", "hinge"))
                if jtype is None:
                    raise ValueError(f"joint {je.get('name')!r}: unsupported type {je.get('type')!r}")
                lo = up = None
                if je.get("limited") == "false":
                    if je.get("range") is not None:
                        raise ValueError(f"joint {je.get('name')!r}: limited=\"false\" with a range; the range would be ignored")
                elif je.get("range") is not None:
                    lo, up = (float(x) for x in je.get("range").split())
                    scale = deg if jtype == "revolute" else 1.0
                    lo, up = lo * scale, up * scale
                joints.append(Joint(je.get("name"), jtype, parent, name, pos, _rpy(quat), _vec(je.get("axis"), (0, 0, 1)), lo, up))
            else:
                joints.append(Joint("", "fixed", parent, name, pos, _rpy(quat)))
        for child in body.findall("body"):
            walk(child, name)

    walk(tops[0], None)
    return RobotModelIR(root.get("model", "mjcf"), links, joints)


def _rpy(quat_wxyz) -> np.ndarray:
    return Rotation.from_quat(quat_wxyz, scalar_first=True).as_euler("xyz")


def write_mjcf(ir: RobotModelIR) -> str:
    root = ET.Element("mujoco", model=ir.name)
    ET.SubElement(root, "compiler", angle="radian")
    wb = ET.SubElement(root, "worldbody")
    by_child = {j.child: j for j in ir.joints}

    def emit(parent_el, link: Link) -> None:
        attrs = {"name": link.name}
        j = by_child.get(link.name)
        if j is not None:
            q = Rotation.from_euler("xyz", j.origin_rpy).as_quat(scalar_first=True)
            attrs.update(pos=" ".join(_f(x) for x in j.origin_xyz), quat=" ".join(_f(x) for x in q))
        be = ET.SubElement(parent_el, "body", **attrs)
        if j is not None and j.type != "fixed":
            ja = {"name": j.name, "type": "hinge" if j.type == "revolute" else "slide",
                  "axis": " ".join(_f(x) for x in j.axis)}
            if (j.lower is None) != (j.upper is None):
                raise ValueError(f"joint {j.name!r}: MJCF range needs both lower and upper")
            if j.lower is not None:
                ja.update(limited="true", range=f"{_f(j.lower)} {_f(j.upper)}")
            ET.SubElement(be, "joint", **ja)
        I = link.inertia
        ET.SubElement(be, "inertial", pos=" ".join(_f(x) for x in link.com), mass=_f(link.mass),
                      fullinertia=" ".join(_f(x) for x in (I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])))
        for c in ir.joints:
            if c.parent == link.name:
                emit(be, ir.link(c.child))

    emit(wb, ir.link(ir.root()))
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
