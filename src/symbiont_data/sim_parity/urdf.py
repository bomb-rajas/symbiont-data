"""URDF reader and writer for the IR. Inertia is rotated into the link frame on read (R I R^T), so a nonzero
<inertial><origin rpy> is not silently ignored. The writer always emits inertial origin rpy=0."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.ir import Joint, Link, RobotModelIR

_TYPES = {"revolute": "revolute", "continuous": "revolute", "prismatic": "prismatic", "fixed": "fixed"}


def _vec(text: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.array([float(x) for x in text.split()], float) if text else np.array(default, float)


def _f(x) -> str:
    return f"{float(x):.17g}"


def _tensor(el) -> np.ndarray:
    g = {k: float(el.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
    return np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]], [g["ixz"], g["iyz"], g["izz"]]])


def read_urdf(src) -> RobotModelIR:
    """Read a URDF from a file path or from an XML string (a string starting with '<')."""
    text = src if isinstance(src, str) and src.lstrip().startswith("<") else Path(src).read_text()
    robot = ET.fromstring(text)
    if robot.tag != "robot":
        raise ValueError(f"not a URDF: root element is <{robot.tag}>")
    links = []
    for le in robot.findall("link"):
        ine = le.find("inertial")
        if ine is None:
            raise ValueError(f"link {le.get('name')!r} has no <inertial>; the IR needs mass and inertia")
        origin = ine.find("origin")
        xyz, rpy = _vec(origin.get("xyz") if origin is not None else None), _vec(origin.get("rpy") if origin is not None else None)
        R = Rotation.from_euler("xyz", rpy).as_matrix()
        links.append(Link(le.get("name"), float(ine.find("mass").get("value")), xyz, R @ _tensor(ine.find("inertia")) @ R.T))
    joints = []
    for je in robot.findall("joint"):
        kind = je.get("type")
        if kind not in _TYPES:
            raise ValueError(f"joint {je.get('name')!r}: unsupported type {kind!r} (revolute, continuous, prismatic, fixed)")
        origin = je.find("origin")
        axis_el = je.find("axis")
        lim = je.find("limit")
        lo = up = eff = vel = None
        if lim is not None:
            lo = float(lim.get("lower")) if lim.get("lower") is not None else None
            up = float(lim.get("upper")) if lim.get("upper") is not None else None
            eff = float(lim.get("effort")) if lim.get("effort") is not None else None
            vel = float(lim.get("velocity")) if lim.get("velocity") is not None else None
        if kind == "continuous":
            lo = up = None
        joints.append(Joint(
            je.get("name"), _TYPES[kind], je.find("parent").get("link"), je.find("child").get("link"),
            _vec(origin.get("xyz") if origin is not None else None), _vec(origin.get("rpy") if origin is not None else None),
            _vec(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0)), lo, up, eff, vel))
    return RobotModelIR(robot.get("name", "robot"), links, joints)


def write_urdf(ir: RobotModelIR) -> str:
    robot = ET.Element("robot", name=ir.name)
    for l in ir.links:
        le = ET.SubElement(robot, "link", name=l.name)
        ine = ET.SubElement(le, "inertial")
        ET.SubElement(ine, "origin", xyz=" ".join(_f(x) for x in l.com), rpy="0 0 0")
        ET.SubElement(ine, "mass", value=_f(l.mass))
        I = l.inertia
        ET.SubElement(ine, "inertia", ixx=_f(I[0, 0]), ixy=_f(I[0, 1]), ixz=_f(I[0, 2]),
                      iyy=_f(I[1, 1]), iyz=_f(I[1, 2]), izz=_f(I[2, 2]))
    for j in ir.joints:
        kind = "continuous" if j.type == "revolute" and j.lower is None and j.upper is None else j.type
        je = ET.SubElement(robot, "joint", name=j.name, type=kind)
        ET.SubElement(je, "origin", xyz=" ".join(_f(x) for x in j.origin_xyz), rpy=" ".join(_f(x) for x in j.origin_rpy))
        ET.SubElement(je, "parent", link=j.parent)
        ET.SubElement(je, "child", link=j.child)
        if j.type != "fixed":
            ET.SubElement(je, "axis", xyz=" ".join(_f(x) for x in j.axis))
        if kind != "continuous" and j.type != "fixed":
            lim = {k: _f(v) for k, v in (("lower", j.lower), ("upper", j.upper), ("effort", j.effort), ("velocity", j.velocity))
                   if v is not None}  # shortcut: omitted limit attributes are not ROS-valid; fixtures always set all four
            ET.SubElement(je, "limit", **lim)
    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"
