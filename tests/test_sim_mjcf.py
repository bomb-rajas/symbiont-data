import copy
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sim_parity_fixture import arm6, assert_same_model
from symbiont_data.sim_parity.audit import audit_parity
from symbiont_data.sim_parity.fk import link_poses
from symbiont_data.sim_parity.mjcf import read_mjcf, write_mjcf
from symbiont_data.sim_parity.urdf import write_urdf, read_urdf


def _body(name, joint=""):
    return f'<mujoco><worldbody><body name="{name}">{joint}<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></worldbody></mujoco>'


def test_mjcf_roundtrip_equal():
    a = arm6()
    expected = copy.deepcopy(a)
    for j in expected.joints:  # MJCF cannot carry effort or velocity limits, nor a fixed joint's name
        j.effort = j.velocity = None
        j.name = "" if j.type == "fixed" else j.name
    back = read_mjcf(write_mjcf(a))
    assert_same_model(expected, back)
    assert audit_parity(a, back, n_samples=50)["pass"]


def test_fullinertia_order_is_ixx_iyy_izz_ixy_ixz_iyz():
    xml = ('<mujoco><worldbody><body name="b"><inertial pos="0 0 0" mass="2" '
           'fullinertia="2 3 4 0.1 0.2 0.3"/></body></worldbody></mujoco>')
    I = read_mjcf(xml).links[0].inertia
    assert np.allclose(I, [[2, 0.1, 0.2], [0.1, 3, 0.3], [0.2, 0.3, 4]])


def test_quat_is_wxyz_and_matches_urdf_rpy():
    # MuJoCo quat "w x y z" = (cos 45, 0, 0, sin 45): a 90 degree turn about z, so +x maps to +y
    xml = ('<mujoco><compiler angle="radian"/><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b" quat="0.70710678118654752 0 0 0.70710678118654752"><inertial pos="0 0 0" mass="1" '
           'fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    ir = read_mjcf(xml)
    assert np.allclose(link_poses(ir, {})["b"][:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_default_compiler_angle_is_degree():
    xml = ('<mujoco><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b"><joint name="j" type="hinge" axis="0 0 1" range="-90 90"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    j = read_mjcf(xml).joints[0]
    assert j.lower == pytest.approx(-math.pi / 2) and j.upper == pytest.approx(math.pi / 2)


def test_radian_compiler_keeps_range():
    xml = ('<mujoco><compiler angle="radian"/><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b"><joint name="j" type="hinge" range="-1 1"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    j = read_mjcf(xml).joints[0]
    assert (j.lower, j.upper) == (-1.0, 1.0)


def test_fixed_joint_has_no_name_in_mjcf():
    a = arm6()
    back = read_mjcf(write_mjcf(a))
    fixed = [j for j in back.joints if j.type == "fixed"]
    assert len(fixed) == 1 and fixed[0].name == "" and fixed[0].child == "flange"


def test_euler_orientation_is_refused():
    xml = ('<mujoco><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b" euler="0 0 90"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body>'
           '</body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="only quat"):
        read_mjcf(xml)


def test_partial_range_is_refused_on_write():
    ir = arm6()
    ir.joints[0].upper = None
    with pytest.raises(ValueError, match="needs both lower and upper"):
        write_mjcf(ir)


def test_written_mjcf_is_valid_xml_with_radian_compiler():
    root = ET.fromstring(write_mjcf(arm6()))
    assert root.find("compiler").get("angle") == "radian"
    assert len(root.findall(".//joint")) == 6


def test_urdf_mjcf_urdf_keeps_rotation_of_origin():
    a = arm6()
    back = read_urdf(write_urdf(read_mjcf(write_mjcf(a))))
    for ja, jb in zip(a.joints, back.joints):
        Ra = Rotation.from_euler("xyz", ja.origin_rpy).as_matrix()
        Rb = Rotation.from_euler("xyz", jb.origin_rpy).as_matrix()
        assert np.allclose(Ra, Rb, atol=1e-12)


def test_nonzero_joint_pos_is_refused_not_dropped():
    xml = ('<mujoco><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b"><joint name="j" type="hinge" pos="0 0 0.1" axis="0 0 1"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="joint pos"):
        read_mjcf(xml)


def test_joint_on_root_body_is_refused_not_dropped():
    xml = ('<mujoco><worldbody><body name="a"><joint name="j" type="hinge"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="root body"):
        read_mjcf(xml)


def test_limited_false_without_range_is_unlimited():
    xml = ('<mujoco><compiler angle="radian"/><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b"><joint name="j" type="hinge" limited="false"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    j = read_mjcf(xml).joints[0]
    assert (j.lower, j.upper) == (None, None)


def test_limited_false_with_range_is_refused_not_dropped():
    xml = ('<mujoco><compiler angle="radian"/><worldbody><body name="a"><inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/>'
           '<body name="b"><joint name="j" type="hinge" limited="false" range="-1 1"/>'
           '<inertial pos="0 0 0" mass="1" fullinertia="1 1 1 0 0 0"/></body></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="limited=\"false\""):
        read_mjcf(xml)
