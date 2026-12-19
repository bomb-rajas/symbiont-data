import numpy as np
from scipy.spatial.transform import Rotation

from sim_parity_fixture import arm6, assert_same_model
from symbiont_data.sim_parity.audit import audit_parity
from symbiont_data.sim_parity.fk import link_poses
from symbiont_data.sim_parity.ir import Joint, Link, RobotModelIR
from symbiont_data.sim_parity.urdf import read_urdf, write_urdf


def test_urdf_roundtrip_equal():
    a = arm6()
    back = read_urdf(write_urdf(a))
    assert_same_model(a, back)
    assert audit_parity(a, back, n_samples=50)["pass"]


def test_urdf_reads_path_and_string(tmp_path):
    p = tmp_path / "arm.urdf"
    p.write_text(write_urdf(arm6()))
    assert read_urdf(p).name == "placeholder_arm6" and read_urdf(str(p)).name == "placeholder_arm6"


def test_inertial_rpy_is_rotated_into_link_frame():
    xml = """<robot name="r"><link name="base"><inertial><origin xyz="0 0 0" rpy="0 0 1.5707963267948966"/>
    <mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="2" iyz="0" izz="3"/></inertial></link></robot>"""
    I = read_urdf(xml).links[0].inertia
    # Rz(90 deg) rotates the diagonal (1, 2, 3) to (2, 1, 3)
    assert np.allclose(I, np.diag([2.0, 1.0, 3.0]), atol=1e-12)


def test_urdf_rpy_is_extrinsic_xyz():
    def rot(axis, t):
        c, s = np.cos(t), np.sin(t)
        return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]
    rpy = (0.3, -0.2, 0.5)  # URDF: R = Rz(yaw) Ry(pitch) Rx(roll), extrinsic
    assert np.allclose(Rotation.from_euler("xyz", rpy).as_matrix(), rot("z", 0.5) @ rot("y", -0.2) @ rot("x", 0.3), atol=1e-12)
    # a joint with origin rpy (0,0,pi/2) maps the child x axis onto the parent y axis
    ir = RobotModelIR("t", [Link("a", 1, np.zeros(3), np.eye(3)), Link("b", 1, np.zeros(3), np.eye(3))],
                      [Joint("j", "fixed", "a", "b", np.zeros(3), np.array([0, 0, np.pi / 2]))])
    R = link_poses(ir, {})["b"][:3, :3]
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)
