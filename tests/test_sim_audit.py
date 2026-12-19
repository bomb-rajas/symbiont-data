import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sim_parity_fixture import arm6
from symbiont_data.sim_parity.audit import audit_parity, inertia_problems
from symbiont_data.sim_parity.mjcf import read_mjcf, write_mjcf
from symbiont_data.sim_parity.urdf import read_urdf, write_urdf
from symbiont_data.sim_parity.usda import read_usda, write_usda


def _urdf_tree(edit):
    root = ET.fromstring(write_urdf(arm6()))
    edit(root)
    return ET.tostring(root, encoding="unicode")


def _mjcf_tree(edit):
    root = ET.fromstring(write_mjcf(arm6()))
    edit(root)
    return ET.tostring(root, encoding="unicode")


def test_identical_model_passes():
    r = audit_parity(arm6(), arm6(), n_samples=200)
    assert r["pass"] and r["offenders"] == [] and r["fk"]["unexplained"] == []


@pytest.mark.parametrize("left,right", [("urdf", "mjcf"), ("urdf", "usd"), ("mjcf", "usd")])
def test_cross_format_parity_passes(left, right):
    a = arm6()
    readers = {"urdf": lambda: read_urdf(write_urdf(a)), "mjcf": lambda: read_mjcf(write_mjcf(a)),
               "usd": lambda: read_usda(write_usda(a))}
    r = audit_parity(readers[left](), readers[right]())
    assert r["pass"], r["offenders"]
    assert r["fk"]["max_pos_mm"] < 1e-3 and r["fk"]["max_rot_deg"] < 1e-4


def test_planted_axis_flip_in_urdf_is_pinned_to_joint_3():
    def flip(root):
        ax = root.find("joint[@name='joint_3']/axis")
        ax.set("xyz", " ".join(str(-float(v)) for v in ax.get("xyz").split()))
    r = audit_parity(arm6(), read_urdf(_urdf_tree(flip)), n_samples=200)
    assert r["offenders"] == ["joint:joint_3"]
    assert r["joints"]["link_3"]["diffs"] == ["axis"]
    # the downstream links move, but only because joint_3 is wrong: no unexplained FK offenders
    assert "link_4" in r["fk"]["mismatched_links"] and r["fk"]["unexplained"] == []


def test_planted_mass_change_in_mjcf_is_pinned_to_link_2():
    def heavier(root):
        root.find(".//body[@name='link_2']/inertial").set("mass", "1.3")
    r = audit_parity(arm6(), read_mjcf(_mjcf_tree(heavier)), n_samples=50)
    assert r["offenders"] == ["link:link_2"]
    assert r["links"]["link_2"]["mass_delta"] == pytest.approx(0.1)


def test_planted_inertia_perturbation_in_mjcf_is_pinned_to_link_4():
    def perturb(root):
        el = root.find(".//body[@name='link_4']/inertial")
        v = [float(x) for x in el.get("fullinertia").split()]
        v[0] += 0.001  # ixx
        el.set("fullinertia", " ".join(repr(x) for x in v))
    r = audit_parity(arm6(), read_mjcf(_mjcf_tree(perturb)), n_samples=50)
    assert r["offenders"] == ["link:link_4"]
    assert r["links"]["link_4"]["inertia_delta"] == pytest.approx(0.001)


def test_planted_limit_change_in_urdf_is_pinned_to_joint_1():
    def tighter(root):
        root.find("joint[@name='joint_1']/limit").set("upper", "2.5")
    r = audit_parity(arm6(), read_urdf(_urdf_tree(tighter)), n_samples=50)
    assert r["offenders"] == ["joint:joint_1"] and r["joints"]["link_1"]["diffs"] == ["upper"]


def test_missing_flange_is_reported_as_structure():
    ir = arm6()
    ir.links = [l for l in ir.links if l.name != "flange"]
    ir.joints = [j for j in ir.joints if j.child != "flange"]
    r = audit_parity(arm6(), ir, n_samples=50)
    assert r["offenders"] == ["joint:flange_joint", "link:flange"]
    assert r["structure"]["links_only_a"] == ["flange"]


def test_invalid_inertia_is_flagged_for_the_link():
    bad = arm6()
    bad.link("link_5").inertia = np.diag([1.0, 1.0, 5.0]) * 0.001  # 1 + 1 < 5 breaks the triangle inequality
    r = audit_parity(bad, bad, n_samples=20)
    assert r["offenders"] == ["link:link_5"]
    assert any("triangle" in p for p in r["links"]["link_5"]["invalid_a"])


def test_inertia_problem_classes():
    assert inertia_problems(np.diag([1.0, 2.0, 2.5]), 1.0) == []
    assert any("symmetric" in p for p in inertia_problems(np.array([[1, 0.5, 0], [0, 1, 0], [0, 0, 1.0]]), 1.0))
    assert any("semidefinite" in p for p in inertia_problems(np.diag([1.0, 1.0, -0.5]), 1.0))
    assert any("not positive" in p for p in inertia_problems(np.eye(3), 0.0))


def test_mujoco_crosscheck_matches_own_fk_and_inertia():
    mujoco_check = pytest.importorskip("symbiont_data.sim_parity.mujoco_check").mujoco_check
    r = mujoco_check(arm6(), n_samples=50)
    assert r["ok"], r
    assert r["max_inertia_err"] < 1e-9 and r["max_pos_m"] < 1e-6 and r["max_rot_deg"] < 1e-4


def test_audit_with_live_mujoco_passes():
    pytest.importorskip("mujoco")
    r = audit_parity(read_urdf(write_urdf(arm6())), read_mjcf(write_mjcf(arm6())), n_samples=50, live_mujoco=True)
    assert r["pass"] and r["mujoco"]["a"]["ok"] and r["mujoco"]["b"]["ok"]


def test_changed_joint_parent_is_pinned_to_that_joint():
    ir = arm6()
    j = next(j for j in ir.joints if j.name == "joint_3")
    j.parent = "base_link"  # re-parent: a different kinematic tree, same links
    r = audit_parity(arm6(), ir, n_samples=20)
    assert r["offenders"] == ["joint:joint_3"] and "parent" in r["joints"]["link_3"]["diffs"]
