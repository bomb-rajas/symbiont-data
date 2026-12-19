"""Sim parity demo: the placeholder 6-DoF arm written to URDF, MJCF and USDA, read back, audited pairwise with
live MuJoCo FK, then three planted divergences. Exit 1 if a clean pair fails or a planted one is not pinned."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))

from sim_parity_fixture import arm6  # noqa: E402
from symbiont_data.sim_parity.audit import audit_parity  # noqa: E402
from symbiont_data.sim_parity.mjcf import read_mjcf, write_mjcf  # noqa: E402
from symbiont_data.sim_parity.urdf import read_urdf, write_urdf  # noqa: E402
from symbiont_data.sim_parity.usda import read_usda, write_usda  # noqa: E402


def show(label: str, r: dict) -> None:
    fk = r["fk"]
    print(f"{label}: pass={r['pass']} offenders={r['offenders']}")
    print(f"  mass delta {r['mass']['delta']:.3g} kg; FK over {fk['n_samples']} samples: max pos {fk['max_pos_mm']:.3g} mm, "
          f"max rot {fk['max_rot_deg']:.3g} deg, unexplained {fk['unexplained']}")
    if "mujoco" in r:
        m = r["mujoco"]
        print(f"  MuJoCo {m['a']['mujoco_version']} FK vs own FK (a/b): max pos {m['a']['max_pos_m']:.3g} m / "
              f"{m['b']['max_pos_m']:.3g} m, max rot {m['a']['max_rot_deg']:.3g} / {m['b']['max_rot_deg']:.3g} deg, "
              f"inertia err {m['a']['max_inertia_err']:.3g} / {m['b']['max_inertia_err']:.3g}")


def main() -> int:
    a = arm6()
    urdf, mjcf, usd = read_urdf(write_urdf(a)), read_mjcf(write_mjcf(a)), read_usda(write_usda(a))
    print(f"fixture: {a.name} (placeholder geometry), {len(a.links)} links, {len(a.joints)} joints")
    ok = True
    for label, (x, y) in {"URDF vs MJCF": (urdf, mjcf), "URDF vs USDA": (urdf, usd), "MJCF vs USDA": (mjcf, usd)}.items():
        r = audit_parity(x, y, n_samples=1000, seed=0, live_mujoco=label == "URDF vs MJCF")
        show(label, r)
        ok &= r["pass"]

    def flip_joint_3(root):
        ax = root.find("joint[@name='joint_3']/axis")
        ax.set("xyz", " ".join(str(-float(v)) for v in ax.get("xyz").split()))
    planted_urdf = read_urdf(ET.tostring(_edit(write_urdf(a), flip_joint_3), encoding="unicode"))
    r = audit_parity(a, planted_urdf, n_samples=1000, seed=0)
    show("planted: URDF joint_3 axis sign flipped", r)
    ok &= r["offenders"] == ["joint:joint_3"]

    def heavier_link_2(root):
        root.find(".//body[@name='link_2']/inertial").set("mass", "1.3")
    r = audit_parity(a, read_mjcf(ET.tostring(_edit(write_mjcf(a), heavier_link_2), encoding="unicode")), n_samples=1000)
    show("planted: MJCF link_2 mass 1.2 -> 1.3", r)
    ok &= r["offenders"] == ["link:link_2"]

    def bad_inertia(root):
        el = root.find(".//body[@name='link_4']/inertial")
        v = [float(x) for x in el.get("fullinertia").split()]
        v[0] += 0.001
        el.set("fullinertia", " ".join(repr(x) for x in v))
    r = audit_parity(a, read_mjcf(ET.tostring(_edit(write_mjcf(a), bad_inertia), encoding="unicode")), n_samples=1000)
    show("planted: MJCF link_4 ixx +0.001", r)
    ok &= r["offenders"] == ["link:link_4"]
    print("parity demo PASS" if ok else "parity demo FAIL")
    return 0 if ok else 1


def _edit(text: str, fn) -> ET.Element:
    root = ET.fromstring(text)
    fn(root)
    return root


if __name__ == "__main__":
    sys.exit(main())
