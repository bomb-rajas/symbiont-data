"""Parity audit between two robot models (for example URDF vs MJCF vs USDA of one asset).

Offenders are root causes: "link:<name>" for a local mass/COM/inertia difference or an invalid inertia,
"joint:<name>" for a joint type/axis/origin/limit/name difference, "fk:<link>" for a kinematic mismatch no
ancestor joint explains, and "structure" entries for links or joints present on one side only. Downstream links
whose FK differs only because an ancestor joint differs are not listed again. Fields that a format cannot hold
are None on that side and are compared only when both sides have them."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from symbiont_data.sim_parity.fk import link_poses, path_links, sample_q
from symbiont_data.sim_parity.ir import RobotModelIR

TOL = {"mass": 1e-9, "com": 1e-9, "inertia": 1e-9, "axis": 1e-6, "origin_xyz": 1e-9, "origin_rot_rad": 1e-6,
       "limit": 1e-6, "effort": 1e-6, "velocity": 1e-6, "fk_pos_m": 1e-6, "fk_rot_deg": 1e-4}


def inertia_problems(I, mass: float) -> list[str]:
    """Reasons a link's inertial block is physically invalid. Empty list means valid."""
    I = np.asarray(I, float)
    probs = []
    if not mass > 0:
        probs.append(f"mass {mass:g} is not positive")
    scale = max(1.0, float(np.abs(I).max()))
    if not np.allclose(I, I.T, atol=1e-12 * scale):
        probs.append("inertia is not symmetric")
        return probs
    p = np.linalg.eigvalsh(I)  # ascending principal moments
    if p[0] < -1e-12 * scale:
        probs.append(f"inertia is not positive semidefinite (min eigenvalue {p[0]:.3g})")
    if p[0] + p[1] < p[2] - 1e-12 * scale:
        probs.append(f"principal moments violate the triangle inequality ({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})")
    return probs


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle in radians between two rotation matrices."""
    return float(Rotation.from_matrix(Ra.T @ Rb).magnitude())


def _joint_diff(A, B) -> dict:
    diffs = []
    if A.type != B.type:
        diffs.append("type")
    if A.parent != B.parent:
        diffs.append("parent")
    if A.name and B.name and A.name != B.name:
        diffs.append("name")
    rec = {"name_a": A.name, "name_b": B.name, "type_a": A.type, "type_b": B.type}
    if A.type != "fixed" and B.type != "fixed":
        rec["axis_delta"] = float(np.linalg.norm(_unit(A.axis) - _unit(B.axis)))
        if rec["axis_delta"] > TOL["axis"]:
            diffs.append("axis")
    rec["origin_xyz_delta_m"] = float(np.linalg.norm(np.asarray(A.origin_xyz) - np.asarray(B.origin_xyz)))
    rot = _angle(Rotation.from_euler("xyz", A.origin_rpy).as_matrix(), Rotation.from_euler("xyz", B.origin_rpy).as_matrix())
    rec["origin_rot_deg"] = float(np.degrees(rot))
    if rec["origin_xyz_delta_m"] > TOL["origin_xyz"]:
        diffs.append("origin_xyz")
    if rot > TOL["origin_rot_rad"]:
        diffs.append("origin_rot")
    for key in ("lower", "upper", "effort", "velocity"):
        va, vb = getattr(A, key), getattr(B, key)
        if va is None or vb is None:
            continue  # not representable on one side: not compared
        rec[f"{key}_delta"] = float(vb - va)
        tol = TOL["limit"] if key in ("lower", "upper") else TOL[key]
        if abs(vb - va) > tol:
            diffs.append(key)
    rec["diffs"] = diffs
    return rec


def audit_parity(a: RobotModelIR, b: RobotModelIR, n_samples: int = 1000, seed: int = 0,
                 live_mujoco: bool = False) -> dict:
    la = {l.name: l for l in a.links}
    lb = {l.name: l for l in b.links}
    ja = {j.child: j for j in a.joints}
    jb = {j.child: j for j in b.joints}
    offenders: list[str] = []
    structure = {"links_only_a": sorted(set(la) - set(lb)), "links_only_b": sorted(set(lb) - set(la)),
                 "joints_only_a": sorted(set(ja) - set(jb)), "joints_only_b": sorted(set(jb) - set(ja))}
    offenders += [f"link:{n}" for n in structure["links_only_a"] + structure["links_only_b"]]
    offenders += [f"joint:{(ja.get(c) or jb[c]).name or c}" for c in structure["joints_only_a"] + structure["joints_only_b"]]

    links = {}
    for n in sorted(set(la) & set(lb)):
        A, B = la[n], lb[n]
        ia, ib = np.asarray(A.inertia, float), np.asarray(B.inertia, float)
        pa, pb = np.linalg.eigvalsh(ia), np.linalg.eigvalsh(ib)
        rec = {"mass_delta": float(B.mass - A.mass), "com_delta": float(np.linalg.norm(B.com - A.com)),
               "inertia_delta": float(np.abs(ib - ia).max()), "principal_delta": (pb - pa).tolist(),
               "invalid_a": inertia_problems(ia, A.mass), "invalid_b": inertia_problems(ib, B.mass)}
        bad = (abs(rec["mass_delta"]) > TOL["mass"] or rec["com_delta"] > TOL["com"]
               or rec["inertia_delta"] > TOL["inertia"] or rec["invalid_a"] or rec["invalid_b"])
        links[n] = rec
        if bad:
            offenders.append(f"link:{n}")

    joints = {}
    for c in sorted(set(ja) & set(jb)):
        rec = _joint_diff(ja[c], jb[c])
        joints[c] = rec
        if rec["diffs"]:
            offenders.append(f"joint:{ja[c].name or c}")

    report = {"structure": structure, "mass": {"a": a.total_mass(), "b": b.total_mass(),
                                               "delta": float(b.total_mass() - a.total_mass())},
              "links": links, "joints": joints, "fk": _fk_parity(a, b, n_samples, seed, joints, offenders)}
    if live_mujoco:
        from symbiont_data.sim_parity.mujoco_check import mujoco_check
        report["mujoco"] = {"a": mujoco_check(a, n_samples, seed), "b": mujoco_check(b, n_samples, seed)}
        if any(not r["ok"] for r in report["mujoco"].values()):
            offenders.append("fk:mujoco_disagrees_with_own_fk")
    report["offenders"] = sorted(set(offenders))
    report["pass"] = not report["offenders"]
    return report


def _fk_parity(a, b, n_samples, seed, joints, offenders) -> dict:
    rng = np.random.default_rng(seed)
    common = sorted({l.name for l in a.links} & {l.name for l in b.links})
    max_pos = {n: 0.0 for n in common}
    max_rot = {n: 0.0 for n in common}
    try:
        for _ in range(n_samples):
            q = sample_q(a, rng)
            pa, pb = link_poses(a, q), link_poses(b, q)
            for n in common:
                max_pos[n] = max(max_pos[n], float(np.linalg.norm(pa[n][:3, 3] - pb[n][:3, 3])))
                max_rot[n] = max(max_rot[n], _angle(pa[n][:3, :3], pb[n][:3, :3]))
    except ValueError as e:
        offenders.append("fk:tree")
        return {"n_samples": n_samples, "error": str(e), "mismatched_links": [], "unexplained": ["tree"]}
    changed = {c for c, r in joints.items() if r["diffs"]}
    mismatched = [n for n in common if max_pos[n] > TOL["fk_pos_m"] or np.degrees(max_rot[n]) > TOL["fk_rot_deg"]]
    unexplained = [n for n in mismatched if not (set(path_links(a, n)) & changed)]
    offenders += [f"fk:{n}" for n in unexplained]
    worst = max(common, key=lambda n: max_pos[n]) if common else None
    return {"n_samples": n_samples, "seed": seed,
            "max_pos_mm": 1e3 * max(max_pos.values(), default=0.0),
            "max_rot_deg": float(np.degrees(max(max_rot.values(), default=0.0))), "worst_link": worst,
            "mismatched_links": mismatched, "unexplained": unexplained}
