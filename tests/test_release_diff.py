from pathlib import Path

import numpy as np
import pytest

from symbiont_data.ingest.lerobot_v3 import write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get
from symbiont_data.release.diff import diff_datasets, diff_episodes

EMB = get("so101_6dof")
REPO = Path(__file__).resolve().parents[1]


def _write(root, eps, mutate_info=None):
    write_v3(root, eps, EMB)
    if mutate_info:
        import json
        p = root / "meta/info.json"
        info = json.loads(p.read_text())
        mutate_info(info)
        p.write_text(json.dumps(info))
    return root


def _eps(n=3, shift_joint=None, shift=0.0):
    eps = [make_episode(EMB, 40, seed=s) for s in range(n)]
    if shift_joint is not None:
        for e in eps:
            e["q"][:, shift_joint] += shift
    return eps


def test_identical_datasets_give_zero_drift(tmp_path):
    a = _write(tmp_path / "a", _eps())
    b = _write(tmp_path / "b", _eps())
    d = diff_datasets(a, b)
    assert d["episodes"] == {"added": [], "removed": [], "changed": [], "unchanged": 3}
    assert d["schema"] == {"fps": None, "added_features": [], "removed_features": [], "changed_features": {}}
    assert all(v["ks"] == 0 and v["wasserstein"] == 0 and set(v) == {"ks", "wasserstein"} for v in d["joints"].values())


def test_shifting_one_joint_moves_only_that_joint(tmp_path):
    a = _write(tmp_path / "a", _eps())
    b = _write(tmp_path / "b", _eps(shift_joint=2, shift=0.5))
    d = diff_datasets(a, b)
    moved = [k for k, v in d["joints"].items() if v["wasserstein"] > 0]
    assert moved == [list(d["joints"])[2]]
    assert d["joints"][moved[0]]["wasserstein"] == pytest.approx(0.5, abs=1e-6)
    assert d["episodes"]["changed"] == [0, 1, 2] and d["episodes"]["unchanged"] == 0


def test_episode_adds_and_removals(tmp_path):
    a = _write(tmp_path / "a", _eps(3))
    b = _write(tmp_path / "b", _eps(2))
    d = diff_datasets(a, b)
    assert d["episodes"] == {"added": [], "removed": [2], "changed": [], "unchanged": 2}
    e = diff_datasets(b, a)["episodes"]
    assert e["added"] == [2] and e["removed"] == []


def test_schema_diff_reports_fps_and_feature_changes(tmp_path):
    def edit(info):
        info["fps"] = 60
        info["features"]["observation.state"]["dtype"] = "float64"
        info["features"]["extra"] = {"dtype": "float32", "shape": [1]}
    a = _write(tmp_path / "a", _eps())
    b = _write(tmp_path / "b", _eps(), mutate_info=edit)
    s = diff_datasets(a, b)["schema"]
    assert s["fps"] == (30, 60) and s["added_features"] == ["extra"] and s["removed_features"] == []
    assert list(s["changed_features"]) == ["observation.state"]
    assert s["changed_features"]["observation.state"][1]["dtype"] == "float64"


def test_diff_episodes_pure():
    a = [make_episode(EMB, 10, seed=0), make_episode(EMB, 10, seed=1)]
    b = [a[0], {**a[1], "q": a[1]["q"] + 1}]
    assert diff_episodes(a, b) == {"added": [], "removed": [], "changed": [1], "unchanged": 1}


def test_action_only_change_marks_episode_changed():
    a = [{**e, "action": e["q"].copy()} for e in (make_episode(EMB, 10, seed=0), make_episode(EMB, 10, seed=1))]
    b = [{**a[0], "action": a[0]["action"] + 1}, a[1]]
    assert diff_episodes(a, b) == {"added": [], "removed": [], "changed": [0], "unchanged": 1}


def test_joint_count_mismatch_raises():
    from symbiont_data.release.diff import diff_joints
    with pytest.raises(ValueError, match="joint count differs"):
        diff_joints([{"q": np.zeros((5, 6))}], [{"q": np.zeros((5, 7))}], [])


def test_cli_diff_prints_json(tmp_path):
    import json
    import subprocess
    import sys
    a = _write(tmp_path / "a", _eps())
    b = _write(tmp_path / "b", _eps(shift_joint=0, shift=1.0))
    r = subprocess.run([sys.executable, "-I", str(REPO / "scripts/release_check.py"), "diff", str(a), str(b)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["episodes"]["changed"] == [0, 1, 2]
