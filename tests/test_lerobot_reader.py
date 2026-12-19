import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from symbiont_data.ingest.lerobot_reader import joint_names, read_lerobot_v3
from symbiont_data.ingest.lerobot_v3 import read_v3, write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get

REAL = Path(__file__).resolve().parents[1] / "data/svla_so101_pickplace"


def _written(tmp_path, n_eps=3, n=50):
    emb = get("so101_6dof")
    eps = [make_episode(emb, n, seed=s) for s in range(n_eps)]
    root = tmp_path / "ds"
    write_v3(root, eps, emb)
    return root, eps


def _to_real_layout(root):
    # real LeRobot files: list<float> instead of FixedSizeList, and no observation.ee_quat column
    p = root / "data/chunk-000/file-000.parquet"
    t = pq.read_table(p)
    cols = {n: t[n] for n in t.column_names if n != "observation.ee_quat"}
    for n in ("observation.state", "action"):
        cols[n] = pc.cast(t[n], pa.list_(pa.float32()))
    pq.write_table(pa.table(cols), p)


def test_matches_write_v3_roundtrip(tmp_path):
    root, eps = _written(tmp_path)
    back = read_lerobot_v3(root)
    _, ref = read_v3(root)
    assert len(back) == len(eps)
    for a, b, r in zip(eps, back, ref):
        np.testing.assert_array_equal(a["q"].astype(np.float32), b["q"])
        np.testing.assert_array_equal(r["action"], b["action"])
        np.testing.assert_array_equal(a["t"], b["t"])
        np.testing.assert_array_equal(a["ee_quat"], b["ee_quat"])
        assert b["task"] == a["task"]


def test_real_layout_without_quat(tmp_path):
    root, eps = _written(tmp_path)
    _to_real_layout(root)
    back = read_lerobot_v3(root)
    assert len(back) == len(eps)
    assert all("ee_quat" not in e for e in back)
    for a, b in zip(eps, back):
        np.testing.assert_array_equal(a["q"].astype(np.float32), b["q"])
        assert b["action"].dtype == np.float32 and b["q"].shape == (50, 6)


def test_version_mismatch_raises(tmp_path):
    root, _ = _written(tmp_path)
    info = json.loads((root / "meta/info.json").read_text())
    info["codebase_version"] = "v2.1"
    (root / "meta/info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="'v2.1'.*'v3.0'"):
        read_lerobot_v3(root)


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="meta/info.json"):
        read_lerobot_v3(tmp_path / "nope")


def test_missing_episode_meta_raises(tmp_path):
    root, _ = _written(tmp_path)
    for p in (root / "meta/episodes").rglob("*.parquet"):
        p.unlink()
    with pytest.raises(FileNotFoundError, match="episode metadata"):
        read_lerobot_v3(root)


def test_boundary_mismatch_raises(tmp_path):
    root, _ = _written(tmp_path)
    import pandas as pd
    p = root / "meta/episodes/chunk-000/file-000.parquet"
    m = pd.read_parquet(p)
    m.loc[1, "dataset_to_index"] = m.loc[1, "dataset_to_index"] + 1
    m.to_parquet(p)
    with pytest.raises(ValueError, match="episode 1"):
        read_lerobot_v3(root)


def test_real_dataset_if_present():
    if not (REAL / "meta/info.json").is_file():
        pytest.skip("data/svla_so101_pickplace not downloaded (see README 'Real data')")
    eps = read_lerobot_v3(REAL)
    assert len(eps) == 50
    assert sum(len(e["t"]) for e in eps) == 11939
    assert all(e["q"].shape[1] == 6 for e in eps)


def _set_names(root, names):
    info = json.loads((root / "meta/info.json").read_text())
    info["features"]["observation.state"]["names"] = names
    (root / "meta/info.json").write_text(json.dumps(info))


def test_dict_names_form_uses_shape_for_dof(tmp_path):
    # koch, aloha, pusht and xarm declare names as {"motors": [...]}; len(dict) is 1, so dof must come from shape
    root, _ = _written(tmp_path)
    _set_names(root, {"motors": [f"motor_{i}" for i in range(6)]})
    back = read_lerobot_v3(root)
    assert all(e["q"].shape[1] == 6 for e in back)
    assert joint_names(json.loads((root / "meta/info.json").read_text())) == [f"motor_{i}" for i in range(6)]


def test_absent_names_still_reads(tmp_path):
    root, _ = _written(tmp_path)
    _set_names(root, None)
    back = read_lerobot_v3(root)
    assert back[0]["q"].shape[1] == 6
    assert joint_names(json.loads((root / "meta/info.json").read_text())) is None


def test_names_count_mismatch_raises(tmp_path):
    root, _ = _written(tmp_path)
    _set_names(root, ["a", "b"])
    with pytest.raises(ValueError, match="names"):
        read_lerobot_v3(root)
