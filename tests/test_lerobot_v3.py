import json

import numpy as np

from symbiont_data.ingest import lerobot_v3
from symbiont_data.ingest.lerobot_v3 import read_v3, write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get


def test_v3_roundtrip_exact(tmp_path):
    emb = get("so101_6dof")
    eps = [make_episode(emb, 50, seed=s) for s in range(3)]
    root = tmp_path / "ds"
    write_v3(root, eps, emb)

    for rel in (
        "meta/info.json", "meta/stats.json", "meta/tasks.parquet",
        "meta/episodes/chunk-000/file-000.parquet", "data/chunk-000/file-000.parquet",
    ):
        assert (root / rel).exists(), rel

    info, back = read_v3(root)
    assert info["codebase_version"] == "v3.0"
    assert info["robot_type"] == "so101_6dof"
    assert info["fps"] == emb.control_hz
    assert info["chunks_size"] == 1000
    assert info["splits"] == {"train": "0:3"}
    assert info["symbiont"]["embodiment_fingerprint"] == emb.fingerprint()
    assert info["features"]["observation.state"]["dtype"] == "float32"
    assert info["features"]["action"]["dtype"] == "float32"
    assert info["features"]["action"]["fps"] == emb.control_hz
    assert len(back) == len(eps)
    for a, b in zip(eps, back):
        np.testing.assert_array_equal(a["t"], b["t"])
        np.testing.assert_array_equal(a["ee_quat"], b["ee_quat"])
        np.testing.assert_array_equal(a["q"].astype(np.float32), b["q"])  # state stored as float32
        np.testing.assert_array_equal(np.concatenate([a["q"][1:], a["q"][-1:]]).astype(np.float32), b["action"])
        assert a["task"] == b["task"]


def test_stats_json_matches_data(tmp_path):
    emb = get("franka_panda_7dof")
    eps = [make_episode(emb, 40, seed=s) for s in range(3)]
    root = tmp_path / "ds"
    write_v3(root, eps, emb)
    stats = json.loads((root / "meta/stats.json").read_text())
    info, back = read_v3(root)

    state = np.concatenate([e["q"] for e in back])
    n = len(state)
    assert stats["observation.state"]["count"] == [n]
    np.testing.assert_allclose(stats["observation.state"]["min"], state.min(0))
    np.testing.assert_allclose(stats["observation.state"]["max"], state.max(0))
    np.testing.assert_allclose(stats["observation.state"]["mean"], state.mean(0), rtol=1e-6)
    np.testing.assert_allclose(stats["observation.state"]["std"], state.std(0), rtol=1e-5)

    frame = np.concatenate([np.arange(len(e["t"])) for e in back])
    ep_idx = np.concatenate([np.full(len(e["t"]), i) for i, e in enumerate(back)])
    for key, arr in (("frame_index", frame), ("episode_index", ep_idx), ("index", np.arange(n))):
        assert stats[key]["count"] == [n], key
        assert stats[key]["min"] == [arr.min()] and stats[key]["max"] == [arr.max()], key
    assert stats["task_index"]["count"] == [n]
    assert stats["task_index"]["max"] == [0.0]  # one task in this dataset


def test_rollover_at_chunk_size(tmp_path, monkeypatch):
    # CHUNK_SIZE=2 files per chunk, one 50-frame episode per file: episode 2 must roll into chunk-001
    monkeypatch.setattr(lerobot_v3, "CHUNK_SIZE", 2)
    emb = get("so101_6dof")
    eps = [make_episode(emb, 50, seed=s) for s in range(3)]
    root = tmp_path / "ds"
    write_v3(root, eps, emb, file_frames=60)
    for rel in ("data/chunk-000/file-000.parquet", "data/chunk-000/file-001.parquet", "data/chunk-001/file-000.parquet"):
        assert (root / rel).exists(), rel
    assert not (root / "data/chunk-000/file-002.parquet").exists()

    info, back = read_v3(root)
    assert info["total_frames"] == 150 and len(back) == 3
    for a, b in zip(eps, back):
        np.testing.assert_array_equal(a["ee_quat"], b["ee_quat"])
        np.testing.assert_array_equal(a["q"].astype(np.float32), b["q"])
