import numpy as np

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
    assert info["symbiont"]["embodiment_fingerprint"] == emb.fingerprint()
    assert len(back) == len(eps)
    for a, b in zip(eps, back):
        for k in ("t", "q", "ee_quat"):
            np.testing.assert_array_equal(a[k], b[k])
        assert a["task"] == b["task"]
