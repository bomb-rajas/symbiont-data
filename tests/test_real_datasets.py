"""Real LeRobot datasets outside the repo. Each test skips when its dataset is absent.

Root is `data/` inside the repo, or SYMBIONT_DATASETS if set. Nothing here touches the network.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from symbiont_data.ingest.lerobot_reader import read_lerobot_v3

REPO = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("SYMBIONT_DATASETS", REPO / "data"))
# name -> (dof, episodes, frames) from meta/info.json
EXPECTED = {
    "svla_so101_pickplace": (6, 50, 11939),
    "pusht": (2, 206, 25650),
    "aloha_sim_insertion_human": (14, 50, 25000),
    "koch_pick_place_1_lego": (6, 102, 39693),
    "xarm_lift_medium": (4, 800, 20000),
}


def _root(name):
    root = DATASETS / name
    if not (root / "meta/info.json").is_file():
        pytest.skip(f"{name} not present under {DATASETS}")
    return root


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_reader_reads_each_dataset(name):
    dof, n_eps, n_frames = EXPECTED[name]
    eps = read_lerobot_v3(_root(name))
    assert len(eps) == n_eps
    assert sum(len(e["t"]) for e in eps) == n_frames
    assert all(e["q"].shape == (len(e["t"]), dof) and e["action"].shape == (len(e["t"]), dof) for e in eps)
    assert all(np.isfinite(e["q"]).all() for e in eps)


def test_svla_videos_match_meta():
    from symbiont_data.forensics.video import check_videos

    root = _root("svla_so101_pickplace")
    if not (root / "videos").is_dir():
        pytest.skip("svla_so101_pickplace has no videos/ (download the whole dataset, see README 'Real data')")
    res = check_videos(root)
    assert set(res) == {"observation.images.side", "observation.images.up"}
    for v in res.values():
        assert v["count_mismatch_eps"] == 0 and v["episodes"] == 50 and v["issues"] == []
        assert v["max_drift_s"] < 1e-3
