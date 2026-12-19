import json

import numpy as np
import pytest

from symbiont_data.forensics.dataset_report import summarize
from symbiont_data.ingest.lerobot_v3 import write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get


def _root(tmp_path, lengths):
    emb = get("so101_6dof")
    eps = [make_episode(emb, n, seed=s) for s, n in enumerate(lengths)]
    write_v3(tmp_path / "ds", eps, emb)
    return tmp_path / "ds"


def test_summary_fields_on_synthetic(tmp_path):
    s = summarize(_root(tmp_path, [40, 40, 40]), video=False)
    assert (s["dof"], s["episodes"], s["frames"], s["fps"]) == (6, 3, 120, 30)
    assert s["nonfinite"] == 0 and s["videos"] is None
    assert s["registry_match"] is True and "unit" in s  # synthetic so101 names match the registry
    assert s["lag_max_used"] == 15


def test_lag_clamps_for_short_episodes(tmp_path):
    s = summarize(_root(tmp_path, [10, 12]), video=False)
    assert s["lag_max_used"] == 9  # min length 10 -> max lag 9, no crash on short episodes
    assert 0 <= s["lag_best_k"] <= 9


def test_unknown_names_skip_registry(tmp_path):
    root = _root(tmp_path, [20, 20])
    p = root / "meta/info.json"
    info = json.loads(p.read_text())
    info["features"]["observation.state"]["names"] = {"motors": ["a", "b", "c", "d", "e", "f"]}
    p.write_text(json.dumps(info))
    s = summarize(root, video=False)
    assert s["registry_match"] is False and "unit" not in s and s["joint_names"] == ["a", "b", "c", "d", "e", "f"]
