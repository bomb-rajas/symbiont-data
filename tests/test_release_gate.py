import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from symbiont_data.ingest.lerobot_v3 import write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get
from symbiont_data.release.gate import CARD, MANIFEST, build_release, check_release

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/release_check.py"
PARQUET = "data/chunk-000/file-000.parquet"


def _dataset(root, mutate=None):
    emb = get("so101_6dof")
    eps = [make_episode(emb, 40, seed=s) for s in range(3)]
    if mutate:
        mutate(eps)
    write_v3(root, eps, emb)
    return root


def _cli(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True)


def test_clean_release_passes(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    assert check_release(root, out) == []
    r = _cli("check", str(root), str(out))
    assert r.returncode == 0 and r.stdout.strip() == "PASS"


def test_one_byte_flip_fails_gate(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    p = root / PARQUET
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0x01
    p.write_bytes(bytes(b))
    issues = check_release(root, out)
    assert f"changed: {PARQUET}" in issues
    r = _cli("check", str(root), str(out))
    assert r.returncode == 1 and f"BLOCK: changed: {PARQUET}" in r.stdout


def test_nonfinite_and_duplicate_timestamps_block(tmp_path):
    def mutate(eps):
        eps[0]["q"][3, 0] = np.nan
        eps[1]["t"][5] = eps[1]["t"][4]
    root, out = _dataset(tmp_path / "ds", mutate), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    issues = check_release(root, out)
    # one NaN in q also reaches action (next-step target), so the count is 2; the repeated t also leaves a 2-period gap
    assert issues == ["non-finite values: 2", "duplicate timestamps: 1", "dropped frames: 1"]
    assert _cli("check", str(root), str(out)).returncode == 1


def test_missing_card_field_blocks(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    card = (out / CARD).read_text().splitlines()
    (out / CARD).write_text("\n".join(l for l in card if not l.startswith("- **Forensics:**")) + "\n")
    assert check_release(root, out) == ["card field missing: Forensics"]


def test_lineage_field_missing_blocks(tmp_path):
    import json
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    m = json.loads((out / MANIFEST).read_text())
    del m["lineage"]["tool"]["version"]
    (out / MANIFEST).write_text(json.dumps(m))
    issues = check_release(root, out)
    assert "lineage missing: tool.version" in issues
    assert "lineage edited: lineage_sha256 does not match the lineage record" in issues  # the edit is also visible


def test_lineage_dag_is_recorded_and_tamper_is_blocked(tmp_path):
    import json
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    steps = [{"name": "resample", "params": {"hz": 30}}, {"name": "drop_dupes", "params": {}}]
    m = build_release(root, out, "synthetic/so101", "rev0", steps=steps, seed=7, repairs=["dropped 1 duplicate frame"])
    dag = m["lineage"]["dag"]
    assert [n["kind"] for n in dag["nodes"]] == ["source", "transform", "transform"] and dag["seed"] == 7
    assert dag["repairs"] == ["dropped 1 duplicate frame"] and len(dag["edges"]) == 2
    assert check_release(root, out) == []
    rec = json.loads((out / MANIFEST).read_text())
    rec["lineage"]["dag"]["edges"].append([dag["nodes"][2]["id"], dag["nodes"][0]["id"]])  # plant a cycle
    (out / MANIFEST).write_text(json.dumps(rec))
    issues = check_release(root, out)
    assert any(i.startswith("lineage edited") for i in issues)
    assert any(i.startswith("lineage DAG has a cycle") for i in issues)


def test_card_must_name_the_manifest_hash(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    m = build_release(root, out, "synthetic/so101", "rev0")
    card = (out / CARD).read_text().replace(m["manifest_sha256"], "0" * 64)
    (out / CARD).write_text(card)
    assert check_release(root, out) == ["card Manifest SHA-256 does not match manifest.json"]


def test_build_refuses_info_without_required_keys(tmp_path):
    root = _dataset(tmp_path / "ds")
    info = root / "meta/info.json"
    info.write_text('{"fps": 30}')
    with pytest.raises(ValueError, match="codebase_version"):
        build_release(root, tmp_path / "rel", "synthetic/so101", "rev0")
    assert not (tmp_path / "rel" / MANIFEST).exists()


def _forged(out, edit, also_manifest=True):
    """Edit the lineage, then recompute lineage_sha256 (and manifest_sha256 unless also_manifest is False)."""
    import json
    from symbiont_data.release.lineage import lineage_hash
    from symbiont_data.release.manifest import manifest_hash
    m = json.loads((out / MANIFEST).read_text())
    edit(m["lineage"])
    m["lineage"]["lineage_sha256"] = lineage_hash(m["lineage"])
    if also_manifest:
        m["manifest_sha256"] = manifest_hash(m["files"], m["lineage"]["lineage_sha256"])
    (out / MANIFEST).write_text(json.dumps(m))
    return m


def test_lineage_edit_with_recomputed_lineage_hash_is_caught(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    _forged(out, lambda lin: lin.update(source_revision="rev9"), also_manifest=False)
    issues = check_release(root, out)
    assert any(i.startswith("manifest self-hash mismatch") for i in issues)


def test_dag_source_must_match_recorded_source(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    old_hash = build_release(root, out, "synthetic/so101", "rev0")["manifest_sha256"]

    def forge_dag(lin):
        lin["dag"]["nodes"][0]["revision"] = "rev9"
        lin["dag"]["nodes"][0]["id"] = "source:synthetic/so101@rev9"
    m = _forged(out, forge_dag)
    (out / CARD).write_text((out / CARD).read_text().replace(old_hash, m["manifest_sha256"]))
    assert check_release(root, out) == ["lineage DAG source does not match source_dataset/source_revision"]


def test_malformed_dag_in_record_is_reported_not_raised(tmp_path):
    root, out = _dataset(tmp_path / "ds"), tmp_path / "rel"
    build_release(root, out, "synthetic/so101", "rev0")
    _forged(out, lambda lin: lin["dag"].update(edges=[["source:x"]]))
    issues = check_release(root, out)
    assert any(i.startswith("lineage DAG") for i in issues)
