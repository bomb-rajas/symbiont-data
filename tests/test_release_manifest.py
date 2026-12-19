from symbiont_data.release.manifest import build_manifest, diff_manifest, file_digests, lineage, manifest_hash


def _tree(root):
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text('{"fps": 30}')
    (root / "data").mkdir()
    (root / "data/file-000.parquet").write_bytes(b"\x00\x01\x02")
    (root / ".cache/huggingface").mkdir(parents=True)
    (root / ".cache/huggingface/x.lock").write_text("lock")
    (root / "__pycache__").mkdir()
    (root / "__pycache__/m.pyc").write_bytes(b"pyc")
    return root


def test_digests_are_sorted_posix_and_exclude_caches(tmp_path):
    d = file_digests(_tree(tmp_path / "ds"))
    assert list(d) == ["data/file-000.parquet", "meta/info.json"]
    assert len(d["meta/info.json"]) == 64


def test_manifest_hash_is_deterministic_and_content_sensitive(tmp_path):
    root = _tree(tmp_path / "ds")
    a = build_manifest(root, lineage("src/x", "rev1"))
    b = build_manifest(root, lineage("src/x", "rev1"))
    assert a["manifest_sha256"] == b["manifest_sha256"] == manifest_hash(a["files"], a["lineage"]["lineage_sha256"])
    (root / "data/file-000.parquet").write_bytes(b"\x00\x01\x03")
    assert build_manifest(root, lineage("src/x", "rev1"))["manifest_sha256"] != a["manifest_sha256"]


def test_diff_reports_changed_missing_extra_and_clean(tmp_path):
    root = _tree(tmp_path / "ds")
    rec = build_manifest(root, lineage("src/x", "rev1"))
    assert diff_manifest(root, rec) == []
    (root / "data/file-000.parquet").write_bytes(b"\xff\x01\x02")
    (root / "meta/info.json").unlink()
    (root / "extra.txt").write_text("new")
    assert diff_manifest(root, rec) == [
        "changed: data/file-000.parquet", "extra: extra.txt", "missing: meta/info.json"]


def test_edited_manifest_table_fails_self_hash(tmp_path):
    root = _tree(tmp_path / "ds")
    rec = build_manifest(root, lineage("src/x", "rev1"))
    rec["files"]["meta/info.json"] = "0" * 64
    assert diff_manifest(root, rec)[0].startswith("manifest self-hash mismatch")


def test_manifest_hash_covers_lineage_so_a_recomputed_lineage_hash_is_caught(tmp_path):
    from symbiont_data.release.lineage import lineage_hash
    root = _tree(tmp_path / "ds")
    rec = build_manifest(root, lineage("src/x", "rev1"))
    rec["lineage"]["source_revision"] = "rev2"  # edit the lineage, then recompute its own hash
    rec["lineage"]["lineage_sha256"] = lineage_hash(rec["lineage"])
    assert diff_manifest(root, rec)[0].startswith("manifest self-hash mismatch")
