"""Release gate: a release passes only if the files match the recorded manifest, the forensics show no
non-finite values or timestamp issues, and the data card names every required field and the manifest hash."""

from __future__ import annotations

import json
from pathlib import Path

from symbiont_data.forensics.dataset_report import summarize
from symbiont_data.release.datacard import CARD_FIELDS, card_fields, render_card
from symbiont_data.release.lineage import lineage_hash, validate_dag
from symbiont_data.release.manifest import build_manifest, diff_manifest, lineage

MANIFEST = "manifest.json"
CARD = "DATACARD.md"


def build_release(root, out_dir, source_dataset: str, source_revision: str, parent_manifest_sha256: str | None = None,
                  steps: list[dict] = (), seed: int | None = None, repairs: list[str] = ()) -> dict:
    root, out = Path(root), Path(out_dir)
    lin = lineage(source_dataset, source_revision, parent_manifest_sha256, steps, seed, repairs)
    manifest = build_manifest(root, lin)
    info = json.loads((root / "meta/info.json").read_text())
    card = render_card(info, summarize(root, video=False), manifest)  # raises before anything is written
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / CARD).write_text(card)
    return manifest


def forensic_issues(s: dict) -> list[str]:
    out = []
    if s["nonfinite"]:
        out.append(f"non-finite values: {s['nonfinite']}")
    for key, label in (("ts_non_monotonic", "non-monotonic timestamps"), ("ts_duplicates", "duplicate timestamps"),
                       ("ts_dropped", "dropped frames")):
        if s[key]:
            out.append(f"{label}: {s[key]}")
    return out


def check_release(root, out_dir) -> list[str]:
    """Every problem found, as text. Empty list means the gate passes."""
    out = Path(out_dir)
    try:
        manifest = json.loads((out / MANIFEST).read_text())
        card = (out / CARD).read_text()
    except (OSError, ValueError) as e:
        return [f"release record unreadable: {e}"]
    lin = manifest.get("lineage") if isinstance(manifest.get("lineage"), dict) else {}
    tool = lin.get("tool") if isinstance(lin.get("tool"), dict) else {}
    issues = [f"lineage missing: {k}" for k, v in (("source_dataset", lin.get("source_dataset")),
                                                    ("source_revision", lin.get("source_revision")),
                                                    ("tool.version", tool.get("version"))) if not v]
    if "parent_manifest_sha256" not in lin:
        issues.append("lineage missing: parent_manifest_sha256")
    if lin and lin.get("lineage_sha256") != lineage_hash(lin):
        issues.append("lineage edited: lineage_sha256 does not match the lineage record")
    dag_issues = validate_dag(lin.get("dag"))
    issues += dag_issues
    if not dag_issues:
        srcs = {(n.get("dataset"), n.get("revision")) for n in lin["dag"]["nodes"] if n.get("kind") == "source"}
        if srcs != {(lin.get("source_dataset"), lin.get("source_revision"))}:
            issues.append("lineage DAG source does not match source_dataset/source_revision")
    issues += diff_manifest(root, manifest)
    fields = card_fields(card)
    issues += [f"card field missing: {f}" for f in CARD_FIELDS if not fields.get(f)]
    if fields.get("Manifest SHA-256") != manifest.get("manifest_sha256"):
        issues.append("card Manifest SHA-256 does not match manifest.json")
    try:
        s = summarize(root, video=False)
    except Exception as e:  # unreadable data is a failed gate, never a pass
        return issues + [f"forensics could not run: {type(e).__name__}: {e}"]
    return issues + forensic_issues(s)
