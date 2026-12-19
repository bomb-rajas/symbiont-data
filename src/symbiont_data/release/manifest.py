"""SHA-256 manifest of a dataset directory, plus the lineage record stored with it."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from symbiont_data import __version__
from symbiont_data.release.lineage import build_dag, lineage_hash

EXCLUDED_DIRS = {".cache", "__pycache__", ".git"}
EXCLUDED_NAMES = {".DS_Store"}


def file_digests(root) -> dict[str, str]:
    """Relative POSIX path -> SHA-256 hex for every file under root, caches excluded."""
    root = Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not (set(rel.parts[:-1]) & EXCLUDED_DIRS or rel.name in EXCLUDED_NAMES):
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            out[rel.as_posix()] = h.hexdigest()
    return out


def manifest_hash(files: dict[str, str], lineage_sha256: str | None) -> str:
    """Hash of the canonical JSON of the files table and the lineage hash, so a lineage edit changes it too."""
    body = {"files": files, "lineage_sha256": lineage_sha256}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git_sha() -> str:
    # shortcut: records HEAD only, not whether the tree is dirty; upgrade: add a hash of `git status --porcelain`
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                           check=True, cwd=Path(__file__).resolve().parent)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def lineage(source_dataset: str, source_revision: str, parent_manifest_sha256: str | None = None,
            steps: list[dict] = (), seed: int | None = None, repairs: list[str] = ()) -> dict:
    dag = build_dag([{"dataset": source_dataset, "revision": source_revision}], steps, seed, repairs)
    lin = {"source_dataset": source_dataset, "source_revision": source_revision,
           "parent_manifest_sha256": parent_manifest_sha256, "dag": dag,
           "tool": {"name": "symbiont-data", "version": __version__, "git_sha": git_sha()}}
    lin["lineage_sha256"] = lineage_hash(lin)
    return lin


def build_manifest(root, lin: dict) -> dict:
    files = file_digests(root)
    return {"files": files, "manifest_sha256": manifest_hash(files, lin["lineage_sha256"]), "lineage": lin}


def diff_manifest(root, recorded: dict) -> list[str]:
    """Issues between a recorded manifest and the directory now. Empty list means it matches."""
    files = recorded.get("files")
    if not isinstance(files, dict):
        return ["manifest has no files table"]
    lin = recorded.get("lineage") if isinstance(recorded.get("lineage"), dict) else {}
    if manifest_hash(files, lin.get("lineage_sha256")) != recorded.get("manifest_sha256"):
        return ["manifest self-hash mismatch: manifest.json was edited"]
    now = file_digests(root)
    issues = []
    for rel in sorted(files.keys() | now.keys()):
        if rel not in now:
            issues.append(f"missing: {rel}")
        elif rel not in files:
            issues.append(f"extra: {rel}")
        elif files[rel] != now[rel]:
            issues.append(f"changed: {rel}")
    return issues
