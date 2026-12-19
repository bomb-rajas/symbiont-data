"""Release gate CLI. `build` writes manifest.json and DATACARD.md; `check` prints one BLOCK line per issue
and exits 1 when there is any (exit 0 prints PASS).

usage: release_check.py build <dataset_root> <out_dir> <source_dataset> <source_revision> [--parent SHA256]
       release_check.py check <dataset_root> <out_dir>
       release_check.py diff <dataset_a> <dataset_b>     (prints the dataset diff as JSON)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from symbiont_data.release.diff import diff_datasets  # noqa: E402
from symbiont_data.release.gate import build_release, check_release  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SymbiontData release gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("out")
    b.add_argument("source_dataset")
    b.add_argument("source_revision")
    b.add_argument("--parent", default=None, help="parent manifest SHA-256, if this release derives from one")
    c = sub.add_parser("check")
    c.add_argument("root")
    c.add_argument("out")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "diff":
        print(json.dumps(diff_datasets(a.a, a.b), indent=2, sort_keys=True, default=str))
        return 0
    if a.cmd == "build":
        m = build_release(a.root, a.out, a.source_dataset, a.source_revision, a.parent)
        print(f"built: files={len(m['files'])} manifest_sha256={m['manifest_sha256']}")
        return 0
    issues = check_release(a.root, a.out)
    for i in issues:
        print(f"BLOCK: {i}")
    print("PASS" if not issues else f"FAIL: {len(issues)} issue(s)")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
