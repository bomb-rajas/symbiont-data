import subprocess
import sys
from pathlib import Path

from symbiont_data.ingest.lerobot_v3 import write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/multi_dataset_report.py"


def _run(*args):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True)


def test_absent_dir_exits_zero(tmp_path):
    r = _run(str(tmp_path / "missing"))
    assert r.returncode == 0 and r.stdout.strip() == "no datasets found: download steps in README"


def test_table_has_one_row_per_dataset(tmp_path):
    emb = get("so101_6dof")
    for name, n in (("alpha", 3), ("beta", 2)):
        write_v3(tmp_path / name, [make_episode(emb, 30, seed=s) for s in range(n)], emb)
    r = _run(str(tmp_path))
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[0].startswith("| dataset |") and set(lines[1].replace("|", "")) <= {"-"}
    rows = [ln for ln in lines[2:]]
    assert [ln.split("|")[1].strip() for ln in rows] == ["alpha", "beta"]
    assert all(ln.count("|") == lines[0].count("|") for ln in rows)  # 14 columns each
