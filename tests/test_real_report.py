import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/real_data_report.py"


def test_report_absent_data_exits_zero(tmp_path):
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(tmp_path / "missing")], capture_output=True, text=True)
    assert r.returncode == 0
    assert r.stdout.strip() == "data not found: download steps in README"


def test_report_present_data_if_downloaded():
    if not (REPO / "data/svla_so101_pickplace/meta/info.json").is_file():
        pytest.skip("data/svla_so101_pickplace not downloaded (see README 'Real data')")
    r = subprocess.run([sys.executable, "-I", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "episodes=50 frames=11939" in r.stdout
    assert "rad expectation violated" in r.stdout
    assert "degree expectation not violated" in r.stdout
    assert "ambiguous: degrees vs normalized range (+-100)" in r.stdout
    assert "shoulder_lift action=12" in r.stdout and "elbow_flex action=58" in r.stdout
