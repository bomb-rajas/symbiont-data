import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")  # the demo runs the live MuJoCo cross-check

REPO = Path(__file__).resolve().parents[1]


def test_parity_demo_exits_zero_and_reports_pass():
    r = subprocess.run([sys.executable, "-I", str(REPO / "scripts/parity_demo.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "parity demo PASS" in r.stdout and "planted: URDF joint_3 axis sign flipped: pass=False offenders=['joint:joint_3']" in r.stdout
