import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from symbiont_data.release.gate import build_release, check_release

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/release_check.py"
REAL = REPO / "data/svla_so101_pickplace"
SOURCE = "lerobot/svla_so101_pickplace"
REV = "f641879e22172be7e8161d5e6c1503c2d2feb657"  # commit hash on line 1 of the HF cache *.metadata files

needs_data = pytest.mark.skipif(not (REAL / "meta/info.json").is_file(),
                                reason="data/svla_so101_pickplace not downloaded (see README 'Real data')")


@needs_data
def test_real_release_passes_and_one_byte_flip_blocks(tmp_path):
    out = tmp_path / "rel"
    build_release(REAL, out, SOURCE, REV)
    assert check_release(REAL, out) == []
    copy = tmp_path / "copy"
    shutil.copytree(REAL, copy, ignore=shutil.ignore_patterns(".cache"))
    p = copy / "data/chunk-000/file-000.parquet"
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0x01
    p.write_bytes(bytes(b))
    assert check_release(copy, out) == ["changed: data/chunk-000/file-000.parquet"]
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), "check", str(copy), str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and "BLOCK: changed: data/chunk-000/file-000.parquet" in r.stdout
