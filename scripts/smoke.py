"""End-to-end smoke: generate -> write v3 -> read back -> inject faults -> detect -> report. Deterministic, CPU only."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from symbiont_data.forensics.fault_injection import evaluate, format_table, make_corpus  # noqa: E402
from symbiont_data.ingest.lerobot_v3 import read_v3, write_v3  # noqa: E402
from symbiont_data.ingest.synthetic import make_episode  # noqa: E402
from symbiont_data.registry import get  # noqa: E402

SEED = 0


def roundtrip_check() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for emb_id in ("so101_6dof", "franka_panda_7dof"):
            emb = get(emb_id)
            eps = [make_episode(emb, 200, seed=SEED + s) for s in range(4)]
            root = Path(tmp) / emb_id
            write_v3(root, eps, emb)
            info, back = read_v3(root)
            assert info["codebase_version"] == "v3.0" and len(back) == len(eps)
            for a, b in zip(eps, back):
                assert np.array_equal(a["q"].astype(np.float32), b["q"]), f"roundtrip mismatch in {emb_id}:q"
                for k in ("t", "ee_quat"):
                    assert np.array_equal(a[k], b[k]), f"roundtrip mismatch in {emb_id}:{k}"
            print(f"roundtrip ok: {emb_id} episodes={len(back)} frames={info['total_frames']}")


def _arm(name: str, hard: bool) -> dict:
    corpus = make_corpus(n_episodes=100, n_steps=300, seed=SEED, hard=hard)
    metrics = evaluate(corpus)
    print(f"{name}: {len(corpus)} episodes, {sum(1 for _, _, l in corpus if l)} corrupted, seed={SEED}")
    print(format_table(metrics))
    return metrics["overall"]


def main() -> int:
    roundtrip_check()
    easy = _arm("EASY arm (circular by construction; regression guard)", hard=False)
    assert easy["recall"] >= 0.95, f"easy recall {easy['recall']:.3f} < 0.95"
    assert easy["fp"] == 0, f"easy false positives {easy['fp']} != 0"
    _arm("HARD arm (rotations to 180 deg, 23 quat reorders, 5% joint swing, 1-frame dropouts; not gated)", hard=True)
    print("smoke PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
