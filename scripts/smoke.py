"""End-to-end smoke: generate -> write v3 -> read back -> inject faults -> detect -> report. Deterministic, CPU only."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from symbiont_data.forensics.fault_injection import evaluate, format_table, make_corpus
from symbiont_data.ingest.lerobot_v3 import read_v3, write_v3
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get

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
                for k in ("t", "q", "ee_quat"):
                    assert np.array_equal(a[k], b[k]), f"roundtrip mismatch in {emb_id}:{k}"
            print(f"roundtrip ok: {emb_id} episodes={len(back)} frames={info['total_frames']}")


def main() -> int:
    roundtrip_check()
    corpus = make_corpus(n_episodes=100, n_steps=300, seed=SEED)
    metrics = evaluate(corpus)
    print(f"corpus: {len(corpus)} episodes, {sum(1 for _, _, l in corpus if l)} corrupted, seed={SEED}")
    print(format_table(metrics))
    o = metrics["overall"]
    assert o["recall"] >= 0.9, f"overall recall {o['recall']:.3f} < 0.9"
    assert o["fpr"] <= 0.05, f"overall FPR {o['fpr']:.3f} > 0.05"
    print("smoke PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
