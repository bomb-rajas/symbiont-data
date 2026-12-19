"""Run the seeded fault-injection benchmark, print the confusion table, write assets/forensics_confusion.png."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from symbiont_data.forensics.fault_injection import BUG_TYPES, evaluate, format_table, make_corpus  # noqa: E402

SEED = 0


def plot(metrics: dict, path: Path, arm: str) -> None:
    rows = list(metrics["per_bug"].items()) + [("OVERALL", metrics["overall"])]
    cell = [[f"{m['tp']}", f"{m['fp']}", f"{m['fn']}", f"{m['tn']}",
             f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}", f"{m['fpr']:.3f}"] for _, m in rows]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    table = ax.table(
        cellText=cell,
        rowLabels=[n for n, _ in rows],
        colLabels=["TP", "FP", "FN", "TN", "precision", "recall", "F1", "FPR"],
        loc="center",
    )
    table.scale(1, 1.6)
    ax.set_title(f"Fault-injection benchmark, {arm} arm (seed={SEED}, {len(BUG_TYPES)} bug types)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for arm, hard, name in (("easy", False, "forensics_confusion.png"), ("hard", True, "forensics_confusion_hard.png")):
        corpus = make_corpus(n_episodes=100, n_steps=300, seed=SEED, hard=hard)
        metrics = evaluate(corpus)
        print(f"{arm} arm: {len(corpus)} episodes, {sum(1 for _, _, l in corpus if l)} corrupted, seed={SEED}")
        print(format_table(metrics))
        out = ROOT / "assets" / name
        plot(metrics, out, arm)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
