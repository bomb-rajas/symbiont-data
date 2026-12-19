import itertools

import numpy as np

from symbiont_data.forensics.fault_injection import BUG_TYPES, evaluate, inject, make_corpus
from symbiont_data.ingest.synthetic import make_episode
from symbiont_data.registry import get


def test_easy_corpus_meets_thresholds():
    # easy arm is circular by construction (README): this is a regression guard, not a performance estimate
    corpus = make_corpus(n_episodes=40, n_steps=200, seed=0)
    assert sum(1 for _, _, label in corpus if label is not None) >= 10
    assert {label for _, _, label in corpus if label} == set(BUG_TYPES)
    overall = evaluate(corpus)["overall"]
    assert overall["recall"] >= 0.95
    assert overall["fp"] == 0


def test_hard_inject_quat_swap_is_a_non_identity_reorder():
    emb = get("so101_6dof")
    ep = make_episode(emb, 50, seed=1)
    for s in range(5):
        out = inject(ep, "quat_swap", emb, np.random.default_rng(s), hard=True)
        perm_ok = any(np.array_equal(out["ee_quat"], ep["ee_quat"][:, list(p)])
                      for p in itertools.permutations(range(4)) if list(p) != [0, 1, 2, 3])
        assert perm_ok and not np.array_equal(out["ee_quat"], ep["ee_quat"])


def test_hard_corpus_runs_and_labels_all_bugs():
    corpus = make_corpus(n_episodes=40, n_steps=200, seed=0, hard=True)
    assert {label for _, _, label in corpus if label} == set(BUG_TYPES)
    assert evaluate(corpus)["overall"]["tp"] > 0
