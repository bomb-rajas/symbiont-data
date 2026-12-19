from symbiont_data.forensics.fault_injection import BUG_TYPES, evaluate, make_corpus


def test_small_corpus_meets_smoke_thresholds():
    corpus = make_corpus(n_episodes=40, n_steps=200, seed=0)
    assert sum(1 for _, _, label in corpus if label is not None) >= 10
    assert {label for _, _, label in corpus if label} == set(BUG_TYPES)
    metrics = evaluate(corpus)
    assert metrics["overall"]["recall"] >= 0.9
    assert metrics["overall"]["fpr"] <= 0.05
