from symbiont_data.release.lineage import build_dag, lineage_hash, validate_dag
from symbiont_data.release.manifest import lineage


def test_linear_chain_from_two_sources_is_valid():
    dag = build_dag([{"dataset": "a", "revision": "1"}, {"dataset": "b", "revision": "2"}],
                    steps=[{"name": "merge", "params": {}}, {"name": "norm", "params": {}}], seed=0)
    assert validate_dag(dag) == []
    assert len(dag["edges"]) == 2 + 1  # both sources feed step 0, step 0 feeds step 1
    assert dag["nodes"][2]["id"] == "step:0:merge"


def test_cycle_and_unknown_node_are_reported():
    dag = build_dag([{"dataset": "a", "revision": "1"}], steps=[{"name": "x", "params": {}}])
    dag["edges"].append([dag["nodes"][1]["id"], dag["nodes"][0]["id"]])
    assert validate_dag(dag)[0].startswith("lineage DAG has a cycle")
    bad = build_dag([{"dataset": "a", "revision": "1"}])
    bad["edges"].append(["source:a@1", "ghost"])
    assert validate_dag(bad) == ["lineage DAG edge to unknown node: source:a@1 -> ghost"]


def test_missing_source_and_malformed_are_reported():
    assert validate_dag(build_dag([], steps=[{"name": "x", "params": {}}])) == ["lineage DAG has no source node"]
    assert validate_dag({"nodes": "x"}) == ["lineage DAG malformed: needs nodes and edges lists"]


def test_lineage_hash_changes_with_any_field_and_ignores_its_own_field():
    lin = lineage("src/x", "rev1", steps=[{"name": "s", "params": {}}], seed=1)
    assert lin["lineage_sha256"] == lineage_hash(lin)
    assert lineage_hash({**lin, "source_revision": "rev2"}) != lin["lineage_sha256"]
    assert lineage("src/x", "rev1", steps=[{"name": "s", "params": {}}], seed=1)["dag"] == lin["dag"]


def test_validate_dag_reports_malformed_input_instead_of_raising():
    good = build_dag([{"dataset": "a", "revision": "1"}], steps=[{"name": "x", "params": {}}])
    cases = [
        {**good, "edges": [["source:a@1"]]},  # edge is not a pair
        {**good, "edges": [["source:a@1", "step:0:x", "extra"]]},
        {**good, "edges": ["ab"]},
        {**good, "edges": [None]},
        {**good, "nodes": [{"id": ["unhashable"], "kind": "source"}], "edges": []},  # unhashable node id
        {**good, "nodes": [{"id": 3, "kind": "source"}], "edges": []},  # non-string node id
        {**good, "nodes": [good["nodes"][0], "not a dict"]},
    ]
    for dag in cases:
        issues = validate_dag(dag)
        assert issues and all(isinstance(i, str) for i in issues), dag
