"""Lineage DAG of a release: source datasets feeding a chain of transform steps, plus seed and repair actions."""

from __future__ import annotations

import hashlib
import json
from graphlib import CycleError, TopologicalSorter


def build_dag(sources: list[dict], steps: list[dict] = (), seed: int | None = None, repairs: list[str] = ()) -> dict:
    """Each source is {dataset, revision}; each step is {name, params}. Steps chain after all sources, then each other."""
    nodes = [{"id": f"source:{s['dataset']}@{s['revision']}", "kind": "source", **s} for s in sources]
    edges, prev = [], [n["id"] for n in nodes]
    for i, st in enumerate(steps):
        nid = f"step:{i}:{st['name']}"
        nodes.append({"id": nid, "kind": "transform", **st})
        edges += [[p, nid] for p in prev]
        prev = [nid]
    return {"nodes": nodes, "edges": edges, "seed": seed, "repairs": list(repairs)}


def validate_dag(dag) -> list[str]:
    """Every structural problem in a DAG record, as text. Empty list means it is a usable DAG."""
    if not isinstance(dag, dict) or not isinstance(dag.get("nodes"), list) or not isinstance(dag.get("edges"), list):
        return ["lineage DAG malformed: needs nodes and edges lists"]
    ids = [n.get("id") for n in dag["nodes"] if isinstance(n, dict)]
    if len(ids) != len(dag["nodes"]) or not all(isinstance(i, str) for i in ids) or len(set(ids)) != len(ids):
        return ["lineage DAG malformed: node ids must be unique strings"]
    if not any(n.get("kind") == "source" for n in dag["nodes"]):
        return ["lineage DAG has no source node"]
    bad = [e for e in dag["edges"] if not (isinstance(e, list) and len(e) == 2)]
    if bad:
        return [f"lineage DAG malformed edge: {e!r}" for e in bad]
    issues = [f"lineage DAG edge to unknown node: {a} -> {b}" for a, b in dag["edges"] if a not in ids or b not in ids]
    if issues:
        return issues
    preds: dict[str, set[str]] = {i: set() for i in ids}
    for a, b in dag["edges"]:
        preds[b].add(a)
    try:
        TopologicalSorter(preds).prepare()
    except CycleError as e:
        return [f"lineage DAG has a cycle: {' -> '.join(map(str, e.args[1]))}"]
    return []


def lineage_hash(lin: dict) -> str:
    """Hash of a lineage record without its own hash field, canonical JSON, so any edit to it is detected."""
    body = {k: v for k, v in lin.items() if k != "lineage_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
