import pytest

from controlgraph.cypher_guard import CypherRejected, check_read_only
from controlgraph.retrieval.fusion import rrf
from controlgraph.store.bm25 import tokenize


def test_rrf_rewards_agreement():
    fused = rrf({"a": ["x", "y", "z"], "b": ["y", "x"], "c": ["y"]})
    assert fused[0][0] == "y"
    assert fused[0][2] == {"a": 2, "b": 1, "c": 1}


def test_bm25_tokenizer_keeps_identifiers():
    toks = tokenize("Set P2.04 then run PR-03 on the XD-200 after fault 2")
    assert {"p2.04", "pr-03", "xd-200", "f0002"} <= set(toks)


def test_graph_retrieval_multi_hop(svc):
    r = svc.retriever.retrieve("XD-200 F0001 overcurrent", mode="graph")
    sections = [c.chunk.section for c in r.chunks]
    assert any("F0001" in s for s in sections)
    assert any("PR-03" in s for s in sections), "procedure chunk reached via Cause-RESOLVED_BY->Procedure"


def test_family_filter_and_ambiguity(svc):
    r = svc.retriever.retrieve("What does F0007 mean?", mode="graph")
    assert r.graph.ambiguous == {"F0007": ["XD-200", "XD-700"]}
    r = svc.retriever.retrieve("XD-700 F0007", mode="hybrid")
    assert r.families == ["XD-700"]
    assert all(c.chunk.family == "XD-700" for c in r.chunks)


def test_hybrid_keeps_graph_quota(svc):
    r = svc.retriever.retrieve("XD-200 F0001 cable insulation", mode="hybrid", k=4)
    assert any(c.ranks.get("graph") == 1 for c in r.chunks)


@pytest.mark.parametrize("q", [
    "MATCH (n) DETACH DELETE n",
    "MATCH (n) SET n.x = 1 RETURN n",
    "CREATE (n:X) RETURN n",
    "MATCH (n) RETURN n; MATCH (m) DELETE m",
    "CALL apoc.periodic.iterate('MATCH (n) RETURN n', 'DELETE n', {})",
    "LOAD CSV FROM 'file:///x' AS row RETURN row",
    "USE system SHOW USERS",
    "MATCH (n) FOREACH (x IN [1] | CREATE (:Y)) RETURN n",
])
def test_cypher_guard_rejects_writes(q):
    with pytest.raises(CypherRejected):
        check_read_only(q)


@pytest.mark.parametrize("q", [
    "MATCH (f:FaultCode) RETURN f.id LIMIT 5",
    "MATCH (c:Cause) WHERE c.text CONTAINS 'set' RETURN c.text",          # keyword inside a string literal
    "CALL db.labels() YIELD label RETURN label",
    "MATCH (n) RETURN n.`create` AS c",
])
def test_cypher_guard_allows_reads(q):
    assert check_read_only(q)
