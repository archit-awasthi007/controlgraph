"""Integration tests against a real Neo4j (docker compose up -d neo4j).

Skipped automatically when Neo4j is not reachable. They use the database
configured in .env and WIPE it, so run them only against the dev container:

    CG_NEO4J_TESTS=1 uv run pytest tests/test_neo4j.py
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("CG_NEO4J_TESTS") != "1", reason="set CG_NEO4J_TESTS=1 to run")


@pytest.fixture(scope="module")
def neo(svc):
    from controlgraph.config import get_settings
    from controlgraph.store.graph import Neo4jGraphStore

    s = get_settings()
    try:
        store = Neo4jGraphStore(s.neo4j_uri, s.neo4j_user, s.neo4j_password, s.neo4j_database)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Neo4j not reachable: {e}")
    store.reset()
    store.upsert(svc.graph.kg)            # same graph the memory store built
    yield store
    store.close()


def test_counts_match_memory_store(neo, svc):
    mem, n4j = svc.graph.stats(), neo.stats()
    for label in ("FaultCode", "Cause", "Procedure", "Parameter", "Chunk"):
        assert n4j[label] == mem[label], label
    assert n4j["relationships"] == mem["relationships"]


def test_fault_cards_match_memory_store(neo, svc):
    a = neo.fault_cards(["XD-200:F0002"])[0]
    b = svc.graph.fault_cards(["XD-200:F0002"])[0]
    assert a["name"] == b["name"]
    assert sorted(c["text"] for c in a["causes"]) == sorted(c["text"] for c in b["causes"])


def test_traversal_and_fulltext(neo):
    assert {"XD-200:F0001", "XD-200:F0004", "XD-200:F0010"} <= set(neo.faults_linked_to(["XD-200:PR-03"]))
    hits = neo.search_entities("braking resistor", ["XD-200"])
    assert any(h[0] == "XD-200:F0007" or h[1] == "Cause" for h in hits)


def test_read_only_cypher(neo):
    rows = neo.run_read_query("MATCH (f:FaultCode {family: 'XD-700'}) RETURN f.code AS code ORDER BY code")
    assert [r["code"] for r in rows][:2] == ["F0001", "F0002"]
    from controlgraph.cypher_guard import CypherRejected

    with pytest.raises(CypherRejected):
        neo.run_read_query("MATCH (n) DETACH DELETE n")


def test_layers_2_and_3_hold_without_the_static_guard(neo):
    """If a write slipped past the regex guard, the planner check and the READ
    transaction must still stop it."""
    import neo4j

    with neo.driver.session(database=neo.db, default_access_mode=neo4j.READ_ACCESS) as s:
        assert s.run("EXPLAIN CREATE (:Hack)").consume().query_type in ("w", "rw")
        with pytest.raises(neo4j.exceptions.ClientError):
            s.execute_read(lambda tx: tx.run("CREATE (:Hack)").consume())
    assert neo.run_read_query("MATCH (h:Hack) RETURN count(h) AS n")[0]["n"] == 0
