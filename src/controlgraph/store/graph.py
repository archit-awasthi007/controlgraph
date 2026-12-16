"""Graph stores: Neo4j (production) and an in-memory/JSON twin (no-Docker mode, tests).

Both expose the same small, retrieval-oriented API, so the retriever, agent,
API and MCP server never know which one they talk to:

    upsert(kg)                 write a KnowledgeGraph (idempotent MERGE semantics)
    families()                 equipment families present
    search_entities(text)      full-text entity lookup -> [(id, label, score)]
    nodes_by_ids(ids)          existence check for identifier-based linking
    faults_linked_to(ids)      walk HAS_CAUSE/RESOLVED_BY/REFERS_TO/ADJUSTS backwards
    fault_cards(ids)           fault -> causes -> actions/procedures -> parameters
    run_read_query(cypher)     read-only Cypher (Neo4j only)
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..cypher_guard import CypherRejected, check_read_only
from ..ingest.normalize import KnowledgeGraph

ENTITY_LABELS = ("FaultCode", "Cause", "Procedure", "Parameter")
NODE_LABELS = ("Equipment", "Manual", "Chunk", *ENTITY_LABELS)
MAIN_LABEL = "[l IN labels({v}) WHERE l <> 'Entity'][0]"
LINK_TYPES = ("HAS_CAUSE", "RESOLVED_BY", "REFERS_TO", "ADJUSTS")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("a an and are as at be by for from how i in is it of on or the to what when which why with my do does can should".split())


def _words(t: str) -> list[str]:
    return [w for w in _WORD.findall(t.lower()) if w not in _STOP and len(w) > 2]


class MemoryGraphStore:
    """Whole graph in a JSON file. Fine for thousands of nodes; no Cypher."""

    backend = "memory"

    def __init__(self, path: Path):
        self.path = path
        self.kg = KnowledgeGraph.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else KnowledgeGraph()
        self._index()

    def _index(self):
        self.out: dict[str, list] = defaultdict(list)
        self.inc: dict[str, list] = defaultdict(list)
        for r in self.kg.rels.values():
            self.out[r.src].append(r)
            self.inc[r.dst].append(r)

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.kg.to_dict()), encoding="utf-8")

    # -- write ------------------------------------------------------------
    def reset(self):
        self.kg = KnowledgeGraph()
        self._index()
        self._save()

    def upsert(self, kg: KnowledgeGraph):
        self.kg.merge(kg)
        self._index()
        self._save()

    # -- read -------------------------------------------------------------
    def families(self) -> list[str]:
        return sorted(n.id for n in self.kg.nodes.values() if n.label == "Equipment")

    def stats(self) -> dict:
        return {"backend": self.backend, **self.kg.counts()}

    def nodes_by_ids(self, ids: list[str]) -> list[str]:
        return [i for i in ids if i in self.kg.nodes]

    def fault_ids(self) -> list[str]:
        return sorted(n.id for n in self.kg.nodes.values() if n.label == "FaultCode")

    def _entity_words(self, n) -> set[str]:
        return set(_words(" ".join(str(n.props.get(k, "")) for k in ("name", "text", "title"))))

    def search_entities(self, text: str, families: list[str] | None = None, limit: int = 8) -> list[tuple[str, str, float]]:
        """IDF-weighted word overlap, a small stand-in for Lucene scoring in the
        Neo4j full-text index. Generic words ("motor", "drive") occur in dozens of
        entities and contribute little; rare component words ("resistor",
        "encoder") dominate. Still lexical: it cannot bridge synonyms, which is why
        lexical-only links get a lower weight in the hybrid fusion."""
        ents = [n for n in self.kg.nodes.values() if n.label in ENTITY_LABELS
                and not (n.label == "Procedure" and n.props.get("kind") == "inline")]
        words = {n.id: self._entity_words(n) for n in ents}
        df: dict[str, int] = defaultdict(int)
        for ws in words.values():
            for w in ws:
                df[w] += 1
        idf = {w: math.log(1 + len(ents) / c) for w, c in df.items()}
        q = set(_words(text))
        hits = []
        for n in ents:
            if families and n.props.get("family") not in families:
                continue
            ent = words[n.id]
            overlap = q & ent
            score = sum(idf[w] for w in overlap) / math.sqrt(len(ent) or 1)
            if overlap and (len(overlap) >= 2 or len(ent) == 1) and score >= 1.5:
                hits.append((n.id, n.label, score))
        hits.sort(key=lambda h: -h[2])
        return hits[:limit]

    def faults_linked_to(self, ids: list[str], max_hops: int = 3) -> list[str]:
        found: list[str] = []
        for start in ids:
            frontier, seen = {start}, {start}
            for _ in range(max_hops + 1):
                for nid in frontier:
                    n = self.kg.nodes.get(nid)
                    if n and n.label == "FaultCode" and nid not in found:
                        found.append(nid)
                nxt = {r.src for nid in frontier for r in self.inc[nid] if r.type in LINK_TYPES} - seen
                seen |= nxt
                frontier = nxt
        return found

    def _p(self, nid: str, *keys: str) -> dict:
        n = self.kg.nodes[nid]
        d = {"id": nid, "chunk_ids": sorted(n.chunk_ids)}
        d.update({k: n.props.get(k) for k in keys})
        return d

    def fault_cards(self, ids: list[str]) -> list[dict]:
        cards = []
        for fid in ids:
            if fid not in self.kg.nodes:
                continue
            card = self._p(fid, "family", "code", "name", "severity", "description", "defined_in")
            card["causes"] = []
            for r in self.out[fid]:
                if r.type != "HAS_CAUSE":
                    continue
                cause = self._p(r.dst, "text")
                cause["actions"] = []
                for rb in self.out[r.dst]:
                    if rb.type != "RESOLVED_BY":
                        continue
                    proc = self._p(rb.dst, "title", "kind", "steps", "defined_in")
                    proc["refers"] = [self._p(x.dst, "title", "steps", "defined_in") for x in self.out[rb.dst] if x.type == "REFERS_TO"]
                    proc["adjusts"] = [self._p(x.dst, "name", "description", "defined_in") for x in self.out[rb.dst] if x.type == "ADJUSTS"]
                    cause["actions"].append({"action": rb.props.get("action"), "procedure": proc})
                card["causes"].append(cause)
            cards.append(card)
        return cards

    def run_read_query(self, cypher: str, params: dict | None = None) -> list[dict]:
        raise CypherRejected("Cypher needs the Neo4j backend (CG_GRAPH_BACKEND=neo4j)")

    def close(self):
        pass


class Neo4jGraphStore:
    backend = "neo4j"

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j",
                 row_limit: int = 200, timeout_s: float = 5.0):
        import neo4j

        self._neo4j = neo4j
        self.driver = neo4j.GraphDatabase.driver(uri, auth=(user, password))
        self.driver.verify_connectivity()
        self.db, self.row_limit, self.timeout_s = database, row_limit, timeout_s

    def close(self):
        self.driver.close()

    def _q(self, cypher: str, write: bool = False, **params) -> list[dict]:
        routing = self._neo4j.RoutingControl.WRITE if write else self._neo4j.RoutingControl.READ
        recs, _, _ = self.driver.execute_query(cypher, params, database_=self.db, routing_=routing)
        return [r.data() for r in recs]

    # -- schema & write ---------------------------------------------------
    # Every node also gets the secondary label :Entity with a uniqueness
    # constraint on id. Relationship loading and id lookups can then use
    # MATCH (n:Entity {id: ...}) (an index seek) instead of a label-less
    # MATCH ({id: ...}), which would scan every node in the database.
    def ensure_schema(self):
        self._q("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE", write=True)
        self._q(
            "CREATE FULLTEXT INDEX entity_text IF NOT EXISTS FOR (n:FaultCode|Cause|Procedure|Parameter) "
            "ON EACH [n.name, n.text, n.title, n.description, n.code]",
            write=True,
        )
        self._q("CALL db.awaitIndexes(60)", write=True)

    def reset(self):
        self._q("MATCH (n) DETACH DELETE n", write=True)
        self.ensure_schema()

    def upsert(self, kg: KnowledgeGraph, batch: int = 500):
        self.ensure_schema()
        merge_ids = "[x IN coalesce({v}.chunk_ids, []) WHERE NOT x IN row.chunk_ids] + row.chunk_ids"
        by_label: dict[str, list] = defaultdict(list)
        for n in kg.nodes.values():
            by_label[n.label].append({"id": n.id, "props": n.props, "chunk_ids": sorted(n.chunk_ids)})
        for label, rows in by_label.items():
            # labels cannot be query parameters, hence the allow-listed f-string
            assert label in NODE_LABELS, label
            for i in range(0, len(rows), batch):
                self._q(
                    f"UNWIND $rows AS row MERGE (n:Entity {{id: row.id}}) SET n:{label} SET n += row.props, "
                    f"n.chunk_ids = {merge_ids.format(v='n')}",
                    write=True, rows=rows[i : i + batch],
                )
        by_type: dict[str, list] = defaultdict(list)
        for r in kg.rels.values():
            by_type[r.type].append({"src": r.src, "dst": r.dst, "props": r.props, "chunk_ids": sorted(r.chunk_ids)})
        for rtype, rows in by_type.items():
            assert re.fullmatch(r"[A-Z_]+", rtype), rtype
            for i in range(0, len(rows), batch):
                self._q(
                    "UNWIND $rows AS row MATCH (a:Entity {id: row.src}) MATCH (b:Entity {id: row.dst}) "
                    f"MERGE (a)-[r:{rtype}]->(b) SET r += row.props, r.chunk_ids = {merge_ids.format(v='r')}",
                    write=True, rows=rows[i : i + batch],
                )

    # -- read ---------------------------------------------------------------
    def families(self) -> list[str]:
        return [r["id"] for r in self._q("MATCH (e:Equipment) RETURN e.id AS id ORDER BY id")]

    def stats(self) -> dict:
        rows = self._q(f"MATCH (n) RETURN {MAIN_LABEL.format(v='n')} AS label, count(*) AS c")
        rels = self._q("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
        return {"backend": self.backend, **{r["label"]: r["c"] for r in rows}, "relationships": rels}

    def fault_ids(self) -> list[str]:
        return [r["id"] for r in self._q("MATCH (f:FaultCode) RETURN f.id AS id ORDER BY id")]

    def nodes_by_ids(self, ids: list[str]) -> list[str]:
        return [r["id"] for r in self._q("MATCH (n:Entity) WHERE n.id IN $ids RETURN n.id AS id", ids=ids)]

    def search_entities(self, text: str, families: list[str] | None = None, limit: int = 8) -> list[tuple[str, str, float]]:
        words = _words(text)
        if not words:
            return []
        lucene = " OR ".join(words)                      # only [a-z0-9] -> no Lucene escaping issues
        rows = self._q(
            "CALL db.index.fulltext.queryNodes('entity_text', $q) YIELD node, score "
            "WHERE ($fams = [] OR node.family IN $fams) AND coalesce(node.kind, '') <> 'inline' "
            f"RETURN node.id AS id, {MAIN_LABEL.format(v='node')} AS label, score LIMIT $limit",
            q=lucene, fams=families or [], limit=limit * 3,
        )
        if not rows:
            return []
        top = rows[0]["score"]
        return [(r["id"], r["label"], r["score"]) for r in rows if r["score"] >= 0.5 * top][:limit]

    def faults_linked_to(self, ids: list[str], max_hops: int = 3) -> list[str]:
        if not ids:
            return []
        rows = self._q(
            "UNWIND range(0, size($ids) - 1) AS i MATCH (n:Entity {id: $ids[i]}) "
            f"MATCH (f:FaultCode)-[:{'|'.join(LINK_TYPES)}*0..{int(max_hops)}]->(n) "
            "RETURN f.id AS id, min(i) AS pos ORDER BY pos, id",
            ids=ids,
        )
        return [r["id"] for r in rows]

    def fault_cards(self, ids: list[str]) -> list[dict]:
        rows = self._q(
            """
            UNWIND $ids AS fid
            MATCH (f:FaultCode {id: fid})
            OPTIONAL MATCH (f)-[:HAS_CAUSE]->(c:Cause)
            OPTIONAL MATCH (c)-[rb:RESOLVED_BY]->(p:Procedure)
            OPTIONAL MATCH (p)-[:REFERS_TO]->(np:Procedure)
            OPTIONAL MATCH (p)-[:ADJUSTS]->(prm:Parameter)
            WITH fid, f, c, rb, p,
                 collect(DISTINCT np{.id, .title, .steps, .chunk_ids, .defined_in}) AS refers,
                 collect(DISTINCT prm{.id, .name, .description, .chunk_ids, .defined_in}) AS adjusts
            WITH fid, f, c, collect(CASE WHEN p IS NULL THEN NULL ELSE
                 {action: rb.action, procedure: p{.id, .title, .kind, .steps, .chunk_ids, .defined_in,
                                                 refers: refers, adjusts: adjusts}} END) AS actions
            WITH fid, f, collect(CASE WHEN c IS NULL THEN NULL ELSE c{.id, .text, .chunk_ids, actions: actions} END) AS causes
            RETURN f{.id, .family, .code, .name, .severity, .description, .chunk_ids, .defined_in, causes: causes} AS card
            """,
            ids=ids,
        )
        order = {fid: i for i, fid in enumerate(ids)}
        return sorted((r["card"] for r in rows), key=lambda c: order.get(c["id"], 99))

    def run_read_query(self, cypher: str, params: dict | None = None) -> list[dict[str, Any]]:
        neo4j = self._neo4j
        q = check_read_only(cypher)                                       # layer 1: static
        with self.driver.session(database=self.db, default_access_mode=neo4j.READ_ACCESS) as s:
            plan = s.run(f"EXPLAIN {q}", params or {}).consume()           # layer 2: planner says read-only?
            if plan.query_type != "r":
                raise CypherRejected(f"query type '{plan.query_type}' is not read-only")

            @neo4j.unit_of_work(timeout=self.timeout_s)                    # layer 4: timeout
            def work(tx):
                res = tx.run(q, params or {})
                return [r.data() for r in res.fetch(self.row_limit)]       # layer 4: row cap

            return s.execute_read(work)                                    # layer 3: READ transaction


def get_graph_store(settings) -> MemoryGraphStore | Neo4jGraphStore:
    if settings.graph_backend == "memory":
        return MemoryGraphStore(settings.data_dir / "graph.json")
    return Neo4jGraphStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password,
                           settings.neo4j_database, settings.cypher_row_limit, settings.cypher_timeout_s)
