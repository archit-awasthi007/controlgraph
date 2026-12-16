"""Static checks for user/LLM-supplied Cypher before it reaches Neo4j.

Read-only access is enforced in depth, because Neo4j Community Edition has no
role-based access control (read-only *users* are an Enterprise feature):

  1. this static check   - rejects write clauses, admin commands, multi-statements,
                           cross-database USE and non-allow-listed procedures;
  2. EXPLAIN plan check  - Neo4j itself classifies the query; anything but 'r'
                           (read-only) is rejected (see Neo4jGraphStore);
  3. READ transaction    - executed via execute_read / READ routing, so the
                           server refuses writes even if 1 and 2 were bypassed;
  4. timeout + row cap   - stop expensive traversals from hogging the database.

Layer 1 alone is not a security boundary (regexes can be fooled), it is a fast,
explainable first filter that gives the LLM a helpful error message.
"""
from __future__ import annotations

import re

WRITE = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV|GRANT|DENY|REVOKE|"
    r"ALTER|RENAME|ENABLE|DISABLE|START\s+DATABASE|STOP\s+DATABASE|TERMINATE|USE|IMPORT)\b",
    re.I,
)
CALL_PROC = re.compile(r"\bCALL\s+([A-Za-z_][\w.]*)\s*\(", re.I)
ALLOWED_PROCEDURES = {
    "db.labels", "db.relationshiptypes", "db.propertykeys",
    "db.schema.visualization", "db.schema.nodetypeproperties", "db.schema.reltypeproperties",
    "db.index.fulltext.querynodes",
}


class CypherRejected(ValueError):
    pass


def _strip_literals(q: str) -> str:
    q = re.sub(r"//[^\n]*", " ", q)
    q = re.sub(r"/\*.*?\*/", " ", q, flags=re.S)
    q = re.sub(r"'(?:\\.|[^'\\])*'", "''", q)
    q = re.sub(r'"(?:\\.|[^"\\])*"', '""', q)
    q = re.sub(r"`[^`]*`", "``", q)          # backticked names like `SET` are identifiers
    return q


def check_read_only(query: str) -> str:
    q = query.strip().rstrip(";").strip()
    if not q:
        raise CypherRejected("empty query")
    bare = _strip_literals(q)
    if ";" in bare:
        raise CypherRejected("multiple statements are not allowed")
    if m := WRITE.search(bare):
        raise CypherRejected(f"write/admin clause '{m.group(1).upper()}' is not allowed; this endpoint is read-only")
    for proc in CALL_PROC.findall(bare):
        if proc.lower() not in ALLOWED_PROCEDURES:
            raise CypherRejected(f"procedure '{proc}' is not on the read-only allow-list")
    if re.match(r"^\s*(EXPLAIN|PROFILE)\b", bare, re.I):
        raise CypherRejected("EXPLAIN/PROFILE are added by the server, submit the plain query")
    return q
