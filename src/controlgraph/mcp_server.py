"""MCP server exposing ControlGraph to Claude Desktop, Cursor and other MCP clients.

Tools
  troubleshoot(question, thread_id)   full agent turn with memory + citations
  search_manuals(query, mode, k)      raw hybrid retrieval
  get_fault(code, family)             structured fault card from the graph
  list_equipment()                    families + graph statistics
  graph_schema()                      labels/relationships, to help write Cypher
  run_cypher(query)                   READ-ONLY Cypher (4-layer guard, see cypher_guard.py)

Transport: stdio (what Claude Desktop/Cursor spawn). With stdio, stdout *is* the
protocol channel, so nothing may print to stdout: all logging goes to stderr.

Run:  uv --directory <repo> run controlgraph-mcp
      (or `mcp dev src/controlgraph/mcp_server.py` for the MCP Inspector)
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

# MCP clients start servers from their own working directory. Anchor relative
# paths (.env, ./data) to the repository so the server finds its indexes.
PROJECT_ROOT = Path(os.environ.get("CG_HOME", Path(__file__).resolve().parents[2]))
os.chdir(PROJECT_ROOT)

from .agent.graph import sqlite_checkpointer  # noqa: E402
from .cypher_guard import CypherRejected  # noqa: E402
from .ingest.normalize import norm_fault_code  # noqa: E402
from .retrieval.graph_retriever import render_card  # noqa: E402
from .services import Services  # noqa: E402

server = MCPServer(
    name="controlgraph",
    instructions=(
        "ControlGraph answers troubleshooting questions about industrial drives from their manuals. "
        "Prefer `troubleshoot` for questions; it keeps conversation memory per thread_id. "
        "Use `get_fault` for a precise fault-code lookup and `run_cypher` (read-only) for "
        "aggregate questions over the knowledge graph; call `graph_schema` first."
    ),
)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)

_svc: Services | None = None
_agent = None


def svc() -> Services:
    global _svc
    if _svc is None:
        _svc = Services()
    return _svc


def agent():
    global _agent
    if _agent is None:
        _agent = svc().agent(checkpointer=sqlite_checkpointer(svc().settings.state_dir / "checkpoints.sqlite"))
    return _agent


@server.tool(annotations=READ_ONLY)
def troubleshoot(question: str, thread_id: str = "mcp-default") -> dict:
    """Ask the troubleshooting agent. Reuse the same thread_id for follow-up questions
    (e.g. "I already did that, what next?") so it remembers the fault being worked on."""
    from langchain_core.messages import HumanMessage

    out = agent().invoke({"messages": [HumanMessage(question)]}, {"configurable": {"thread_id": thread_id}})
    return {"answer": out["answer"], "citations": out.get("citations", []),
            "active_faults": out.get("active_faults", []), "thread_id": thread_id}


@server.tool(annotations=READ_ONLY)
def search_manuals(query: str, mode: str = "hybrid", k: int = 6) -> dict:
    """Retrieve manual chunks. mode: hybrid | graph | bm25 | vector. Returns graph facts and chunks with page citations."""
    k = max(1, min(int(k), 20))
    r = svc().retriever.retrieve(query, mode=mode, k=k).to_dict()
    for c in r["chunks"]:
        c["text"] = c["text"][:1500]
    return r


@server.tool(annotations=READ_ONLY)
def get_fault(code: str, family: str) -> dict:
    """Structured fault card: causes -> corrective actions -> procedures/parameters, with chunk provenance.
    code like 'F0002' or 'F2'; family like 'XD-200' (see list_equipment)."""
    cards = svc().graph.fault_cards([f"{family.upper()}:{norm_fault_code(code)}"])
    if not cards:
        return {"error": f"no fault {code} for {family}", "families": svc().graph.families()}
    text, cids = render_card(cards[0])
    return {"text": text, "chunk_ids": cids, "card": cards[0]}


@server.tool(annotations=READ_ONLY)
def list_equipment() -> dict:
    """Equipment families in the knowledge graph plus node/relationship counts."""
    return {"families": svc().graph.families(), "stats": svc().graph.stats()}


@server.tool(annotations=READ_ONLY)
def graph_schema() -> str:
    """Graph schema for writing Cypher queries."""
    return (
        "Nodes (all also carry label :Entity, key property `id`, and `chunk_ids` provenance):\n"
        "  (:Equipment {id})  (:Manual {id,title})  (:Chunk {id,text,section,page_start,page_end,family})\n"
        "  (:FaultCode {id:'XD-200:F0002', code, name, severity, description, family})\n"
        "  (:Cause {id, text, family})  (:Procedure {id, title, kind:'named'|'inline', steps:[str], family})\n"
        "  (:Parameter {id:'XD-200:P2.04', name, description, family})\n"
        "Relationships:\n"
        "  (Equipment)-[:HAS_FAULT]->(FaultCode)-[:HAS_CAUSE]->(Cause)-[:RESOLVED_BY {action}]->(Procedure)\n"
        "  (Procedure)-[:REFERS_TO]->(Procedure)  (Procedure)-[:ADJUSTS]->(Parameter)\n"
        "  (entity)-[:MENTIONED_IN]->(Chunk)-[:PART_OF]->(Manual)<-[:DOCUMENTED_IN]-(Equipment)\n"
        "Example: MATCH (f:FaultCode)-[:HAS_CAUSE]->(c:Cause)<-[:HAS_CAUSE]-(g:FaultCode) "
        "WHERE f.id < g.id RETURN f.id, g.id, c.text"
    )


@server.tool(annotations=READ_ONLY)
def run_cypher(query: str) -> dict:
    """Run a READ-ONLY Cypher query (writes, admin commands and non-allow-listed procedures are rejected;
    max 200 rows, 5 s timeout). Requires the Neo4j backend."""
    try:
        return {"rows": svc().graph.run_read_query(query)}
    except CypherRejected as e:
        return {"error": str(e)}
    except Exception as e:  # Cypher syntax errors etc. -> message the LLM can act on
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
