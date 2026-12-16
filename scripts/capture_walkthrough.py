"""Capture real outputs of every pipeline step into docs/walkthrough_outputs.json.

Used to fill docs/controlgraph_walkthrough.html with genuine (not hand-written)
outputs. Runs offline (no LLM) so the outputs are reproducible.

    uv run python scripts/capture_walkthrough.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CG_LLM_PROVIDER", "none")

from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from controlgraph.cypher_guard import CypherRejected, check_read_only  # noqa: E402
from controlgraph.ingest.chunking import chunk_manual  # noqa: E402
from controlgraph.ingest.extract import RuleExtractor  # noqa: E402
from controlgraph.ingest.pdf import parse_pdf  # noqa: E402
from controlgraph.retrieval.graph_retriever import render_card  # noqa: E402
from controlgraph.services import Services  # noqa: E402

out: dict = {}
pdf = Path("data/manuals/xd200.pdf")

import pymupdf  # noqa: E402

with pymupdf.open(pdf) as doc:
    raw = doc[1].get_text("text", sort=True).splitlines()
out["raw_page"] = "\n".join(raw[:6] + ["..."] + raw[-3:])

manual = parse_pdf(pdf)
out["parsed"] = {"family": manual.family, "title": manual.title, "lines": len(manual.lines),
                 "sample": [f"p{l.page}: {l.text[:110]}" for l in manual.lines[30:38]]}

chunks = chunk_manual(manual)
out["chunks"] = [{"id": c.id, "kind": c.kind, "pages": f"{c.page_start}-{c.page_end}", "section": c.section}
                 for c in chunks]
f2 = next(c for c in chunks if "F0002" in c.section)
out["chunk_text"] = f2.text
out["extraction"] = RuleExtractor().extract(f2).model_dump()

svc = Services()
out["stats"] = svc.graph.stats()
card = svc.graph.fault_cards(["XD-200:F0002"])[0]
out["fault_card"] = render_card(card)[0]

for q, mode in [("XD-200 F0001 cable insulation", "hybrid")]:
    r = svc.retriever.retrieve(q, mode=mode)
    out["retrieval"] = {"query": q, "families": r.families, "linked_by": r.graph.linked_by,
                        "rows": [{"id": s.chunk.id, "section": s.chunk.section, "ranks": {k: v for k, v in s.ranks.items() if k != "rrf_score"},
                                  "rerank": round(s.score, 2)} for s in r.chunks]}
out["modes"] = {}
for mode in ("vector", "bm25", "graph", "hybrid"):
    r = svc.retriever.retrieve("Which XD-200 faults can be caused by insulation failure in the motor cable?", mode=mode)
    out["modes"][mode] = [s.chunk.section for s in r.chunks]

app = svc.agent(checkpointer=InMemorySaver())
turns = []
for tid, q in [("a", "What does F0007 mean?"), ("a", "XD-700"),
               ("b", "My XD-200 trips with F0002 when the conveyor stops"),
               ("b", "I already increased the deceleration time but it still trips. What next?")]:
    o = app.invoke({"messages": [HumanMessage(q)]}, {"configurable": {"thread_id": tid}})
    turns.append({"q": q, "standalone": o["standalone"], "families": o["families"],
                  "active_faults": o["active_faults"], "tried": o["tried_actions"], "answer": o["answer"],
                  "citations": o["citations"][:3]})
out["agent"] = turns

guard = []
for q in ["MATCH (f:FaultCode) RETURN f.id LIMIT 5", "MATCH (n) DETACH DELETE n",
          "CALL apoc.meta.graph()", "MATCH (c:Cause) WHERE c.text CONTAINS 'set' RETURN c.text"]:
    try:
        check_read_only(q)
        guard.append({"query": q, "result": "allowed"})
    except CypherRejected as e:
        guard.append({"query": q, "result": f"rejected: {e}"})
out["guard"] = guard
try:
    out["cypher"] = svc.graph.run_read_query(
        "MATCH (f:FaultCode)-[:HAS_CAUSE]->(c:Cause)<-[:HAS_CAUSE]-(g:FaultCode) WHERE f.id < g.id "
        "RETURN f.id AS fault_a, g.id AS fault_b, c.text AS shared_cause")
except CypherRejected as e:
    out["cypher"] = str(e)

res = Path("eval/results/summary.json")
if res.exists():
    out["bench"] = json.loads(res.read_text(encoding="utf-8"))
svc.close()
Path("docs/walkthrough_outputs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote docs/walkthrough_outputs.json")
