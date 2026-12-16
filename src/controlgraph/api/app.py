"""FastAPI service.

    GET  /health                 liveness + backend info
    GET  /stats                  graph statistics
    POST /ingest                 ingest PDFs already present under data/manuals
    POST /search                 retrieval only (choose mode)
    POST /chat                   agent turn; thread_id gives persistent memory
    GET  /chat/{thread_id}       conversation state (summary, active faults, messages)
    GET  /faults/{family}/{code} fault card straight from the graph
    POST /cypher                 read-only Cypher (Neo4j backend)

Run:  uvicorn controlgraph.api.app:app --reload
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from ..agent.graph import sqlite_checkpointer
from ..cypher_guard import CypherRejected
from ..ingest.normalize import norm_fault_code
from ..retrieval.graph_retriever import render_card
from ..services import Services

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    svc = Services()
    state["svc"] = svc
    state["agent"] = svc.agent(checkpointer=sqlite_checkpointer(svc.settings.state_dir / "checkpoints.sqlite"))
    yield
    svc.close()


app = FastAPI(title="ControlGraph", version="0.1.0", lifespan=lifespan)


class SearchIn(BaseModel):
    query: str
    mode: str = Field("hybrid", pattern="^(vector|bm25|graph|hybrid)$")
    k: int | None = Field(None, ge=1, le=50)


class ChatIn(BaseModel):
    message: str
    thread_id: str = "default"
    mode: str = Field("hybrid", pattern="^(vector|bm25|graph|hybrid)$")


class CypherIn(BaseModel):
    query: str
    params: dict = {}


class IngestIn(BaseModel):
    files: list[str] = Field(default_factory=list, description="file names under data/manuals; empty = all")
    reset: bool = False
    extractor: str = Field("auto", pattern="^(auto|rules|llm|hybrid)$")


@app.get("/health")
def health():
    s = state["svc"].settings
    return {"status": "ok", "graph_backend": s.graph_backend, "llm": s.llm_provider if s.llm_enabled else "offline",
            "embedder": s.embedder, "reranker": s.reranker}


@app.get("/stats")
def stats():
    return state["svc"].graph.stats()


@app.post("/ingest")
def ingest_endpoint(body: IngestIn):
    from ..ingest.pipeline import ingest

    svc = state["svc"]
    root = (svc.settings.data_dir / "manuals").resolve()
    files = [root / f for f in body.files] if body.files else sorted(root.glob("*.pdf"))
    for f in files:   # never read outside data/manuals
        if root not in f.resolve().parents or not f.exists():
            raise HTTPException(400, f"not found under data/manuals: {f.name}")
    return ingest(files, svc, extractor=body.extractor, reset=body.reset)


@app.post("/search")
def search(body: SearchIn):
    return state["svc"].retriever.retrieve(body.query, mode=body.mode, k=body.k).to_dict()


@app.post("/chat")
def chat(body: ChatIn):
    cfg = {"configurable": {"thread_id": body.thread_id}}
    out = state["agent"].invoke({"messages": [HumanMessage(body.message)], "mode": body.mode}, cfg)
    return {
        "thread_id": body.thread_id,
        "answer": out["answer"],
        "citations": out.get("citations", []),
        "standalone_question": out.get("standalone"),
        "active_faults": out.get("active_faults", []),
        "tried_actions": out.get("tried_actions", []),
    }


@app.get("/chat/{thread_id}")
def chat_state(thread_id: str):
    snap = state["agent"].get_state({"configurable": {"thread_id": thread_id}})
    if not snap.values:
        raise HTTPException(404, "unknown thread")
    v = snap.values
    return {"summary": v.get("summary", ""), "active_faults": v.get("active_faults", []),
            "tried_actions": v.get("tried_actions", []),
            "messages": [{"role": m.type, "content": m.content} for m in v.get("messages", [])]}


@app.get("/faults/{family}/{code}")
def fault(family: str, code: str):
    cards = state["svc"].graph.fault_cards([f"{family.upper()}:{norm_fault_code(code)}"])
    if not cards:
        raise HTTPException(404, "fault not found")
    text, cids = render_card(cards[0])
    return {"card": cards[0], "text": text, "chunk_ids": cids}


@app.post("/cypher")
def cypher(body: CypherIn):
    try:
        return {"rows": state["svc"].graph.run_read_query(body.query, body.params)}
    except CypherRejected as e:
        raise HTTPException(400, str(e))
