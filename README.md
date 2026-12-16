# ControlGraph: Graph RAG troubleshooting agent for industrial drives

ControlGraph turns industrial drive (VFD) manuals into a knowledge graph of
**equipment → fault codes → causes → corrective procedures → parameters**, with
chunk-level provenance. It answers technicians' questions with a hybrid
retriever (graph + BM25 + vectors, fused with RRF, reranked by a cross-encoder),
through a LangGraph agent with persistent memory. It is exposed over a CLI, a
FastAPI service and an **MCP server** for Claude Desktop and Cursor.

**Stack:** Python 3.12 · LangGraph · Neo4j · ChromaDB · BM25 · fastembed (ONNX
embeddings + cross-encoder) · MCP · FastAPI · OpenAI / Azure OpenAI / Gemini · RAGAS · Docker

```
you> My XD-200 trips with F0002 when the conveyor stops
controlgraph> [XD-200] F0002 DC link overvoltage (severity: Trip): The DC link voltage exceeded 830 V DC. [xd200-007-389123]
  Cause 1: Deceleration time is too short for the load inertia
    Action: Increase the deceleration time in parameter P2.04 and verify that the overvoltage controller P3.10 is enabled
      Parameter P2.04 Deceleration time: ... Default 5.0 s. [xd200-004-9e8836]
  Cause 2: Overhauling or regenerative load without a braking resistor
    Action: Perform procedure PR-04 Braking resistor check ...
      Procedure PR-04 Braking resistor check: (1) Disconnect the supply, wait 5 minutes ... [xd200-019-16a33d]
you> I already increased the deceleration time but it still trips. What next?
controlgraph> ... Action: Increase the deceleration time ...  (already tried - skip)
  Cause 2: ... PR-04 Braking resistor check ...
```

## Why a graph?

The answer to "F0001, how do I check the cable?" lives in two places: the fault
table and procedure PR-03, which never mentions F0001. "Which faults can a bad
braking resistor cause?" needs *every* matching entry. "What is F0007?" has two
answers depending on the drive. Vector top-k fails all three; graph traversal
does not. See [docs/01-research.md](docs/01-research.md).

## Quick start (offline, no Docker, no API key)

```powershell
uv venv --python 3.12 .venv
uv sync --extra dev --extra eval
copy .env.example .env                        # then set CG_GRAPH_BACKEND=memory
uv run python scripts/make_sample_manuals.py  # demo PDFs (fictional drives)
uv run controlgraph ingest "data/manuals/*.pdf" --reset
uv run controlgraph chat
```

With Neo4j: `docker compose up -d neo4j` and `CG_GRAPH_BACKEND=neo4j`.
With an LLM: `CG_LLM_PROVIDER=openai` + `OPENAI_API_KEY` (or `azure` with
the `AZURE_*` settings, or `gemini` + `GEMINI_API_KEY`). Full walkthrough: [docs/03-setup.md](docs/03-setup.md).

## What's inside

| Capability | Where | Notes |
|---|---|---|
| PDF parsing with provenance | `ingest/pdf.py` | header/footer removal, de-hyphenation, logical lines with page numbers |
| Structure-aware chunking | `ingest/chunking.py` | one chunk per fault/procedure, contextual headers |
| Knowledge extraction | `ingest/extract.py` | rules, schema-constrained LLM, or hybrid; LLM output grounded against the source |
| Graph construction | `ingest/normalize.py` | family-namespaced ids, code normalization, safe entity resolution, provenance on every node/edge |
| Hybrid retrieval | `retrieval/` | graph + BM25 + Chroma → RRF → cross-encoder → graph quota |
| Agent | `agent/graph.py` | LangGraph: rewrite/expand → retrieve → clarify? → token-budgeted context → answer → summarize memory; SQLite checkpoints |
| API | `api/app.py` | `/chat`, `/search`, `/faults/{family}/{code}`, `/cypher`, … |
| MCP server | `mcp_server.py` | `troubleshoot`, `search_manuals`, `get_fault`, `list_equipment`, `graph_schema`, `run_cypher` (read-only, 4-layer guard) |
| Benchmark | `eval/benchmark.py` | deterministic retrieval metrics + RAGAS context recall / precision / faithfulness |

## Results (18 questions, top-k 6)

Azure OpenAI run (gpt-4.1-mini answers, gpt-4.1 RAGAS judge, Neo4j):

| mode | all evidence found | RAGAS context recall | RAGAS faithfulness |
|---|---|---|---|
| vector only (baseline) | 72% | 0.87 | 0.93 |
| **hybrid** | **100%** | **1.00** | 0.91 |

Hybrid gets all the evidence for every question; faithfulness did *not*
improve over the baseline on this run. Offline (no LLM), hybrid finds all
evidence for 89% of questions vs 78% for vector only, with symptom questions
as the weak spot. Full tables and caveats: [docs/05-evaluation.md](docs/05-evaluation.md).

## Documentation

1. [Research background](docs/01-research.md): GraphRAG, hybrid search, RRF, cross-encoders, contextual chunking, LangGraph, MCP, RAGAS
2. [Architecture](docs/02-architecture.md): components, graph model, retrieval and agent flow, Cypher safety
3. [Setup](docs/03-setup.md): install, Neo4j, LLM keys, API, Claude Desktop, Cursor
4. [Workarounds](docs/04-workarounds.md): every problem hit during the build and its fix
5. [Evaluation](docs/05-evaluation.md): test set, metrics, results, how to run RAGAS

## Demo data

`data/source/*.txt` describes two **fictional** drives (ExampleDrive XD-200 and
XD-700) written to look like real troubleshooting manuals, including the hard
parts: a fault code that means different things on the two drives, procedures
referenced across pages, shared causes. `scripts/make_sample_manuals.py`
renders them to PDFs with running headers and footers. Use your own manuals by
dropping PDFs into `data/manuals/`.

## Tests

```powershell
uv run pytest                                   # 28 offline tests, no Docker, no keys
$env:CG_NEO4J_TESTS="1"; uv run pytest tests/test_neo4j.py   # against the dev Neo4j (wipes it)
```
