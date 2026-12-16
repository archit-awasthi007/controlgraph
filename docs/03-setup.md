# 3. Working setup, step by step

Tested on Windows 11 with Python 3.12 (via uv). The same commands work on
macOS/Linux (use `/` paths and `source .venv/bin/activate`).

## 3.1 Prerequisites

| Tool | Why | Check |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python + dependency manager | `uv --version` |
| Docker Desktop | Neo4j (optional: a JSON graph works without it) | `docker info` |
| OpenAI **or** Gemini API key | LLM extraction, answers, RAGAS (optional: everything else runs offline) | |

## 3.2 Install

```powershell
cd controlgraph
uv venv --python 3.12 .venv
uv sync --extra dev --extra eval
copy .env.example .env
```

First use downloads two ONNX models from Hugging Face (~210 MB total):
`BAAI/bge-small-en-v1.5` (embeddings) and `Xenova/ms-marco-MiniLM-L-6-v2`
(cross-encoder). Set `CG_EMBEDDER=hash CG_RERANKER=none` to avoid any download
(test mode, not semantic).

## 3.3 Choose a configuration

Edit `.env`:

| Goal | Settings |
|---|---|
| Fully offline, no Docker | `CG_GRAPH_BACKEND=memory`, `CG_LLM_PROVIDER=none` |
| Neo4j, offline | `CG_GRAPH_BACKEND=neo4j`, `CG_LLM_PROVIDER=none` |
| Full system with OpenAI | `CG_LLM_PROVIDER=openai`, `OPENAI_API_KEY=sk-...` (optionally `CG_EMBEDDER=openai`) |
| Full system with Gemini | `CG_LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...` (optionally `CG_EMBEDDER=gemini`) |
| Full system with Azure OpenAI | `CG_LLM_PROVIDER=azure`, `AZURE_ENDPOINT`, `AZURE_API_KEY`, `AZURE_API_VERSION`, `CG_AZURE_CHAT_DEPLOYMENT` (deployment name), optionally `CG_AZURE_EMBED_DEPLOYMENT` + `CG_EMBEDDER=azure`, `CG_JUDGE_MODEL` for RAGAS |

Azure uses *deployment names*. List them with:

```powershell
curl.exe -s -H "api-key: $env:AZURE_API_KEY" "$env:AZURE_ENDPOINT/openai/deployments?api-version=2022-12-01"
```

Changing `CG_EMBEDDER` requires re-ingesting (vectors of different models are
kept in different Chroma collections).

## 3.4 Start Neo4j (skip for `memory`)

```powershell
docker compose up -d neo4j
docker compose ps        # wait for "healthy"
```

Browser UI: http://localhost:7474 (user `neo4j`, password from `.env`,
default `controlgraph-dev`).

## 3.5 Build the demo corpus and ingest

```powershell
uv run python scripts/make_sample_manuals.py      # data/source/*.txt -> data/manuals/*.pdf
uv run controlgraph ingest "data/manuals/*.pdf" --reset
uv run controlgraph stats
```

Expected: 2 manuals, 40 chunks, 17 fault codes, 36 causes, 29 procedures, 14
parameters, ~280 relationships.

Your own manuals: drop PDFs into `data/manuals/` and run ingest. With an LLM
configured, `--extractor hybrid` (default) uses rules where the layout matches
and the LLM elsewhere; `--extractor llm` forces the LLM for every chunk.
If the family cannot be read from the PDF metadata or title, the file name is
used. Check `controlgraph stats` and a few `get_fault` lookups after ingesting a
new manual layout.

## 3.6 Use it

```powershell
uv run controlgraph search "XD-200 F0001 cable insulation" --mode hybrid
uv run controlgraph ask "What does F0007 mean?" --thread demo
uv run controlgraph ask "XD-700" --thread demo
uv run controlgraph chat --thread shift-42
uv run controlgraph cypher "MATCH (f:FaultCode)-[:HAS_CAUSE]->(c:Cause)<-[:HAS_CAUSE]-(g:FaultCode) WHERE f.id < g.id RETURN f.id, g.id, c.text"
```

### API

```powershell
uv run uvicorn controlgraph.api.app:app --reload
```

Open http://localhost:8000/docs. Example:

```powershell
curl -X POST localhost:8000/chat -H "content-type: application/json" -d '{"message":"My XD-200 trips with F0002 when stopping","thread_id":"t1"}'
```

Or the whole stack in Docker: `docker compose --profile api up -d --build`.

### Claude Desktop

1. Ingest first (the MCP server reads the existing indexes).
2. Open Claude Desktop → Settings → Developer → Edit Config, and merge
   [`integrations/claude_desktop_config.json`](../integrations/claude_desktop_config.json)
   with your absolute repo path. On Windows the file is
   `%APPDATA%\Claude\claude_desktop_config.json`.
3. Restart Claude Desktop. The tools appear under the tools icon. Try: *"Use
   controlgraph: my XD-200 shows F0002 when the conveyor stops."*

### Cursor

Copy [`integrations/cursor_mcp.json`](../integrations/cursor_mcp.json) to
`.cursor/mcp.json` in a project (or `~/.cursor/mcp.json` globally) with your
absolute path.

### MCP Inspector (debugging)

```powershell
uv run mcp dev src/controlgraph/mcp_server.py
```

## 3.7 Tests and benchmark

```powershell
uv run pytest                      # offline: memory graph, hash embeddings, no keys
uv run controlgraph bench          # deterministic retrieval metrics -> eval/results/
uv run controlgraph bench --ragas  # + RAGAS (needs an LLM key; costs a few cents)
```

## 3.8 Troubleshooting the setup

| Symptom | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop and wait until it reports "Engine running", or use `CG_GRAPH_BACKEND=memory`. |
| `ServiceUnavailable` / auth error from Neo4j | `docker compose ps` should show healthy; password in `.env` must match the one the volume was created with (`docker compose down -v` resets it, deleting the graph). |
| `run_cypher` says it needs Neo4j | You are on the memory backend. |
| MCP tools missing in Claude Desktop | Check the absolute path in the config, then Claude Desktop's MCP log (`%APPDATA%\Claude\logs\mcp*.log`). |
| Model download fails behind a proxy | Set `HTTPS_PROXY`, or pre-download the models and set `FASTEMBED_CACHE_PATH`. |
