# 4. Problems hit while building this, and the workarounds

Every entry below actually happened during the build. Each lists the symptom,
the root cause, and what the code does about it.

## Environment

### Python 3.14 has no wheels for parts of the stack
- **Symptom**: `pip install chromadb fastembed` tries to compile native
  dependencies (onnxruntime, tokenizers) and fails.
- **Cause**: brand-new Python versions trail binary wheel availability.
- **Fix**: `requires-python = ">=3.11,<3.14"` and `uv venv --python 3.12`
  (uv downloads a managed interpreter if needed).

### MCP Python SDK 2.x renamed FastMCP
- **Symptom**: `from mcp.server.fastmcp import FastMCP` → `No module named
  'mcp.server.fastmcp'`.
- **Cause**: SDK 2.0 renamed it to `MCPServer` (`mcp.server.mcpserver`) and
  moved model fields to snake_case (`ToolAnnotations(read_only_hint=True)`).
- **Fix**: written against the 2.x API. On SDK 1.x replace the import with
  `from mcp.server.fastmcp import FastMCP as MCPServer` and use camelCase
  annotation fields.

### RAGAS API churn
- **Symptom**: tutorials use `from ragas.metrics import faithfulness` +
  `evaluate(Dataset)`; in RAGAS 0.4 the maintained metrics live in
  `ragas.metrics.collections` with per-sample async `ascore()`.
- **Fix**: we call `ContextRecall/ContextPrecision/Faithfulness(llm=…).ascore()`
  directly with an `llm_factory` LLM and a semaphore for concurrency, and catch
  per-sample judge failures so one bad JSON response does not abort the run.
- **Gemini for RAGAS**: rather than a second integration path, Gemini is used
  through its OpenAI-compatible endpoint
  (`https://generativelanguage.googleapis.com/v1beta/openai/`) with the same
  `AsyncOpenAI` client.

### Azure OpenAI: deployments, not models
- **Symptom**: `model="gpt-4.1-mini"` returns `DeploymentNotFound` on Azure.
- **Cause**: Azure routes requests by *deployment name*, chosen by whoever
  created the resource (here `gpt-4.1-mini` is deployed as `GPT35TURBO`).
- **Fix**: `CG_AZURE_CHAT_DEPLOYMENT` / `CG_AZURE_EMBED_DEPLOYMENT` /
  `CG_JUDGE_MODEL` take deployment names. To discover them:
  `GET {endpoint}/openai/deployments?api-version=2022-12-01` with the `api-key`
  header lists every deployment and its underlying model.
- `AzureOpenAILLM` subclasses `OpenAILLM`: same chat-completions code, only the
  client differs. JSON mode (`response_format={"type":"json_object"}`) works
  with API version `2024-02-15-preview`.

### Docker Desktop not ready
- **Symptom**: `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`.
- **Fix**: everything except the `run_cypher` tool works with
  `CG_GRAPH_BACKEND=memory` (JSON graph with the same API). Start Docker
  Desktop and switch back to `neo4j` when available.

### Windows console encoding
- **Symptom**: printing tool output from a test script silently died.
- **Cause**: cp1252 console + non-ASCII characters.
- **Fix**: `PYTHONIOENCODING=utf-8` in scripts; JSON responses use
  `ensure_ascii=False` only in the CLI.

## Parsing and chunking

### Headers and footers in every chunk
- **Symptom**: BM25 matched every page for "XD-200 troubleshooting manual".
- **Fix**: frequency-based removal with digit normalization (`Page 3` = `Page 7`).

### …which then deleted real content
- **Symptom**: the first version also removed the safety step *"Disconnect
  the supply, wait 5 minutes and verify…"* because it repeats on ≥60% of pages.
- **Fix**: only lines in the top/bottom two lines of a page are candidates.
  Covered by `test_safety_step_repeated_on_many_pages_survives`.

### Headings swallowed their paragraphs
- **Symptom**: "1 Introduction The XD-200 is a low-voltage…" became one line,
  so no section boundary was detected and everything landed in "Front matter".
- **Cause**: the wrapped-line merger saw a line without final punctuation
  followed by a non-structural line.
- **Fix**: a line that looks like a heading never absorbs the next line.

### Fixed-size chunks split cause from action
- **Fix**: structure-aware chunking (one fault entry / procedure per chunk) with
  page numbers per line, so an entry that crosses a page break is still one
  chunk citing `pp.2-3`.

## Knowledge graph

### Same fault code, different meaning
- `F0007` = *Braking resistor fault* on XD-200 and *Encoder signal loss* on
  XD-700. **Fix**: ids namespaced by family; the retriever detects the family
  in the question; if absent and a code is ambiguous the agent **asks** which
  drive (`clarify` node) and resumes with the original question when the user
  answers.

### Fuzzy entity resolution merged opposite causes
- **Symptom**: "Acceleration time is too short for the load inertia" and
  "Deceleration time is too short…" became one Cause node (token_sort_ratio 97),
  so F0001 and F0002 seemed to share a cause and the P2.03/P2.04 fixes mixed.
- **Fix**: merge only when content-word sets are identical or one is a small
  superset of the other (≥4 words, ≤3 extra), then a fuzzy guard. Test:
  `test_entity_resolution_does_not_merge_acceleration_and_deceleration`.

### Label-less MATCH is a full scan in Neo4j
- `MATCH (a {id: $x})` cannot use a per-label constraint. **Fix**: secondary
  label `:Entity` on every node + uniqueness constraint on `Entity.id`.

### LLM extraction hallucinations
- **Fix**: `ground()` drops any cause/action/step not found in the chunk
  (fuzzy `partial_ratio ≥ 85`), and identifiers must match exactly.

## Retrieval

### Default tokenizers destroy identifiers
- `\w+` splits `P2.04` → `p2`, `04` and `PR-03` → `pr`, `03`.
  **Fix**: BM25 tokenizer keeps `PR-\d\d`, `P\d.\d\d`, `XD-200` whole and adds
  canonical fault codes (`fault 2` also yields `f0002`).

### Chroma downloads its own model / mixes embedding spaces
- **Fix**: embeddings computed by our embedder and passed explicitly; the
  collection name contains the embedder name, so switching models creates a new
  collection instead of mixing dimensions.

### PyTorch is 2 GB just to rerank
- **Fix**: fastembed runs the same MS MARCO MiniLM cross-encoder through ONNX
  Runtime on CPU (~80 MB). sentence-transformers remains a drop-in option.

### The cross-encoder reranks multi-hop evidence away
- **Symptom**: for "XD-200 F0001 cable insulation", the PR-03 procedure chunk
  (found via Cause → RESOLVED_BY → Procedure) was dropped by the reranker
  because it shares few words with the question.
- **Fix**: graph quota: the top-2 graph chunks are pinned into the final list.

### …but only when the graph link is trustworthy
- **Symptom**: "XD-700 lost the speed feedback from the motor" lexically
  matched the cause "The supply was lost while the motor was regenerating"
  (F0002) and the pinned F0002 chunks displaced the right answer.
- **Fix**: `linked_by` confidence. Pinning only for `identifier`/`semantic`
  links; lexical-only links get half weight in RRF; IDF weighting in the
  in-memory entity search.

### Small embedding models cannot link symptoms to faults on their own
- **Symptom**: with bge-small, *every* fault profile scores cosine 0.65–0.75
  for any drive question; nearest neighbour for "ramp down a heavy flywheel"
  was F0001 (overcurrent), not F0002.
- **Fix**: rerank the top-8 fault profiles with the cross-encoder and accept a
  semantic seed only if it is confidently ahead (logit ≥ 1 and margin ≥ 1).
  A wrong seed is worse than none.
- **Remaining gap**: true vocabulary gaps ("speed feedback" ↔ "encoder") need
  world knowledge. With an LLM configured, `contextualize` adds 2–5 manual-style
  search terms (query expansion). Offline, these questions rely on BM25/vector
  and two of four symptom questions still miss part of their evidence. This is
  visible in the benchmark rather than hidden.

### Benchmark leakage
- The first version of the query-expansion prompt used examples copied from
  the test questions. Replaced with examples that are not in the test set;
  otherwise the LLM numbers would be inflated.

## Agent and serving

### Offline follow-ups dragged the old fault into new topics
- **Symptom**: after talking about F0002, "how do I replace the cooling fan?"
  was rewritten to "... (context: XD-200 F0002)" and retrieval returned F0002.
- **Fix**: the active fault is only carried into messages that look like
  follow-ups (it, that, still, next, already, …) and name no code themselves.

### MCP clients start the server in an arbitrary working directory
- **Symptom**: `.env` and `./data` not found when launched by Claude Desktop.
- **Fix**: the server `chdir`s to `CG_HOME` (or the repo root derived from its
  own path) before loading settings; the example config also uses
  `uv --directory`.

### stdout is the MCP transport
- Any `print()` corrupts the JSON-RPC stream. **Fix**: logging to stderr only,
  no prints in library code.

### SQLite checkpointer + FastAPI thread pool
- **Fix**: `sqlite3.connect(..., check_same_thread=False)`; `SqliteSaver`
  serializes access with its own lock.

### LLM answers could cite chunks that were never retrieved
- Verified on a run that all cited ids were in the context, but nothing
  enforced it. **Fix**: `generate` compares every `[chunk-id]` in the answer
  with the packed context and appends a visible "could not be verified" note
  (and `unverified_citations` in the state) for any id that is not there.

### Conversation state can override a fresh ambiguity check
- In a thread that has been about the XD-200, "What does F0007 mean?" is
  answered for the XD-200 without asking: the family is carried in the
  conversation state. This is deliberate (a technician at one drive should not
  be asked every time). Start a new `thread_id` for a different machine.

### First Neo4j ingest is slow
- The first ingest after `docker compose up` took 72 s; later ones 20 s, of
  which the Neo4j upsert is ~3 s. The rest is loading the local ONNX embedding
  model and embedding chunks on CPU. First-run cost was JVM warm-up and
  full-text index creation.

### tiktoken needs the internet on first use
- **Fix**: falls back to a 4-characters-per-token estimate so air-gapped plant
  networks still run.
