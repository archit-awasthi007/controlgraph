# 2. Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    PDF[PDF manuals] --> P[pdf.py<br/>headers/footers, de-hyphenate,<br/>logical lines + page numbers]
    P --> C[chunking.py<br/>fault / procedure / section chunks<br/>+ context headers]
    C --> X[extract.py<br/>Rule / LLM / Hybrid extractor<br/>+ grounding check]
    X --> N[normalize.py<br/>code normalization, entity resolution,<br/>provenance]
  end
  N --> G[(Neo4j<br/>or JSON graph)]
  C --> CS[(chunks.json)]
  C --> V[(ChromaDB<br/>chunks + fault profiles)]
  C --> B[(BM25 index)]

  subgraph Query
    Q[question] --> A1[contextualize<br/>rewrite + expand + tried actions]
    A1 --> R[HybridRetriever]
    R --> GR[GraphRetriever<br/>link → traverse → fault cards]
    R --> BM[BM25]
    R --> VS[vector]
    GR & BM & VS --> F[RRF fusion] --> RR[cross-encoder rerank] --> GQ[graph quota]
    GQ --> PC[pack_context<br/>token budget] --> GEN[generate<br/>LLM or offline] --> MEM[remember<br/>summarize history]
    R -.ambiguous code.-> CL[clarify: which drive?]
  end
  G & V & B & CS --> R
  MEM --> CP[(SQLite checkpoints)]
  API[FastAPI] --> A1
  MCP[MCP server<br/>Claude Desktop / Cursor] --> A1
  MCP --> RO[read-only Cypher guard] --> G
```

## 2.1 Package layout

```
src/controlgraph/
  config.py            all settings (env / .env)
  services.py          lazy dependency container used by CLI, API, MCP, benchmark
  llm.py               OpenAI / Gemini wrapper (complete, JSON mode, retries)
  tokens.py            tiktoken with offline fallback
  cypher_guard.py      static read-only Cypher checks
  ingest/
    pdf.py             PDF → logical lines with page numbers
    chunking.py        structure-aware chunks with context headers
    extract.py         RuleExtractor, LLMExtractor (+grounding), HybridExtractor
    normalize.py       GraphBuilder: ids, entity resolution, provenance → KnowledgeGraph
    pipeline.py        orchestration, fault-profile indexing
  store/
    graph.py           Neo4jGraphStore + MemoryGraphStore (same API)
    vector.py          ChromaDB (chunks + fault profiles)
    bm25.py            identifier-aware BM25
    embeddings.py      fastembed / OpenAI / Gemini / hash
    chunks.py          chunk table (single source of truth for text & pages)
  retrieval/
    graph_retriever.py entity linking, traversal, fault-card rendering
    fusion.py          reciprocal rank fusion
    rerank.py          cross-encoder
    hybrid.py          the full pipeline + benchmark modes
  agent/
    graph.py           LangGraph state machine, checkpointer, offline answerer
    prompts.py
  api/app.py           FastAPI
  mcp_server.py        MCP server (stdio)
  eval/benchmark.py    deterministic metrics + RAGAS
  cli.py
```

## 2.2 Ingestion

### PDF parsing (`ingest/pdf.py`)
PyMuPDF extracts text per page (`sort=True` for reading order). Then:

1. **Running header/footer removal**: a line is "running" if (after replacing
   digits with `#`, so `Page 3` = `Page 7`) it occurs in the top/bottom two lines
   of ≥60% of pages. Restricting to the header/footer zone matters: the safety
   step *"wait 5 minutes and verify the DC link…"* repeats on most pages and
   must survive.
2. **De-hyphenation** of `insula-` + `tion`.
3. **Logical line reconstruction**: wrapped lines are merged unless the next line
   starts a structural element (`Cause:`, `Step 2:`, `F0003 …`, `PR-04 …`,
   `P2.04 …`, numbered heading) or the previous line is a heading.
4. Every logical line keeps its **page number** → chunk provenance even when an
   entry crosses a page break.
5. Equipment family from PDF metadata, else regex on the title, else CLI arg.

### Chunking (`ingest/chunking.py`)
One chunk per fault entry, per procedure, per numbered section (split with line
overlap above 350 tokens). Each chunk text starts with a context header
`[XD-200 | 6 Fault List > F0002 DC link overvoltage]`. Chunk ids are
`{manual}-{index}-{sha1[:6]}`, stable across runs for identical content.

### Extraction (`ingest/extract.py`)
All extractors return the same Pydantic schema `ChunkExtraction`
(faults → causes → actions; procedures → steps; parameters).

| Extractor | When | Notes |
|---|---|---|
| `RuleExtractor` | no LLM configured, or `--extractor rules` | regex state machine; exact on manuals with the "Cause:/Action:" layout |
| `LLMExtractor` | `--extractor llm` | JSON-mode call with the Pydantic JSON schema in the prompt; output **grounded**: every cause/action/step must fuzzy-match (`partial_ratio ≥ 85`) the source chunk or it is dropped |
| `HybridExtractor` | default when an LLM is configured | rules first; LLM only for fault/alarm-looking chunks the rules could not parse, cutting cost on regular manuals |

### Graph building (`ingest/normalize.py`)

Graph model:

```
(:Equipment)-[:HAS_FAULT]->(:FaultCode)-[:HAS_CAUSE]->(:Cause)-[:RESOLVED_BY {action}]->(:Procedure)
(:Procedure {kind:'inline'})-[:REFERS_TO]->(:Procedure {kind:'named'})
(:Procedure)-[:ADJUSTS]->(:Parameter)
(:Equipment)-[:DOCUMENTED_IN]->(:Manual)<-[:PART_OF]-(:Chunk)
(entity)-[:MENTIONED_IN]->(:Chunk)
```

- **Ids are namespaced by equipment family**: `XD-200:F0007` ≠ `XD-700:F0007`.
- **Codes are canonicalized**: `F1`, `F 0001`, `fault 1` → `F0001` (same function
  is used on questions, so linking is symmetric).
- **Actions become procedures**: "Perform procedure PR-03 …" links the cause
  straight to the named procedure `PR-03`; any other action ("Increase P2.03")
  becomes an *inline* procedure node that `ADJUSTS` the parameters it mentions
  and `REFERS_TO` any procedures it names.
- **Entity resolution for causes** merges only when the *content-word sets*
  agree (identical, or a small superset), with a fuzzy-score guard. String
  similarity alone merged "Acceleration time is too short" with "Deceleration
  time is too short" (97/100), a dangerous error.
- **Provenance**: `chunk_ids` on every node and relationship, `defined_in` on
  the chunk that *defines* an entity (procedure steps, parameter description),
  plus `MENTIONED_IN` edges.

Neo4j loading uses batched `UNWIND … MERGE` (idempotent). Every node also gets
the label `:Entity` with a uniqueness constraint on `id`, so relationship loading
can `MATCH (a:Entity {id: …})` via the index instead of scanning all nodes.
A full-text index `entity_text` covers fault names, cause texts, procedure titles
and parameter names.

After the graph is built, one **fault profile** per fault ("XD-200 F0005 Drive
overtemperature. <description>. Causes: …") is embedded into a second Chroma
collection for semantic entity linking.

## 2.3 Retrieval

### GraphRetriever
1. **Family detection** in the question (`xd200`, `XD 200`, `XD-200` all match).
2. **Identifier linking** (deterministic): fault codes, `PR-xx`, `Px.xx` →
   node ids in the detected family (or all families → ambiguity check).
3. If no identifiers: **semantic link** (fault-profile vector search → cross-
   encoder → accept only a confident winner) + **lexical link** (full-text index /
   IDF word overlap on causes, procedures, parameters).
4. **Traversal** backwards to faults:
   `(f:FaultCode)-[:HAS_CAUSE|RESOLVED_BY|REFERS_TO|ADJUSTS*0..3]->(seed)`,
   then forwards to build **fault cards** (fault → causes → actions →
   procedure steps / parameter descriptions).
5. Cards are rendered as compact text where every line ends in the chunk id it
   came from; the chunks themselves are ranked in card order.
6. `linked_by` records how the seeds were found: `identifier`, `semantic`,
   `lexical` or `none`. Downstream components trust the graph accordingly.

### HybridRetriever (`mode="hybrid"`)
1. Candidate lists (20 each): graph chunk ranking, BM25 (family-filtered),
   vector (family-filtered).
2. **RRF** (k=60); a lexical-only graph link gets weight 0.5.
3. **Cross-encoder rerank** of the fused top 20.
4. **Graph quota**: the top-2 graph chunks are pinned into the final top-k
   when the link was `identifier` or `semantic`.

Modes `vector`, `bm25` and `graph` run one retriever alone. `vector` and `bm25`
are deliberately *naive baselines* (no entity linking, no family filter).

## 2.4 Agent (LangGraph)

State (`AgentState`): `messages` (reducer `add_messages`), `summary`,
`standalone`, `families`, `active_faults`, `tried_actions`, `pending_question`,
`retrieval`, `context`, `answer`, `citations`, `mode`.

| Node | Responsibility |
|---|---|
| `contextualize` | LLM: rewrite follow-up to standalone, extract tried actions, add 2–5 manual-vocabulary search terms. Offline: carry active fault into follow-ups, regex for "already increased/checked/replaced…". If the previous turn asked "which drive?", a reply naming a family completes the pending question. |
| `retrieve` | hybrid retrieval; updates `active_faults` from the fault cards |
| `clarify` | if a code is ambiguous across families and none is known, ask instead of guessing |
| `pack_context` | token budget (default 2,500): graph facts first, then chunks; truncates the last item; marks actions the user already tried; builds the citation list (chunk, family, section, pages) |
| `generate` | LLM with strict grounding/citation prompt; offline: deterministic answer from fault cards |
| `remember` | if history > budget (default 1,200 tokens) fold all but the last 4 messages into `summary` and delete them with `RemoveMessage` |

The checkpointer is `SqliteSaver` (`data/state/checkpoints.sqlite`), so every
`thread_id` keeps its state across API/MCP restarts.

## 2.5 Interfaces

- **CLI**: `controlgraph ingest | search | ask | chat | cypher | stats | bench`.
- **FastAPI**: `/health`, `/stats`, `/ingest`, `/search`, `/chat`,
  `/chat/{thread_id}`, `/faults/{family}/{code}`, `/cypher`. OpenAPI docs at
  `/docs`.
- **MCP** (stdio): `troubleshoot`, `search_manuals`, `get_fault`,
  `list_equipment`, `graph_schema`, `run_cypher`, all annotated
  `read_only_hint=True`.

## 2.6 Read-only Cypher, defence in depth

Neo4j Community Edition has no role-based access control, so a read-only
database user is not available. Instead:

1. **Static guard** (`cypher_guard.py`): strips comments and string literals,
   then rejects write/admin clauses (`CREATE`, `MERGE`, `SET`, `DELETE`,
   `REMOVE`, `DROP`, `FOREACH`, `LOAD CSV`, `USE`, …), multiple statements and
   any `CALL` to a procedure not on an allow-list (blocks `apoc.*`, `dbms.*`).
2. **Planner check**: `EXPLAIN <query>` and require `summary.query_type == "r"`.
3. **READ transaction**: executed with `session.execute_read` on a session with
   `default_access_mode=READ_ACCESS`; the server rejects writes in read
   transactions.
4. **Limits**: 5 s transaction timeout (`unit_of_work`), 200-row cap
   (`result.fetch`), and `db.transaction.timeout=30s` server-side in compose.

With Neo4j Enterprise / Aura you would additionally connect as a user with a
`reader` role.
