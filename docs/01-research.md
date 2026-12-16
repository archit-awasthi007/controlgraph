# 1. Research background: why each technique is in ControlGraph

This document explains the problem, the research each design decision rests on,
and what was deliberately left out. Read it before the architecture doc.

## 1.1 The problem: troubleshooting manuals are graphs written as text

A drive (VFD) troubleshooting manual is not prose. It is a set of relations:

```
Equipment ──has──▶ FaultCode ──caused by──▶ Cause ──fixed by──▶ Action/Procedure ──adjusts──▶ Parameter
```

…flattened into pages. The information a technician needs for *one* answer is
spread across the document:

| Question | Where the evidence lives |
|---|---|
| "F0001 on my XD-200, how do I check the motor cable?" | fault table (p.2) **and** procedure PR-03 (p.3), which never mentions F0001 |
| "Which faults can a bad braking resistor cause?" | several fault entries; you must *aggregate* |
| "What does F0007 mean?" | two manuals, **two different meanings** (braking resistor vs encoder) |
| "Drive trips when ramping down, what do I change?" | fault entry + parameter table (P2.04, P3.10) |

Plain vector RAG retrieves the top-k chunks most similar to the question. That
works for single-chunk lookups and fails in three predictable ways here:

1. **Multi-hop**: the procedure chunk is not similar to the question; it is
   *connected* to the answer through the cause.
2. **Aggregation**: "all faults with cause X" needs every matching entry, not
   the k most similar ones.
3. **Identifier blindness**: embeddings handle `F0002`, `P2.04`, `PR-03` poorly
   (sub-word tokens with no semantics) and cannot tell two drives' `F0007` apart.

## 1.2 Graph RAG

*GraphRAG* is an umbrella for retrieval that uses an explicit graph of entities
and relations alongside (or instead of) text chunks.

- **Microsoft GraphRAG** (Edge et al., *From Local to Global: A Graph RAG
  Approach to Query-Focused Summarization*, 2024) builds an LLM-extracted entity
  graph, clusters it into communities and pre-summarizes them for "global"
  questions over a whole corpus.
- **Knowledge-graph-augmented QA** more generally (e.g. surveys by Pan et al.,
  *Unifying LLMs and Knowledge Graphs: A Roadmap*, 2023) links question entities
  to a KG and traverses relations to collect evidence.

**What we took:** entity linking + typed traversal ("local search" in GraphRAG
terms). **What we left out:** community detection and global summaries. Our
corpus has a fixed, known schema (fault → cause → action), so a *schema-first*
graph is more precise than open-ended entity/relation extraction, and the
questions are local ("this fault"), not corpus-wide themes.

**Schema-first vs schema-free extraction.** Open extraction ("extract all
entities and relations") produces noisy, inconsistent graphs (the same relation
named five ways). Constraining the LLM to a fixed JSON schema (fault, cause,
action, procedure, parameter) is the approach used by most production KG
pipelines (e.g. Neo4j's LLM Graph Builder with a schema, LlamaIndex
`SchemaLLMPathExtractor`). It makes downstream Cypher predictable.

**Provenance.** Every node and relationship stores the chunk ids it was
extracted from. This is how the system can cite *page numbers* for a fact that
came from the graph, a requirement for safety-relevant maintenance answers.

## 1.3 Hybrid retrieval: BM25 + dense vectors

- **BM25** (Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25
  and Beyond*, 2009) scores exact term overlap with IDF weighting. Unbeatable for
  identifiers and rare technical terms.
- **Dense retrieval** (bi-encoders such as DPR, Karpukhin et al. 2020; BGE, Xiao
  et al. 2023) matches meaning: "cabinet very hot" ≈ "overtemperature".
- Their failure modes are complementary, which is why combining them is the
  standard recommendation in practice (e.g. BEIR benchmark findings, Thakur et
  al. 2021: BM25 remains a strong zero-shot baseline that dense models do not
  uniformly beat).

## 1.4 Reciprocal Rank Fusion (RRF)

Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and
individual Rank Learning Methods*, SIGIR 2009:

```
RRF(d) = Σ_r  1 / (k + rank_r(d)),   k = 60
```

Why RRF instead of adding scores: BM25 scores are unbounded, cosine similarity
is in [-1, 1], graph hits have no score at all. RRF only uses ranks, so no
score normalization is needed and a document that several retrievers agree on
rises to the top. ControlGraph fuses *three* rankings (graph, BM25, vector) and
uses RRF a second time with weights to down-vote weak graph links.

## 1.5 Cross-encoder reranking

Bi-encoders embed query and passage independently; a **cross-encoder** reads
them together through full attention and outputs one relevance score
(Nogueira & Cho, *Passage Re-ranking with BERT*, 2019). It is far more accurate
and far slower, so the standard pattern is *retrieve many cheaply → rerank few
precisely*. We rerank ~20 fused candidates with `ms-marco-MiniLM-L-6-v2`
(trained on MS MARCO), run via ONNX (fastembed) to avoid a PyTorch dependency.

**Known limitation we hit (see workarounds):** a cross-encoder judges each
passage against the *question text* only, so it demotes multi-hop evidence that
the graph found for good reasons. We pin graph evidence with a quota.

## 1.6 Contextual chunk headers

Anthropic's *Contextual Retrieval* (2024) showed that prefixing each chunk with
a short description of where it sits in the document improves both BM25 and
embedding retrieval. We use the cheap, deterministic version: every chunk starts
with `[XD-200 | 6 Fault List > F0002 DC link overvoltage]`, built from the
document structure instead of an LLM call.

## 1.7 Query rewriting and expansion

- **Conversational query rewriting**: follow-ups ("what about the second
  cause?") are rewritten into standalone queries before retrieval; standard in
  conversational search (e.g. TREC CAsT).
- **Query expansion / HyDE** (Gao et al., *Precise Zero-Shot Dense Retrieval
  without Relevance Labels*, 2022) uses an LLM to produce text in the
  *document's* vocabulary. We ask the LLM for 2–5 manual-style terms ("ramp down
  a heavy load" → "deceleration time", "DC link overvoltage"). This is the fix
  for symptom questions that share no words with the manual.

## 1.8 Agent orchestration, memory and context budgets

- **LangGraph** models the agent as an explicit state machine (nodes + edges)
  instead of a free-running ReAct loop. For a troubleshooting assistant the
  control flow is known (rewrite → retrieve → maybe clarify → answer), and an
  explicit graph is easier to test and reason about than letting the LLM pick
  tools.
- **Checkpointing**: LangGraph persists the full state after every node per
  `thread_id` (SQLite here). This gives durable conversation memory, restarts
  without losing context, and time-travel debugging (`get_state_history`).
- **Token-budgeted context**: Liu et al., *Lost in the Middle* (2023), showed
  LLMs use information at the start and end of long contexts better than in the
  middle; more context is not free. We give the context a fixed budget, put the
  densest evidence (graph facts) first, and summarize old turns instead of
  sending the whole history.

## 1.9 Model Context Protocol (MCP)

MCP (Anthropic, Nov 2024; now an open standard with a public spec) is a
JSON-RPC protocol through which clients such as Claude Desktop and Cursor
discover and call *tools* exposed by a server. Exposing ControlGraph as an MCP
server means any MCP client can use the knowledge graph without custom
integration code. Two MCP-specific concerns drive our design:
**tool annotations** (`readOnlyHint`) and **least privilege**: an LLM that can
write arbitrary Cypher must not be able to modify or delete the graph.

## 1.10 Evaluation: RAGAS

Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation*
(2023) defines reference-free and reference-based LLM-judged metrics:

| Metric | Question it answers | Needs |
|---|---|---|
| context_recall | Do the retrieved contexts contain what the reference answer says? | reference answer |
| context_precision | Are the relevant contexts ranked above irrelevant ones? | reference answer |
| faithfulness | Is every claim in the generated answer supported by the contexts? | generated answer |

LLM judges are noisy and cost money, so we also compute **deterministic
retrieval metrics** (evidence recall, all-evidence-found rate, MRR, family
precision) from content-based evidence labels. These are reproducible and run
in CI without an API key.

## 1.11 What we chose *not* to do (and why)

| Option | Why not (here) |
|---|---|
| Text2Cypher as the main retrieval path | LLM-generated Cypher is brittle and a security surface; we use fixed, tested traversal queries and expose free Cypher only as a guarded, read-only tool. |
| Microsoft GraphRAG communities | Built for "global" sense-making over large corpora; our questions are local and the schema is known. |
| Fine-tuned embeddings | Needs labelled pairs; hybrid + rerank + graph get most of the benefit first. |
| One big LLM call over the whole manual | Manuals run to hundreds of pages; cost, latency and lost-in-the-middle effects. |
