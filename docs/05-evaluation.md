# 5. Evaluation

## 5.1 Test set

[`eval/testset.json`](../eval/testset.json): 18 questions over the two demo
manuals, each with a reference answer (for RAGAS) and **content-based evidence
labels**:

```json
{"evidence": [{"family": "XD-200", "contains": "F0001 Overcurrent"},
              {"family": "XD-200", "contains": "PR-03 Motor insulation check"}]}
```

Labels refer to text, not chunk ids, so changing the chunker does not
invalidate the test set. The family is part of the label: retrieving XD-700's
`F0007` for an XD-200 question does not count.

| Type | n | What it tests |
|---|---|---|
| lookup | 4 | single-chunk facts (torque values, derating, spare part) |
| multi_hop | 7 | fault → cause → procedure/parameter defined elsewhere |
| aggregation | 2 | "which faults share cause X" |
| disambiguation | 1 | same code, different drive |
| symptom | 4 | no fault code, technician's words ("cabinet very hot, fan quiet") |

## 5.2 Metrics

Deterministic (always):
- **evidence_recall**: share of evidence items present in what the generator
  sees (graph facts + top-k chunks).
- **complete**: share of questions where *all* evidence is present (a multi-hop
  answer with one hop missing is incomplete).
- **mrr**: reciprocal rank of the first relevant chunk.
- **family_precision**: share of retrieved chunks from the correct drive.

RAGAS (with `--ragas` and an LLM): `context_recall`, `context_precision`,
`faithfulness` (see research doc §1.10).

## 5.3 Results: offline run (no LLM), top_k = 6

`fastembed` bge-small embeddings, MiniLM cross-encoder, rule-based extraction,
no query rewriting. Reproduce with `CG_LLM_PROVIDER=none uv run controlgraph bench`.

| mode | evidence_recall | complete | mrr | family_precision | latency s |
|---|---|---|---|---|---|
| vector (baseline) | 0.806 | 0.778 | 0.727 | 1.0 | 0.09 |
| bm25 | 0.972 | 0.944 | 0.972 | 1.0 | 0.007 |
| graph | 0.833 | 0.833 | 0.833 | 0.889 | 0.38 |
| **hybrid** | **0.944** | **0.889** | **0.935** | **1.0** | 1.8 |

complete@k by question type:

| mode | aggregation | disambiguation | lookup | multi_hop | symptom |
|---|---|---|---|---|---|
| vector | 0.5 | 1.0 | 0.75 | 0.857 | 0.75 |
| bm25 | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 |
| graph | 1.0 | 1.0 | 0.75 | 1.0 | 0.5 |
| hybrid | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 |

## 5.4 Results: Azure OpenAI run with RAGAS

Query rewriting/expansion and answers by `gpt-4.1-mini`; RAGAS judge
`gpt-4.1`; local fastembed embeddings and cross-encoder; Neo4j graph built with
the hybrid (rules + LLM) extractor. All 216 judgments succeeded. Raw per-question
output: `eval/results/details.json`.

| mode | evidence_recall | complete | context_recall | context_precision | faithfulness | latency s |
|---|---|---|---|---|---|---|
| vector (baseline) | 0.806 | 0.722 | 0.870 | 0.681 | **0.931** | 3.4 |
| bm25 | 0.972 | 0.944 | 0.944 | **0.961** | 0.898 | 3.2 |
| graph | 0.972 | 0.944 | 0.907 | 0.887 | 0.890 | 4.0 |
| **hybrid** | **1.000** | **1.000** | **1.000** | 0.829 | 0.913 | 6.6 |

complete@k by question type:

| mode | aggregation | disambiguation | lookup | multi_hop | symptom |
|---|---|---|---|---|---|
| vector | 0.5 | 1.0 | 0.75 | 0.714 | 0.75 |
| bm25 | 1.0 | 1.0 | 1.0 | 0.857 | 1.0 |
| graph | 1.0 | 1.0 | 1.0 | 1.0 | 0.75 |
| hybrid | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

## 5.5 Reading the numbers honestly

- **Hybrid vs the vector-only baseline**: complete evidence 72% → 100% (LLM
  run), RAGAS context recall 0.87 → 1.00, aggregation questions 50% → 100%.
  The graph returns *every* fault linked to a cause; top-k similarity does not.
- **LLM query expansion fixes the symptom questions**: offline, hybrid found
  all evidence for only 2 of 4; with gpt-4.1-mini adding manual-style terms
  ("ramp down a heavy flywheel" → *deceleration time*, *DC link overvoltage*)
  it finds all 4.
- **Faithfulness did not improve**: 0.913 for hybrid vs 0.931 for the vector
  baseline. Hybrid contexts and answers are longer, so there are more claims
  to verify, and some unsupported claims are paraphrased safety advice. This
  run does not support claiming a faithfulness gain.
- **Context precision is lower for hybrid (0.83) than BM25 (0.96)**: graph facts
  and pinned graph chunks add related but non-essential context (e.g. the
  other causes of the same fault).
- **BM25 alone is very strong on this corpus.** The demo manuals are small (40
  chunks), consistently worded, and most questions contain identifiers or
  component names. Expect the gap to shrink on real, larger manuals; it is
  still a reminder never to ship dense-only retrieval for technical documents.
- **Graph alone** is excellent where entities are named and blind to facts
  that are not modelled as entities (torque values, derating) when used
  without an LLM, which is why it is fused rather than used alone.
- **Latency**: offline hybrid pays ~1.5 s for two CPU cross-encoder passes;
  with the LLM, two calls per question (rewrite + answer) give 3–7 s.
- **Small test set.** 18 questions over 2 synthetic manuals is a smoke test
  for design decisions, not a statistically strong benchmark. Grow it with real
  manuals and real technician questions before quoting numbers.

## 5.6 Running RAGAS

```powershell
uv run controlgraph bench --ragas     # generate answers for every mode, then judge
uv run controlgraph bench --rescore   # re-judge the saved answers only (no regeneration)
```

Outputs `eval/results/summary.md`, `summary.json` and `details.json` (per
question: contexts, answer, every metric) for error analysis. Cost: 18
questions × 4 modes = 72 agent runs (2 LLM calls each) plus 216 judge
metrics; the judge step took ~15 minutes at concurrency 4 on Azure.
Judge failures are recorded per row (`*_error`) and reported as
`judge_failures` instead of silently lowering the means.
