"""Benchmark: vector-only baseline vs BM25 vs graph vs hybrid.

Two layers of metrics:

1. Deterministic retrieval metrics (always run, no API key, reproducible):
   * evidence_recall : share of required evidence found in the context the
                       generator would see (chunks + graph facts). Evidence is
                       declared by *content* ({family, contains}) instead of chunk
                       ids, so the test set survives re-chunking.
   * complete@k      : share of questions where ALL evidence was retrieved
                       (multi-hop questions need every hop).
   * mrr             : reciprocal rank of the first relevant chunk.
   * family_precision: share of retrieved chunks from the right drive family
                       (wrong-family context is how F0007 gets answered wrongly).

2. RAGAS (LLM-as-judge, `--ragas`, needs OPENAI_API_KEY or GEMINI_API_KEY):
   * context_recall    : are the claims of the reference answer supported by the contexts?
   * context_precision : are relevant contexts ranked above irrelevant ones?
   * faithfulness      : are the claims in the generated answer supported by the contexts?
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from statistics import mean

from langchain_core.messages import HumanMessage


def _contexts(r: dict) -> list[dict]:
    """What the generator sees, as [{family, text, kind}] in rank order (facts first)."""
    out = [{"family": f["text"][1:].split("]", 1)[0], "text": f["text"], "kind": "fact"} for f in r.get("facts", [])]
    out += [{"family": c["family"], "text": c["text"], "kind": "chunk"} for c in r["chunks"]]
    return out


def _has(ctx: dict, ev: dict) -> bool:
    return ctx["family"] == ev["family"] and ev["contains"].lower() in ctx["text"].lower()


def retrieval_metrics(item: dict, r: dict) -> dict:
    ctxs = _contexts(r)
    found = [any(_has(c, ev) for c in ctxs) for ev in item["evidence"]]
    chunk_ctx = [c for c in ctxs if c["kind"] == "chunk"]
    rr = 0.0
    for i, c in enumerate(chunk_ctx, 1):
        if any(_has(c, ev) for ev in item["evidence"]):
            rr = 1.0 / i
            break
    fams = {ev["family"] for ev in item["evidence"]}
    fam_prec = mean(c["family"] in fams for c in chunk_ctx) if chunk_ctx else 0.0
    return {"evidence_recall": sum(found) / len(found), "complete": float(all(found)), "mrr": rr, "family_precision": fam_prec}


# RAGAS defaults to 1024 output tokens; faithfulness lists every claim of the answer
# as structured output and got truncated on long answers.
JUDGE_MAX_TOKENS = 4096


def _ragas_llm(svc):
    from openai import AsyncAzureOpenAI, AsyncOpenAI
    from ragas.llms import llm_factory

    s = svc.settings
    if s.llm_provider == "openai":
        return llm_factory(s.judge_model or s.openai_model, client=AsyncOpenAI(api_key=s.openai_api_key), max_tokens=JUDGE_MAX_TOKENS)
    if s.llm_provider == "azure":
        client = AsyncAzureOpenAI(azure_endpoint=s.azure_endpoint, api_key=s.azure_api_key, api_version=s.azure_api_version)
        return llm_factory(s.judge_model or s.azure_chat_deployment, client=client, max_tokens=JUDGE_MAX_TOKENS)
    # Gemini through its OpenAI-compatible endpoint: one code path for all providers.
    client = AsyncOpenAI(api_key=s.gemini_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    return llm_factory(s.judge_model or s.gemini_model, client=client, max_tokens=JUDGE_MAX_TOKENS)


async def _ragas_scores(svc, rows: list[dict], concurrency: int = 4) -> list[dict]:
    """Score all rows in ONE event loop. The async client is created inside the
    loop: reusing a client across several asyncio.run() calls fails with
    "Event loop is closed" once its connection pool outlives the first loop."""
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    llm = _ragas_llm(svc)
    cr, cp, fa = ContextRecall(llm=llm), ContextPrecision(llm=llm), Faithfulness(llm=llm)
    sem = asyncio.Semaphore(concurrency)

    async def one(row):
        async with sem:
            out = {}
            for name, coro in (
                ("context_recall", cr.ascore(user_input=row["question"], retrieved_contexts=row["contexts"], reference=row["reference"])),
                ("context_precision", cp.ascore(user_input=row["question"], reference=row["reference"], retrieved_contexts=row["contexts"])),
                ("faithfulness", fa.ascore(user_input=row["question"], response=row["answer"], retrieved_contexts=row["contexts"])),
            ):
                try:
                    out[name] = float((await coro).value)
                except Exception as e:  # one failed judgement must not kill the run
                    out[name] = None
                    out[f"{name}_error"] = str(e)[:200]
            return out

    return await asyncio.gather(*(one(r) for r in rows))


def _aggregate(rows: list[dict], latency: float) -> dict:
    agg = {k: round(mean(r[k] for r in rows if r.get(k) is not None), 3)
           for k in ("evidence_recall", "complete", "mrr", "family_precision",
                     "context_recall", "context_precision", "faithfulness")
           if any(r.get(k) is not None for r in rows)}
    failures = sum(1 for r in rows for k in r if k.endswith("_error"))
    if failures:
        agg["judge_failures"] = failures
    agg["by_type_complete"] = {t: round(mean(r["complete"] for r in rows if r["type"] == t), 3)
                               for t in sorted({r["type"] for r in rows})}
    agg["avg_latency_s"] = round(latency, 3)
    return agg


def run_benchmark(svc, testset: Path, modes: list[str], use_ragas: bool, out_dir: Path, rescore: bool = False) -> dict:
    """rescore=True re-runs only the RAGAS judge on the answers saved in details.json."""
    if use_ragas and svc.llm is None:
        raise SystemExit("--ragas needs an LLM provider (CG_LLM_PROVIDER) and its credentials")
    latency: dict[str, float] = {}
    if rescore:
        details = json.loads((out_dir / "details.json").read_text(encoding="utf-8"))
        prev = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        latency = {m: prev[m]["avg_latency_s"] for m in prev}
        modes = list(dict.fromkeys(r["mode"] for r in details))
        for r in details:
            for k in [k for k in r if k in ("context_recall", "context_precision", "faithfulness") or k.endswith("_error")]:
                r.pop(k)
    else:
        items = json.loads(testset.read_text(encoding="utf-8"))
        agent = svc.agent()                     # no checkpointer: every question is independent
        details = []
        for mode in modes:
            t0 = time.time()
            for it in items:
                out = agent.invoke({"messages": [HumanMessage(it["question"])], "mode": mode})
                r = out["retrieval"]
                details.append({"id": it["id"], "type": it["type"], "mode": mode, "question": it["question"],
                                "reference": it["reference"], "answer": out["answer"],
                                "contexts": [c["text"] for c in _contexts(r)], **retrieval_metrics(it, r)})
            latency[mode] = (time.time() - t0) / len(items)

    if use_ragas:
        for row, sc in zip(details, asyncio.run(_ragas_scores(svc, details))):
            row.update(sc)
    summary = {m: _aggregate([r for r in details if r["mode"] == m], latency.get(m, 0.0)) for m in modes}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "details.json").write_text(json.dumps(details, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out_dir / "summary.md").write_text(_markdown(summary, svc, use_ragas), encoding="utf-8")
    return summary


def _markdown(summary: dict, svc, ragas: bool) -> str:
    s = svc.settings
    cols = ["evidence_recall", "complete", "mrr", "family_precision"] + (
        ["context_recall", "context_precision", "faithfulness"] if ragas else [])
    lines = [f"Embedder `{s.embedder}`, reranker `{s.reranker}`, LLM `{s.llm_provider if s.llm_enabled else 'offline'}`, top_k={s.top_k}", "",
             "| mode | " + " | ".join(cols) + " | latency s |", "|---" * (len(cols) + 2) + "|"]
    for mode, agg in summary.items():
        lines.append(f"| {mode} | " + " | ".join(str(agg.get(c, "-")) for c in cols) + f" | {agg['avg_latency_s']} |")
    fails = {m: a["judge_failures"] for m, a in summary.items() if a.get("judge_failures")}
    if fails:
        lines += ["", f"RAGAS judge failures (excluded from means): {fails}"]
    lines += ["", "complete@k by question type:", ""]
    types = sorted({t for a in summary.values() for t in a["by_type_complete"]})
    lines += ["| mode | " + " | ".join(types) + " |", "|---" * (len(types) + 1) + "|"]
    for mode, agg in summary.items():
        lines.append(f"| {mode} | " + " | ".join(str(agg["by_type_complete"].get(t, "-")) for t in types) + " |")
    return "\n".join(lines) + "\n"
