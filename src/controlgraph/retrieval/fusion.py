"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    RRF(d) = sum over rankers r of  w_r / (k + rank_r(d))

Why RRF and not a weighted sum of scores? BM25 scores are unbounded (0..~30),
cosine similarities live in 0..1 and graph hits have no natural score at all.
Normalizing them onto one scale is fragile; RRF uses only ranks, needs no
tuning beyond k (60 is the value from the paper and works well in practice) and
rewards documents that several independent retrievers agree on.
"""
from __future__ import annotations


def rrf(rankings: dict[str, list[str]], k: int = 60, weights: dict[str, float] | None = None) -> list[tuple[str, float, dict[str, int]]]:
    """rankings: {retriever_name: [doc_id best-first]} -> [(doc_id, score, {retriever: rank})]"""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, docs in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for rank, doc in enumerate(dict.fromkeys(docs), start=1):   # dedupe, keep first rank
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
            ranks.setdefault(doc, {})[name] = rank
    return sorted(((d, s, ranks[d]) for d, s in scores.items()), key=lambda x: -x[1])
