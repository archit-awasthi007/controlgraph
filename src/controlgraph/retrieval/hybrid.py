"""Hybrid retriever: graph + BM25 + vector -> RRF -> cross-encoder -> graph quota.

    query --+--> GraphRetriever  --> ranked chunk ids + fault-card facts
            +--> BM25            --> ranked chunk ids
            +--> Chroma (dense)  --> ranked chunk ids
                        |
              Reciprocal Rank Fusion (k=60)
                        |
              top-N candidates -> cross-encoder rerank
                        |
              graph quota: keep the top-g graph chunks
                        |
                     top-k chunks

Graph quota (workaround): the cross-encoder judges each passage against the
query text only. A procedure chunk reached through the graph ("PR-03 Motor
insulation check") shares almost no words with "What does F0001 mean?" and gets
reranked away, even though it is exactly the multi-hop evidence we wanted. We
therefore pin the best `graph_quota` graph chunks into the final list.

`mode` selects a single retriever for the benchmark: vector | bm25 | graph | hybrid.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from ..ingest.models import Chunk
from .fusion import rrf
from .graph_retriever import GraphResult, GraphRetriever, detect_families

MODES = ("vector", "bm25", "graph", "hybrid")


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    mode: str
    families: list[str]
    chunks: list[ScoredChunk]
    graph: GraphResult | None = None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "mode": self.mode,
            "families": self.families,
            "facts": [{"text": f.text, "chunk_ids": f.chunk_ids} for f in (self.graph.facts if self.graph else [])],
            "ambiguous_codes": self.graph.ambiguous if self.graph else {},
            "linked_by": self.graph.linked_by if self.graph else None,
            "chunks": [
                {"id": s.chunk.id, "score": round(s.score, 4), "ranks": s.ranks, "family": s.chunk.family,
                 "section": s.chunk.section, "pages": [s.chunk.page_start, s.chunk.page_end], "text": s.chunk.text}
                for s in self.chunks
            ],
        }


class HybridRetriever:
    def __init__(self, settings: Settings, chunks, graph, vector, bm25, reranker=None):
        self.s, self.chunks, self.vector, self.bm25, self.reranker = settings, chunks, vector, bm25, reranker
        self.graph = GraphRetriever(graph, fault_search=vector.search_faults, reranker=reranker)

    def _sc(self, ids: list[str], scores: list[float] | None = None, name: str = "") -> list[ScoredChunk]:
        out = []
        for i, cid in enumerate(ids):
            c = self.chunks.get(cid)
            if c:
                out.append(ScoredChunk(c, scores[i] if scores else 1.0 / (i + 1), {name: i + 1} if name else {}))
        return out

    def retrieve(self, query: str, mode: str = "hybrid", k: int | None = None, families: list[str] | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        k = k or self.s.top_k
        n = self.s.candidate_k
        fams = families or detect_families(query, self.graph.known_families)

        # Single-retriever modes are *naive baselines*: no entity linking and no
        # family filter, i.e. what a plain vector-RAG or keyword-RAG system does.
        if mode == "vector":
            hits = self.vector.search(query, k, families)
            return RetrievalResult(query, mode, families or [], self._sc([h[0] for h in hits], [h[1] for h in hits], "vector"))
        if mode == "bm25":
            hits = self.bm25.search(query, k, families)
            return RetrievalResult(query, mode, families or [], self._sc([h[0] for h in hits], [h[1] for h in hits], "bm25"))

        g = self.graph.retrieve(query, fams or None)
        if mode == "graph":
            return RetrievalResult(query, mode, fams, self._sc(g.chunk_ranking[:k], name="graph"), g)

        rankings = {
            "graph": g.chunk_ranking[:n],
            "bm25": [h[0] for h in self.bm25.search(query, n, fams or None)],
            "vector": [h[0] for h in self.vector.search(query, n, fams or None)],
        }
        # A weak (lexical-only) entity link gets half a vote in the fusion.
        weights = {"graph": 1.0 if g.linked_by in ("identifier", "semantic") else 0.5}
        fused = rrf(rankings, k=self.s.rrf_k, weights=weights)[:n]
        cands = [ScoredChunk(self.chunks.get(d), s, r) for d, s, r in fused if self.chunks.get(d)]

        if self.reranker and cands:
            scores = self.reranker.score(query, [c.chunk.text for c in cands])
            for c, sc in zip(cands, scores):
                c.ranks["rrf_score"] = round(c.score, 5)  # keep for debugging
                c.score = sc
            cands.sort(key=lambda c: -c.score)

        final = cands[:k]
        # Pin graph evidence only when the entity link is trustworthy. Lexical-only
        # links ("lost" + "motor" -> a cause of F0002) are too weak to override the reranker.
        quota = self.s.graph_quota if g.linked_by in ("identifier", "semantic") else 0
        pinned = [c for c in cands if c.ranks.get("graph", 99) <= quota]
        for p in pinned:
            if p not in final:
                # replace the weakest non-graph item
                for i in range(len(final) - 1, -1, -1):
                    if "graph" not in final[i].ranks or final[i].ranks["graph"] > self.s.graph_quota:
                        final[i] = p
                        break
        final.sort(key=lambda c: -c.score)
        return RetrievalResult(query, mode, fams, final, g)
