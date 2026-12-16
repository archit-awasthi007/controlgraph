"""Cross-encoder reranking.

Bi-encoders (the vector store) embed query and passage separately, which is fast
but loses query/passage interaction. A cross-encoder reads (query, passage)
together and outputs a relevance score: much more precise, much slower, so we
only run it on the ~20 fused candidates, never the whole corpus.

Default model: Xenova/ms-marco-MiniLM-L-6-v2 via fastembed (ONNX, ~80 MB, CPU).
This avoids pulling PyTorch (~2 GB) just for reranking. sentence-transformers'
CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2") is the same model if you
already have torch installed.
"""
from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class FastEmbedReranker:
    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model)
        self.name = f"fastembed:{model}"

    def score(self, query, passages):
        return [float(s) for s in self.model.rerank(query, passages)] if passages else []


def get_reranker(settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    return FastEmbedReranker(settings.rerank_model)
