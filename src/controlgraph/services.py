"""Dependency container shared by CLI, FastAPI, MCP server and benchmark.

Heavy objects (ONNX models, Neo4j driver, Chroma client) are created lazily
and once, so e.g. `controlgraph stats` does not load an embedding model.
"""
from __future__ import annotations

from functools import cached_property

from .config import Settings, get_settings
from .llm import get_llm


class Services:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    @cached_property
    def llm(self):
        return get_llm(self.settings)

    @cached_property
    def graph(self):
        from .store.graph import get_graph_store

        return get_graph_store(self.settings)

    @cached_property
    def chunks(self):
        from .store.chunks import ChunkStore

        return ChunkStore(self.settings.index_dir / "chunks.json")

    @cached_property
    def embedder(self):
        from .store.embeddings import get_embedder

        return get_embedder(self.settings)

    @cached_property
    def vector(self):
        from .store.vector import ChromaVectorStore

        return ChromaVectorStore(self.settings.index_dir / "chroma", self.embedder)

    @cached_property
    def bm25(self):
        from .store.bm25 import BM25Index

        return BM25Index(self.settings.index_dir / "bm25.json")

    @cached_property
    def reranker(self):
        from .retrieval.rerank import get_reranker

        return get_reranker(self.settings)

    @cached_property
    def retriever(self):
        from .retrieval.hybrid import HybridRetriever

        return HybridRetriever(self.settings, self.chunks, self.graph, self.vector, self.bm25, self.reranker)

    def agent(self, checkpointer=None):
        from .agent.graph import build_agent

        return build_agent(self, checkpointer=checkpointer)

    def close(self):
        if "graph" in self.__dict__:
            self.graph.close()
