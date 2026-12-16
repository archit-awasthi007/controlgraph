"""ChromaDB vector store for chunks.

We compute embeddings ourselves and pass them to Chroma rather than letting
Chroma's default embedding function run. Two reasons:
1. The default function silently downloads its own ONNX model on first use.
2. Switching embedders would mix vectors of different models/dimensions in one
   collection. The collection name therefore encodes the embedder, so
   re-indexing with another model creates a fresh collection instead of
   corrupting the old one.
"""
from __future__ import annotations

import re
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..ingest.models import Chunk
from .embeddings import Embedder


class ChromaVectorStore:
    def __init__(self, path: Path, embedder: Embedder):
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self.embedder = embedder
        suffix = re.sub(r"[^a-zA-Z0-9_-]+", "_", embedder.name)[:50]
        self.col = self.client.get_or_create_collection("chunks__" + suffix, metadata={"hnsw:space": "cosine"})
        # One "profile" document per fault (name + description + causes): used for
        # semantic entity linking of symptom questions that contain no fault code.
        self.faults = self.client.get_or_create_collection("faults__" + suffix, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        for attr in ("col", "faults"):
            name = getattr(self, attr).name
            self.client.delete_collection(name)
            setattr(self, attr, self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}))

    def add_fault_profiles(self, profiles: list[tuple[str, str, str]]) -> None:
        """profiles: [(fault_id, family, text)]"""
        if profiles:
            self.faults.upsert(ids=[p[0] for p in profiles], documents=[p[2] for p in profiles],
                               embeddings=self.embedder.embed_documents([p[2] for p in profiles]),
                               metadatas=[{"family": p[1]} for p in profiles])

    def search_faults(self, query: str, k: int = 3, families: list[str] | None = None) -> list[tuple[str, float]]:
        if self.faults.count() == 0:
            return []
        where = {"family": {"$in": families}} if families else None
        r = self.faults.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(k, self.faults.count()), where=where)
        return [(fid, 1.0 - dist) for fid, dist in zip(r["ids"][0], r["distances"][0])]

    def add(self, chunks: list[Chunk], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            self.col.upsert(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                embeddings=self.embedder.embed_documents([c.text for c in part]),
                metadatas=[{"family": c.family, "manual_id": c.manual_id, "kind": c.kind,
                            "page_start": c.page_start, "page_end": c.page_end} for c in part],
            )

    def search(self, query: str, k: int = 10, families: list[str] | None = None) -> list[tuple[str, float]]:
        if self.col.count() == 0:
            return []
        where = {"family": {"$in": families}} if families else None
        r = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(k, self.col.count()), where=where)
        return [(cid, 1.0 - dist) for cid, dist in zip(r["ids"][0], r["distances"][0])]
