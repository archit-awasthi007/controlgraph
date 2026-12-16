"""Chunk table: the single source of truth for chunk text and provenance.

All retrievers (graph, BM25, vector) return chunk *ids*; text and page numbers
are looked up here, so a citation is identical whichever retriever found it.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..ingest.models import Chunk


class ChunkStore:
    def __init__(self, path: Path):
        self.path = path
        self.chunks: dict[str, Chunk] = {}
        if path.exists():
            for d in json.loads(path.read_text(encoding="utf-8")):
                c = Chunk.model_validate(d)
                self.chunks[c.id] = c

    def replace_manual(self, manual_id: str, chunks: list[Chunk]) -> None:
        self.chunks = {k: v for k, v in self.chunks.items() if v.manual_id != manual_id}
        self.chunks.update({c.id: c for c in chunks})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([c.model_dump() for c in self.chunks.values()], indent=0), encoding="utf-8")

    def get(self, cid: str) -> Chunk | None:
        return self.chunks.get(cid)

    def all(self) -> list[Chunk]:
        return list(self.chunks.values())

    def clear(self) -> None:
        self.chunks = {}
