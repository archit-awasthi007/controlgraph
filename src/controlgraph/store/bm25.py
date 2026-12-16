"""BM25 keyword index.

Why keyword search at all? Technicians type exact identifiers: "F0002",
"P2.04", "PR-03". Dense embeddings are notoriously weak on such tokens (they get
split into sub-word pieces with little meaning), while BM25 matches them exactly.

The tokenizer is the important part: a default `\\w+` tokenizer splits "P2.04"
into "p2" + "04" and "PR-03" into "pr" + "03", destroying the identifier. We keep
identifiers whole and also emit the canonical fault code so "F2", "F 0002" and
"fault 2" all hit "F0002".

The index is persisted as JSON (tokens per chunk) rather than a pickle, so
loading it never executes code, and rebuilt in memory on load (fast: BM25 is
just term statistics).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from ..ingest.normalize import find_fault_codes

STOP = set("""a an and are as at be by for from has have how i if in into is it its of on or
that the their then there these this to was were what when which while why will with my
do does can should i'm we our you your""".split())
IDENT = re.compile(r"\bPR-\d{2}\b|\bP\d{1,2}\.\d{2}\b|\b[A-Z]{1,4}-\d{2,4}\b|\b[a-z0-9]+\b", re.I)


def tokenize(text: str) -> list[str]:
    toks = [t.lower() for t in IDENT.findall(text)]
    toks = [t for t in toks if t not in STOP and len(t) > 1]
    toks += [c.lower() for c in find_fault_codes(text)]
    return toks


class BM25Index:
    def __init__(self, path: Path):
        self.path = path
        self.ids: list[str] = []
        self.families: list[str] = []
        self.tokens: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            self.ids, self.families, self.tokens = d["ids"], d["families"], d["tokens"]
            self._fit()

    def _fit(self):
        self.bm25 = BM25Okapi(self.tokens) if self.tokens else None

    def build(self, chunks) -> None:
        self.ids = [c.id for c in chunks]
        self.families = [c.family for c in chunks]
        self.tokens = [tokenize(c.text) for c in chunks]
        self._fit()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"ids": self.ids, "families": self.families, "tokens": self.tokens}), encoding="utf-8")

    def search(self, query: str, k: int = 10, families: list[str] | None = None) -> list[tuple[str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if families and self.families[i] not in families:
                continue
            out.append((self.ids[i], float(scores[i])))
            if len(out) == k:
                break
        return out
