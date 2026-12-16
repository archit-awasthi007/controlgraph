"""End-to-end ingestion: PDF -> lines -> chunks -> extraction -> graph + indexes.

Re-ingesting a manual replaces its chunks everywhere (chunk ids are content
hashes, MERGE semantics in Neo4j), so the pipeline is idempotent.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..services import Services
from .chunking import chunk_manual
from .extract import HybridExtractor, LLMExtractor, RuleExtractor
from .normalize import GraphBuilder
from .pdf import parse_pdf

log = logging.getLogger(__name__)


def get_extractor(svc: Services, kind: str = "auto"):
    if kind == "rules" or (kind == "auto" and svc.llm is None):
        return RuleExtractor()
    if svc.llm is None:
        raise RuntimeError("LLM extraction requested but no LLM is configured (set CG_LLM_PROVIDER and an API key)")
    return LLMExtractor(svc.llm) if kind == "llm" else HybridExtractor(svc.llm)


def fault_profiles(graph) -> list[tuple[str, str, str]]:
    """One text per fault: what a technician might describe, in manual words."""
    out = []
    for card in graph.fault_cards(graph.fault_ids()):
        causes = "; ".join(c["text"] for c in card.get("causes") or [])
        out.append((card["id"], card["family"],
                    f"{card['family']} {card['code']} {card['name']}. {card.get('description') or ''} Causes: {causes}"))
    return out


def ingest(paths: list[Path], svc: Services, extractor: str = "auto", reset: bool = False, workers: int = 4) -> dict:
    t0 = time.time()
    ext = get_extractor(svc, extractor)
    if reset:
        svc.graph.reset()
        svc.chunks.clear()
        svc.vector.reset()

    builder = GraphBuilder()
    report = {"extractor": ext.name, "manuals": []}
    new_chunks = []
    for path in paths:
        manual = parse_pdf(path)
        chunks = chunk_manual(manual)
        with ThreadPoolExecutor(max_workers=workers if ext.name != "rules" else 1) as pool:
            extractions = list(pool.map(ext.extract, chunks))
        builder.add_manual(manual, chunks)
        for c, ex in zip(chunks, extractions):
            builder.add_extraction(c, ex)
        svc.chunks.replace_manual(manual.id, chunks)
        new_chunks += chunks
        report["manuals"].append({"id": manual.id, "family": manual.family, "title": manual.title,
                                  "lines": len(manual.lines), "chunks": len(chunks),
                                  "faults": sum(len(e.faults) for e in extractions)})
        log.info("parsed %s: %d chunks", path.name, len(chunks))

    svc.graph.upsert(builder.kg)
    svc.chunks.save()
    svc.vector.add(new_chunks)
    svc.bm25.build(svc.chunks.all())            # BM25 statistics are global -> rebuild over all chunks
    svc.vector.add_fault_profiles(fault_profiles(svc.graph))
    report["graph"] = svc.graph.stats()
    report["seconds"] = round(time.time() - t0, 1)
    return report
