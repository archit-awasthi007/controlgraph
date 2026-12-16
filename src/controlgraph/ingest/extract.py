"""Chunk -> structured knowledge (faults, causes, actions, procedures, parameters).

Two extractors share one output schema (`ChunkExtraction`):

* RuleExtractor  - deterministic, regex based. Zero cost, runs offline, perfect
  on manuals that follow a known layout. Used for tests and the demo corpus.
* LLMExtractor   - schema-constrained JSON extraction with OpenAI or Gemini, for
  real manuals whose layout varies (tables, prose, multi-column).

LLM output is never trusted blindly: `ground()` drops any cause, action or step
that cannot be found (fuzzily) in the source chunk. That keeps hallucinated
facts out of the graph, which matters more in a troubleshooting tool than
recall does: a wrong corrective action is worse than a missing one.
"""
from __future__ import annotations

import json
import logging
import re

from rapidfuzz import fuzz

from ..llm import LLM, parse_json
from .models import (
    Chunk,
    ChunkExtraction,
    ExtractedCause,
    ExtractedFault,
    ExtractedParameter,
    ExtractedProcedure,
)

log = logging.getLogger(__name__)

FAULT_HDR = re.compile(r"^(F\d{2,5})\s+(.+)$")
PROC_HDR = re.compile(r"^(PR-\d{2})\s+(.+)$")
PARAM_LINE = re.compile(r"^(P\d{1,2}\.\d{2})\s+([^:]{3,60}):\s*(.*)$")
KEY_LINE = re.compile(r"^(Severity|Description|Cause|Action)\s*:\s*(.*)$", re.I)
STEP_LINE = re.compile(r"^Step\s+\d+\s*:\s*(.*)$", re.I)


class RuleExtractor:
    name = "rules"

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        out = ChunkExtraction()
        fault: ExtractedFault | None = None
        proc: ExtractedProcedure | None = None
        for line in chunk.text.splitlines()[1:]:        # skip context header
            line = line.strip()
            if m := FAULT_HDR.match(line):
                fault, proc = ExtractedFault(code=m[1], name=m[2].strip()), None
                out.faults.append(fault)
            elif m := PROC_HDR.match(line):
                proc, fault = ExtractedProcedure(proc_id=m[1], title=m[2].strip()), None
                out.procedures.append(proc)
            elif m := PARAM_LINE.match(line):
                out.parameters.append(ExtractedParameter(param_id=m[1], name=m[2].strip(), description=m[3].strip() or None))
            elif proc and (m := STEP_LINE.match(line)):
                proc.steps.append(m[1].strip())
            elif fault and (m := KEY_LINE.match(line)):
                key, val = m[1].lower(), m[2].strip()
                if key == "severity":
                    fault.severity = val
                elif key == "description":
                    fault.description = val
                elif key == "cause":
                    fault.causes.append(ExtractedCause(text=val))
                elif key == "action" and fault.causes:
                    fault.causes[-1].actions.append(val)
        return out


EXTRACTION_SYSTEM = """You extract troubleshooting knowledge from an excerpt of an industrial drive (VFD) manual.
Return ONLY a JSON object that matches this JSON schema:
{schema}

Rules:
- Extract only what the excerpt states explicitly. Never use outside knowledge.
- Copy cause, action and step texts verbatim (you may drop bullet characters).
- Attach each corrective action to the cause it belongs to. If the manual gives
  actions for the fault as a whole, attach them to every cause listed.
- Fault codes, parameter numbers and procedure ids must be copied exactly.
- If the excerpt contains none of these things, return empty lists."""


class LLMExtractor:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.name = f"llm:{llm.name}"
        self._system = EXTRACTION_SYSTEM.format(schema=json.dumps(ChunkExtraction.model_json_schema()))

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        raw = self.llm.complete(self._system, f"Manual family: {chunk.family}\nExcerpt:\n{chunk.text}", json_mode=True)
        try:
            data = ChunkExtraction.model_validate(parse_json(raw))
        except Exception as e:  # malformed JSON or schema mismatch -> skip chunk, never crash ingestion
            log.warning("extraction failed for %s: %s", chunk.id, e)
            return ChunkExtraction()
        return ground(data, chunk)


def _found(span: str, text: str, threshold: int = 85) -> bool:
    span = span.strip()
    return bool(span) and (span.lower() in text.lower() or fuzz.partial_ratio(span.lower(), text.lower()) >= threshold)


def ground(data: ChunkExtraction, chunk: Chunk) -> ChunkExtraction:
    """Drop extracted spans that do not appear in the chunk (hallucination guard)."""
    t = chunk.text
    faults = []
    for f in data.faults:
        if not _found(f.code, t, 100):
            continue
        causes = []
        for c in f.causes:
            if _found(c.text, t):
                c.actions = [a for a in c.actions if _found(a, t)]
                causes.append(c)
        f.causes = causes
        faults.append(f)
    procs = []
    for p in data.procedures:
        if _found(p.proc_id, t, 100):
            p.steps = [s for s in p.steps if _found(s, t)]
            procs.append(p)
    params = [p for p in data.parameters if _found(p.param_id, t, 100)]
    return ChunkExtraction(faults=faults, procedures=procs, parameters=params)


class HybridExtractor:
    """Rules first; fall back to the LLM only for chunks the rules found nothing in.

    On a mixed corpus this cuts LLM cost to the irregular pages only.
    """

    def __init__(self, llm: LLM):
        self.rules, self.llm = RuleExtractor(), LLMExtractor(llm)
        self.name = f"hybrid:{llm.name}"

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        got = self.rules.extract(chunk)
        if got.faults or got.procedures or got.parameters:
            return got
        if chunk.kind == "section" and not re.search(r"\b(fault|alarm|cause|trip|error)\b", chunk.text, re.I):
            return got                                   # don't pay for intro/safety text
        return self.llm.extract(chunk)
