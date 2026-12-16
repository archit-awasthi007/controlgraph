"""Graph retrieval: entity linking -> traversal -> "fault cards" with provenance.

Steps
1. Detect the equipment family in the question ("XD 200", "xd-700" ...).
2. Link identifiers deterministically (fault codes, PR-xx procedures, Px.xx
   parameters). Identifiers are exact, so no fuzzy matching is needed.
3. If there are none, link free text via the full-text index over fault
   names, cause texts, procedure titles and parameter names
   ("braking resistor" -> Cause nodes).
4. Walk *backwards* from every seed to the faults it explains, then forwards
   from each fault to causes -> corrective actions -> procedures/parameters.
5. Render each fault as a compact, citation-bearing text block ("fact") and
   produce a ranked list of the chunks the facts came from.

Step 4 is what vector search cannot do: the steps of procedure PR-03 live in a
chunk that never mentions F0001, yet they are the answer to "how do I fix
F0001 caused by a cable fault?". The graph connects them through the
Cause -[:RESOLVED_BY]-> Procedure edge.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..ingest.normalize import find_fault_codes, find_parameters, find_procedures


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def detect_families(text: str, known: list[str]) -> list[str]:
    c = _compact(text)
    return [f for f in known if _compact(f) and _compact(f) in c]


@dataclass
class Fact:
    text: str
    chunk_ids: list[str]


@dataclass
class GraphResult:
    families: list[str]
    seeds: list[str]
    cards: list[dict]
    facts: list[Fact]
    chunk_ranking: list[str]
    ambiguous: dict[str, list[str]] = field(default_factory=dict)   # code -> families
    linked_by: str = "none"          # identifier | semantic | lexical | none  (how much to trust the seeds)


class GraphRetriever:
    def __init__(self, graph, max_faults: int = 4, fault_search=None, reranker=None,
                 ce_min: float = 1.0, ce_margin: float = 1.0, cos_min: float = 0.6, cos_margin: float = 0.05):
        """Semantic entity linking for questions without identifiers.

        fault_search(query, k, families) -> [(fault_id, cosine)] over "fault profile"
        documents. Small embedding models put *every* drive-fault profile at cosine
        0.65-0.75 for any drive question, so the raw nearest neighbour is often wrong.
        A wrong seed is worse than none (its chunks get pinned into the context), so
        we only accept a semantic seed that is confidently ahead:
          * with a cross-encoder: rerank the top-8 profiles, accept the best if its
            logit >= ce_min and it beats the runner-up by >= ce_margin;
          * without one: cosine >= cos_min and margin >= cos_margin.
        """
        self.graph, self.max_faults = graph, max_faults
        self.fault_search, self.reranker = fault_search, reranker
        self.ce_min, self.ce_margin, self.cos_min, self.cos_margin = ce_min, ce_margin, cos_min, cos_margin
        self._families: list[str] | None = None

    def semantic_faults(self, query: str, families: list[str] | None) -> list[str]:
        if not self.fault_search:
            return []
        cands = self.fault_search(query, 8, families)
        if not cands:
            return []
        if self.reranker is not None:
            profiles = self.fault_search.__self__.faults.get(ids=[c[0] for c in cands])
            text = dict(zip(profiles["ids"], profiles["documents"]))
            scored = sorted(zip(self.reranker.score(query, [text[c[0]] for c in cands]), [c[0] for c in cands]), reverse=True)
            ok = scored[0][0] >= self.ce_min and (len(scored) == 1 or scored[0][0] - scored[1][0] >= self.ce_margin)
            return [scored[0][1]] if ok else []
        ok = cands[0][1] >= self.cos_min and (len(cands) == 1 or cands[0][1] - cands[1][1] >= self.cos_margin)
        return [cands[0][0]] if ok else []

    @property
    def known_families(self) -> list[str]:
        if self._families is None:
            self._families = self.graph.families()
        return self._families

    def link(self, query: str, families: list[str] | None = None) -> tuple[list[str], list[str], dict, str]:
        fams = families or detect_families(query, self.known_families)
        scope = fams or self.known_families
        idents = find_fault_codes(query) + find_procedures(query) + find_parameters(query)
        seeds = self.graph.nodes_by_ids([f"{fam}:{i}" for i in idents for fam in scope])
        ambiguous: dict[str, list[str]] = {}
        if not fams:
            for code in find_fault_codes(query):
                hit = [s.split(":")[0] for s in seeds if s.endswith(f":{code}")]
                if len(hit) > 1:
                    ambiguous[code] = hit
        if seeds:
            return fams, seeds, ambiguous, "identifier"
        # No identifiers: combine a gated semantic fault match (catches paraphrased
        # symptoms: "cabinet very hot, fan quiet" -> F0005) with full-text entity
        # hits (catches exact component words: "braking resistor" -> causes).
        semantic = self.semantic_faults(query, fams or None)
        lexical = [nid for nid, _, _ in self.graph.search_entities(query, fams or None)]
        seeds = list(dict.fromkeys(semantic + lexical))
        how = "semantic" if semantic else ("lexical" if lexical else "none")
        return fams, seeds, ambiguous, how

    def retrieve(self, query: str, families: list[str] | None = None) -> GraphResult:
        fams, seeds, ambiguous, how = self.link(query, families)
        fault_ids = self.graph.faults_linked_to(seeds)[: self.max_faults] if seeds else []
        cards = self.graph.fault_cards(fault_ids) if fault_ids else []
        facts, ranking = [], []
        for card in cards:
            text, cids = render_card(card)
            facts.append(Fact(text, cids))
            ranking += [c for c in cids if c not in ranking]
        return GraphResult(fams, seeds, cards, facts, ranking, ambiguous, how)


def render_card(card: dict) -> tuple[str, list[str]]:
    """Fault card -> compact text. Every line ends with the chunk it came from."""
    cids: list[str] = []

    def cite(d: dict) -> str:
        c = d.get("defined_in") or (d.get("chunk_ids") or [None])[0]
        if c and c not in cids:
            cids.append(c)
        return f" [{c}]" if c else ""

    head = f"[{card['family']}] {card['code']} {card['name']}"
    if card.get("severity"):
        head += f" (severity: {card['severity']})"
    lines = [head + (f": {card['description']}" if card.get("description") else "") + cite(card)]
    for i, cause in enumerate(card.get("causes") or [], 1):
        lines.append(f"  Cause {i}: {cause['text']}")
        for act in cause.get("actions") or []:
            proc = act["procedure"]
            if proc.get("kind") == "named":
                steps = " ".join(f"({n}) {s}" for n, s in enumerate(proc.get("steps") or [], 1))
                lines.append(f"    Action: {act['action']}")
                lines.append(f"      Procedure {proc['id'].split(':', 1)[1]} {proc.get('title') or ''}: {steps}{cite(proc)}")
            else:
                lines.append(f"    Action: {act['action']}{cite(proc)}")
            for ref in proc.get("refers") or []:
                steps = " ".join(f"({n}) {s}" for n, s in enumerate(ref.get("steps") or [], 1))
                lines.append(f"      Procedure {ref['id'].split(':', 1)[1]} {ref.get('title') or ''}: {steps}{cite(ref)}")
            for prm in proc.get("adjusts") or []:
                desc = f": {prm['description']}" if prm.get("description") else ""
                lines.append(f"      Parameter {prm['id'].split(':', 1)[1]} {prm.get('name') or ''}{desc}{cite(prm)}")
    return "\n".join(lines), cids
