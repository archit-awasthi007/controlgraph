"""Identifier normalization + entity resolution: extractions -> property graph.

Graph model
-----------
(:Equipment {id})-[:HAS_FAULT]->(:FaultCode {id, code, name, severity, description})
(:FaultCode)-[:HAS_CAUSE]->(:Cause {id, text})
(:Cause)-[:RESOLVED_BY {action}]->(:Procedure {id, title, kind, steps})
(:Procedure {kind:'inline'})-[:REFERS_TO]->(:Procedure {kind:'named'})
(:Procedure)-[:ADJUSTS]->(:Parameter {id, name, description})
(:Equipment)-[:DOCUMENTED_IN]->(:Manual) <-[:PART_OF]-(:Chunk {id, text, page_start, page_end})
(any entity)-[:MENTIONED_IN]->(:Chunk)          <- chunk-level provenance

Every node and relationship also carries `chunk_ids`, so any fact the agent
states can be traced back to the exact chunk/page it came from.

Workarounds encoded here
------------------------
* Fault codes are only unique *per equipment family*: F0007 is "Braking resistor
  fault" on the XD-200 but "Encoder signal loss" on the XD-700. Ids are therefore
  namespaced: "XD-200:F0001".
* Codes are written inconsistently ("F1", "F 0001", "Fault 1") -> canonical form.
* The same cause appears under several faults with slightly different wording ->
  conservative merge within a family based on content words (see _cause_id), which
  is what lets the graph answer "which faults share this cause?".
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .models import Chunk, ChunkExtraction, Manual

FAULT_IN_TEXT = re.compile(r"\bF\s?-?(\d{1,5})\b|\bfault\s+(?:code\s+)?F?(\d{1,5})\b", re.I)
PROC_IN_TEXT = re.compile(r"\bPR\s?-?\s?(\d{1,2})\b", re.I)
PARAM_IN_TEXT = re.compile(r"\bP\s?(\d{1,2})\.(\d{2})\b", re.I)
POINTER_ACTION = re.compile(r"^perform procedure PR-\d{2}[\w\s-]*\.?$", re.I)


def norm_fault_code(code: str) -> str:
    m = re.fullmatch(r"\s*(?:F|fault)\s*-?\s*0*(\d{1,5})\s*", code, re.I)
    return f"F{int(m[1]):04d}" if m else code.strip().upper()


def find_fault_codes(text: str) -> list[str]:
    return list(dict.fromkeys(f"F{int(a or b):04d}" for a, b in FAULT_IN_TEXT.findall(text)))


def find_procedures(text: str) -> list[str]:
    return list(dict.fromkeys(f"PR-{int(n):02d}" for n in PROC_IN_TEXT.findall(text)))


def find_parameters(text: str) -> list[str]:
    return list(dict.fromkeys(f"P{int(a)}.{b}" for a, b in PARAM_IN_TEXT.findall(text)))


def _h(text: str) -> str:
    return hashlib.sha1(text.lower().encode()).hexdigest()[:8]


_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to too was with".split())


def _content_words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(".")


@dataclass
class Node:
    label: str
    id: str
    props: dict = field(default_factory=dict)
    chunk_ids: set[str] = field(default_factory=set)


@dataclass
class Rel:
    src: str
    type: str
    dst: str
    props: dict = field(default_factory=dict)
    chunk_ids: set[str] = field(default_factory=set)


@dataclass
class KnowledgeGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    rels: dict[tuple[str, str, str], Rel] = field(default_factory=dict)

    # -- serialization (used by the in-memory backend and for debugging) --
    def to_dict(self) -> dict:
        return {
            "nodes": [{"label": n.label, "id": n.id, "props": n.props, "chunk_ids": sorted(n.chunk_ids)} for n in self.nodes.values()],
            "rels": [{"src": r.src, "type": r.type, "dst": r.dst, "props": r.props, "chunk_ids": sorted(r.chunk_ids)} for r in self.rels.values()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "KnowledgeGraph":
        kg = cls()
        for n in d["nodes"]:
            kg.nodes[n["id"]] = Node(n["label"], n["id"], n["props"], set(n["chunk_ids"]))
        for r in d["rels"]:
            kg.rels[(r["src"], r["type"], r["dst"])] = Rel(r["src"], r["type"], r["dst"], r["props"], set(r["chunk_ids"]))
        return kg

    def merge(self, other: "KnowledgeGraph") -> None:
        for nid, n in other.nodes.items():
            if nid in self.nodes:
                self.nodes[nid].props.update({k: v for k, v in n.props.items() if v})
                self.nodes[nid].chunk_ids |= n.chunk_ids
            else:
                self.nodes[nid] = n
        for key, r in other.rels.items():
            if key in self.rels:
                self.rels[key].chunk_ids |= r.chunk_ids
            else:
                self.rels[key] = r

    def counts(self) -> dict[str, int]:
        c: dict[str, int] = {}
        for n in self.nodes.values():
            c[n.label] = c.get(n.label, 0) + 1
        c["relationships"] = len(self.rels)
        return c


class GraphBuilder:
    def __init__(self, cause_merge_threshold: int = 92):
        self.kg = KnowledgeGraph()
        self.threshold = cause_merge_threshold

    # -- primitives ----------------------------------------------------
    def node(self, label: str, nid: str, chunk_id: str | None = None, **props) -> Node:
        n = self.kg.nodes.get(nid)
        if n is None:
            n = self.kg.nodes[nid] = Node(label, nid)
        for k, v in props.items():
            if v not in (None, "", []) and (k not in n.props or not n.props[k] or k == "steps"):
                n.props[k] = v
        if chunk_id:
            n.chunk_ids.add(chunk_id)
            if label not in ("Chunk", "Manual", "Equipment"):
                self.rel(nid, "MENTIONED_IN", chunk_id)
        return n

    def rel(self, src: str, rtype: str, dst: str, chunk_id: str | None = None, **props) -> Rel:
        key = (src, rtype, dst)
        r = self.kg.rels.get(key)
        if r is None:
            r = self.kg.rels[key] = Rel(src, rtype, dst, dict(props))
        if chunk_id:
            r.chunk_ids.add(chunk_id)
        return r

    # -- domain ----------------------------------------------------------
    def add_manual(self, manual: Manual, chunks: list[Chunk]) -> None:
        self.node("Equipment", manual.family, name=manual.family)
        self.node("Manual", manual.id, title=manual.title, source=manual.source, family=manual.family)
        self.rel(manual.family, "DOCUMENTED_IN", manual.id)
        for c in chunks:
            self.node("Chunk", c.id, text=c.text, section=c.section, kind=c.kind, family=c.family,
                      manual_id=c.manual_id, page_start=c.page_start, page_end=c.page_end)
            self.rel(c.id, "PART_OF", manual.id)

    def _cause_id(self, family: str, text: str) -> str:
        """Entity resolution for causes.

        Pure string similarity is dangerous here: "Acceleration time is too short"
        and "Deceleration time is too short" score 97/100 with token_sort_ratio,
        but are different causes with different fixes (P2.03 vs P2.04). So we
        merge only when the *content words* agree:
          * identical word sets (wording/order/punctuation differences), or
          * one set contains the other, the smaller has >= 4 words and the
            larger adds <= 3 ("Short circuit or insulation failure in the motor
            cable" ~ "Insulation failure in the motor cable"),
        and as a final guard the fuzzy score must still be high.
        """
        key = _clean(text).lower()
        words = _content_words(key)
        for n in self.kg.nodes.values():
            if n.label != "Cause" or n.props.get("family") != family:
                continue
            other = _content_words(n.props["text"])
            small, big = sorted((words, other), key=len)
            same = words == other
            subset = small <= big and len(small) >= 4 and len(big - small) <= 3
            if (same or subset) and fuzz.token_set_ratio(key, n.props["text"].lower()) >= self.threshold:
                return n.id
        return f"{family}:cause:{_h(key)}"

    def _procedure(self, family: str, proc_id: str, cid: str, title: str | None = None, steps=None) -> str:
        nid = f"{family}:{proc_id}"
        n = self.node("Procedure", nid, cid, proc_id=proc_id, title=title, kind="named", family=family, steps=steps)
        if steps and title:          # the defining chunk wins over titles guessed from references
            n.props["title"] = title
            n.props["defined_in"] = cid
        return nid

    def _parameter(self, family: str, pid: str, cid: str, name: str | None = None, description: str | None = None) -> str:
        nid = f"{family}:{pid}"
        n = self.node("Parameter", nid, cid, param_id=pid, name=name, description=description, family=family)
        if description and name:
            n.props["name"] = name
            n.props["defined_in"] = cid
        return nid

    def add_extraction(self, chunk: Chunk, ex: ChunkExtraction) -> None:
        fam, cid = chunk.family, chunk.id
        for p in ex.parameters:
            self._parameter(fam, p.param_id.upper(), cid, p.name, p.description)
        for p in ex.procedures:
            self._procedure(fam, p.proc_id.upper(), cid, p.title, [_clean(s) for s in p.steps])
        for f in ex.faults:
            code = norm_fault_code(f.code)
            fid = f"{fam}:{code}"
            self.node("FaultCode", fid, cid, code=code, name=f.name, severity=f.severity,
                      description=f.description, family=fam, defined_in=cid)
            self.rel(fam, "HAS_FAULT", fid, cid)
            for c in f.causes:
                cause_id = self._cause_id(fam, c.text)
                self.node("Cause", cause_id, cid, text=_clean(c.text), family=fam)
                self.rel(fid, "HAS_CAUSE", cause_id, cid)
                for action in c.actions:
                    self._add_action(fam, cid, cause_id, _clean(action))

    def _add_action(self, fam: str, cid: str, cause_id: str, action: str) -> None:
        refs, params = find_procedures(action), find_parameters(action)
        if refs and POINTER_ACTION.match(action):           # "Perform procedure PR-03 ..."
            for pr in refs:
                title = re.sub(r"^perform procedure\s+", "", action, flags=re.I)
                pnid = self._procedure(fam, pr, cid, title=title)
                self.rel(cause_id, "RESOLVED_BY", pnid, cid, action=action)
            return
        inline = f"{fam}:act:{_h(action)}"
        self.node("Procedure", inline, cid, title=action, kind="inline", family=fam, steps=[action], defined_in=cid)
        self.rel(cause_id, "RESOLVED_BY", inline, cid, action=action)
        for pr in refs:
            self.rel(inline, "REFERS_TO", self._procedure(fam, pr, cid), cid)
        for pid in params:
            self.rel(inline, "ADJUSTS", self._parameter(fam, pid, cid), cid)
