"""LangGraph troubleshooting agent with checkpointed memory and token budgets.

    START -> contextualize -> retrieve --(ambiguous code, no family)--> clarify -> remember -> END
                                   \\-> pack_context -> generate -> remember -> END

* contextualize : rewrites follow-ups ("what about the second cause?") into a
                  standalone query using the running summary + active faults,
                  and records actions the user says they already tried.
* retrieve      : hybrid retrieval (graph + BM25 + vector, RRF, rerank).
* clarify       : F0007 means different things on different drives; instead of
                  guessing, ask which drive (one of the multi-step behaviours).
* pack_context  : fills a fixed token budget: graph facts first (densest),
                  then reranked chunks, truncating the last one that fits.
* generate      : LLM answer with chunk citations (or deterministic offline answer).
* remember      : keeps the message history under a token budget by folding old
                  turns into a running summary (RemoveMessage + summary field).

State is persisted per `thread_id` by a LangGraph checkpointer (SQLite on
disk), so a conversation survives API/MCP server restarts.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from rapidfuzz import fuzz

from ..llm import parse_json
from ..retrieval.graph_retriever import detect_families
from ..tokens import count_tokens, truncate_to_tokens
from . import prompts

TRIED = re.compile(r"\b(?:already|tried|have|did|i've|we've)\b[^.?!]*?\b(increased?|checked?|replaced?|set|enabled?|cleaned?|measured?|tightened?|performed?|reset)\b([^.?!]*)", re.I)


CHUNK_ID = re.compile(r"\b[a-z0-9]+-\d{3}-[0-9a-f]{6}\b")
FOLLOW_UP = re.compile(r"\b(it|its|this|that|these|those|still|again|next|else|other|another|second|third|same|then|tried|already)\b", re.I)


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str
    mode: str
    standalone: str
    families: list[str]
    active_faults: list[str]
    tried_actions: list[str]
    pending_question: str
    retrieval: dict
    context: str
    answer: str
    citations: list[dict]
    unverified_citations: list[str]


def _last_human(state: AgentState) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _history_text(msgs: list[AnyMessage], max_tokens: int = 800) -> str:
    out: list[str] = []
    for m in reversed(msgs):
        line = f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        if count_tokens("\n".join(out + [line])) > max_tokens:
            break
        out.insert(0, line)
    return "\n".join(out)


def build_agent(svc, checkpointer=None):
    s, llm, retriever = svc.settings, svc.llm, svc.retriever

    # ------------------------------------------------------------------ nodes
    def contextualize(state: AgentState) -> dict:
        q = _last_human(state)
        tried = list(state.get("tried_actions", []))
        named = detect_families(q, retriever.graph.known_families)
        families = named or state.get("families", [])
        active = state.get("active_faults", [])
        pending = state.get("pending_question", "")
        if pending and named:
            # The previous turn asked "which drive?"; this reply answers it.
            return {"standalone": f"{pending} ({named[0]})", "families": named,
                    "tried_actions": tried, "pending_question": ""}
        if llm is not None:
            hist = _history_text(state["messages"][:-1])
            user = f"Summary so far: {state.get('summary', '')}\nActive faults: {active}\n\n{hist}\n\nLatest message: {q}"
            try:
                d = parse_json(llm.complete(prompts.CONTEXTUALIZE, user, json_mode=True))
                standalone = d.get("standalone_question") or q
                if d.get("search_terms"):                      # LLM query expansion (bridges vocabulary gaps)
                    standalone += " | " + ", ".join(d["search_terms"][:5])
                tried += [t for t in d.get("tried_actions", []) if t not in tried]
                if d.get("equipment_family") and not families:
                    families = detect_families(d["equipment_family"], retriever.graph.known_families)
            except Exception:
                standalone = q
        else:
            # Offline heuristic: carry the active fault into follow-up questions that
            # don't name a fault code themselves.
            standalone = q
            names_own_fault = re.search(r"\bF\s?\d{1,5}\b|\bPR-\d{2}\b", q, re.I)
            if active and not names_own_fault and FOLLOW_UP.search(q):
                standalone = f"{q} (context: {', '.join(a.replace(':', ' ') for a in active[:2])})"
            for m in TRIED.finditer(q):
                tried.append(re.split(r"\b(?:but|and it|and the|however)\b", f"{m.group(1)}{m.group(2)}")[0].strip())
        return {"standalone": standalone, "families": families, "tried_actions": tried, "pending_question": ""}

    def retrieve(state: AgentState) -> dict:
        res = retriever.retrieve(state["standalone"], mode=state.get("mode") or "hybrid",
                                 families=state.get("families") or None)
        active = [c["id"] for c in res.graph.cards] if res.graph and res.graph.cards else state.get("active_faults", [])
        fams = res.families or state.get("families", [])
        return {"retrieval": res.to_dict(), "active_faults": active[:3], "families": fams}

    def needs_clarification(state: AgentState) -> str:
        amb = state["retrieval"].get("ambiguous_codes") or {}
        return "clarify" if amb and not state.get("families") else "pack_context"

    def clarify(state: AgentState) -> dict:
        amb = state["retrieval"]["ambiguous_codes"]
        facts = state["retrieval"]["facts"]
        lines = [f"Fault code {code} means different things on different drives:" for code in amb]
        for f in facts:
            lines.append("- " + f["text"].splitlines()[0])
        lines.append("Which drive are you working on? (e.g. " + " or ".join(sorted({x for v in amb.values() for x in v})) + ")")
        return {"answer": "\n".join(lines), "citations": [], "context": "", "pending_question": state["standalone"]}

    def pack_context(state: AgentState) -> dict:
        r = state["retrieval"]
        budget, parts, used, cites = s.context_token_budget, [], 0, {}
        tried = state.get("tried_actions", [])
        for f in r["facts"]:
            text = f["text"]
            if tried:   # mark actions the user already performed
                text = "\n".join(
                    ln + ("  <-- ALREADY TRIED" if ln.strip().startswith("Action:") and
                          any(fuzz.partial_ratio(t.lower(), ln.lower()) >= 70 for t in tried) else "")
                    for ln in text.splitlines()
                )
            t = count_tokens(text)
            if used + t > budget:
                text = truncate_to_tokens(text, budget - used)
                t = budget - used
            parts.append(text)
            used += t
            for cid in f["chunk_ids"]:
                cites.setdefault(cid, None)
            if used >= budget:
                break
        excerpts = []
        for c in r["chunks"]:
            if used >= budget:
                break
            t = count_tokens(c["text"])
            text = c["text"] if used + t <= budget else truncate_to_tokens(c["text"], budget - used)
            excerpts.append(f"<chunk id=\"{c['id']}\" pages=\"{c['pages'][0]}-{c['pages'][1]}\">\n{text}\n</chunk>")
            used += min(t, budget - used)
            cites.setdefault(c["id"], None)
        by_id = {c["id"]: c for c in r["chunks"]}
        citations = []
        for cid in cites:
            ch = by_id.get(cid) or (svc.chunks.get(cid).model_dump() if svc.chunks.get(cid) else None)
            if ch:
                pages = ch.get("pages") or [ch.get("page_start"), ch.get("page_end")]
                citations.append({"chunk_id": cid, "family": ch["family"], "section": ch["section"], "pages": pages})
        ctx = "KNOWLEDGE GRAPH FACTS:\n" + ("\n\n".join(parts) or "(none)") + "\n\nMANUAL EXCERPTS:\n" + ("\n".join(excerpts) or "(none)")
        if tried:
            ctx += "\n\nALREADY TRIED:\n- " + "\n- ".join(tried)
        return {"context": ctx, "citations": citations}

    def generate(state: AgentState) -> dict:
        q = _last_human(state)
        if llm is not None:
            user = (f"Conversation summary: {state.get('summary') or '(none)'}\n\n"
                    f"{state['context']}\n\nQuestion: {q}\n(Standalone form: {state['standalone']})")
            answer = llm.complete(prompts.ANSWER, user, temperature=0.1)
            # Citation guard: every [chunk-id] the model cites must be in the packed
            # context. Invented ids are flagged rather than silently shown as sources.
            known = {c["chunk_id"] for c in state.get("citations", [])}
            bogus = sorted(set(CHUNK_ID.findall(answer)) - known)
            if bogus:
                answer += f"\n\n(Note: citations {', '.join(bogus)} could not be verified against the retrieved manual excerpts.)"
            return {"answer": answer, "unverified_citations": bogus}
        return {"answer": offline_answer(state), "unverified_citations": []}

    def remember(state: AgentState) -> dict:
        msgs = state["messages"] + [AIMessage(state["answer"])]
        update: dict[str, Any] = {"messages": [AIMessage(state["answer"])]}
        total = sum(count_tokens(str(m.content)) for m in msgs)
        if total > s.history_token_budget and len(msgs) > 4:
            old, keep_from = msgs[:-4], len(msgs) - 4
            old_text = _history_text(old, max_tokens=3000)
            if llm is not None:
                summary = llm.complete(prompts.SUMMARIZE, f"Previous summary: {state.get('summary', '')}\n\n{old_text}")
            else:
                prev = state.get("summary", "")
                prev_q = prev.split(" | ")[0].removeprefix("Earlier questions: ") if prev else ""
                asked = [x for x in [prev_q] if x] + [str(m.content)[:120] for m in old if isinstance(m, HumanMessage)]
                summary = (f"Earlier questions: {'; '.join(asked)}"
                           f" | Active faults: {', '.join(state.get('active_faults', [])) or 'none'}"
                           f" | Tried: {', '.join(state.get('tried_actions', [])) or 'nothing yet'}")
                summary = truncate_to_tokens(summary, 300)
            update["summary"] = summary
            update["messages"] = [RemoveMessage(id=m.id) for m in msgs[:keep_from] if m.id] + update["messages"]
        return update

    # ------------------------------------------------------------------ graph
    g = StateGraph(AgentState)
    for name, fn in [("contextualize", contextualize), ("retrieve", retrieve), ("clarify", clarify),
                     ("pack_context", pack_context), ("generate", generate), ("remember", remember)]:
        g.add_node(name, fn)
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_conditional_edges("retrieve", needs_clarification, {"clarify": "clarify", "pack_context": "pack_context"})
    g.add_edge("clarify", "remember")
    g.add_edge("pack_context", "generate")
    g.add_edge("generate", "remember")
    g.add_edge("remember", END)
    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: Path):
    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: FastAPI runs sync endpoints in a thread pool;
    # SqliteSaver serializes access with its own lock.
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def offline_answer(state: AgentState) -> str:
    """Deterministic answer built from fault cards; used when no LLM is configured."""
    r = state["retrieval"]
    facts = r.get("facts") or []
    tried = state.get("tried_actions", [])
    if not facts:
        if not r["chunks"]:
            return "I could not find anything about this in the ingested manuals."
        top = r["chunks"][0]
        return f"Most relevant manual passage ({top['section']}):\n{top['text']}\n[{top['id']}]"
    out = []
    if len(facts) > 1:
        out.append(f"{len(facts)} faults in the manuals relate to this question:")
    for f in facts:
        lines = f["text"].splitlines()
        if len(facts) > 1:
            out.append("- " + lines[0])
            continue
        out.append(lines[0])
        for ln in lines[1:]:
            if tried and ln.strip().startswith("Action:") and any(fuzz.partial_ratio(t.lower(), ln.lower()) >= 70 for t in tried):
                ln += "  (already tried - skip)"
            out.append(ln)
    if any("Procedure" in ln for ln in out):
        out.append("Safety: isolate the drive and verify the DC link is discharged before opening it or touching terminals.")
    return "\n".join(out)
