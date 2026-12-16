"""Build docs/controlgraph_walkthrough.html from docs/walkthrough_outputs.json.

    uv run python scripts/capture_walkthrough.py   # real outputs of every step
    uv run python scripts/build_walkthrough.py     # -> docs/controlgraph_walkthrough.html

The page is self-contained (inline CSS + SVG, no CDN), so it opens offline.
"""
from __future__ import annotations

import json
from html import escape as e
from pathlib import Path

D = json.loads(Path("docs/walkthrough_outputs.json").read_text(encoding="utf-8"))


def pre(text, cls=""):
    return f'<pre class="out {cls}">{e(text if isinstance(text, str) else json.dumps(text, indent=2, ensure_ascii=False))}</pre>'


def table(rows, cols, headers=None):
    h = "".join(f"<th>{e(c)}</th>" for c in (headers or cols))
    body = "".join("<tr>" + "".join(f"<td>{e(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>"


# ----------------------------------------------------------------- SVG helpers
def box(x, y, w, h, title, sub="", cls="b"):
    t = f'<text x="{x + w / 2}" y="{y + (h / 2 if not sub else h / 2 - 6)}" class="t">{e(title)}</text>'
    s = f'<text x="{x + w / 2}" y="{y + h / 2 + 11}" class="s">{e(sub)}</text>' if sub else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" class="{cls}"/>{t}{s}'


def arrow(x1, y1, x2, y2, label="", dashed=False):
    d = ' stroke-dasharray="5 4"' if dashed else ""
    lab = f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 - 5}" class="l">{e(label)}</text>' if label else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="a"{d} marker-end="url(#ah)"/>{lab}'


DEFS = '<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ahp"/></marker></defs>'


def svg(w, h, body, label):
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{e(label)}" class="dia">{DEFS}{body}</svg>'


ARCH = svg(1000, 430, "".join([
    '<text x="20" y="24" class="lane">INGESTION (offline, once per manual)</text>',
    box(20, 40, 130, 56, "PDF manuals", "vendor docs"),
    box(180, 40, 150, 56, "Parse", "headers, pages"),
    box(360, 40, 150, 56, "Chunk", "fault / procedure"),
    box(540, 40, 150, 56, "Extract", "rules | LLM + grounding"),
    box(720, 40, 160, 56, "Normalize", "ids, entity resolution"),
    arrow(150, 68, 180, 68), arrow(330, 68, 360, 68), arrow(510, 68, 540, 68), arrow(690, 68, 720, 68),
    box(560, 150, 130, 50, "Neo4j graph", "", "st"), box(710, 150, 130, 50, "ChromaDB", "chunks + profiles", "st"),
    box(860, 150, 120, 50, "BM25 index", "", "st"),
    arrow(800, 96, 625, 150), arrow(435, 96, 775, 150), arrow(435, 96, 920, 150),
    '<text x="20" y="250" class="lane">QUERY (per question)</text>',
    box(20, 270, 120, 56, "Technician", "chat / API / MCP"),
    box(165, 270, 140, 56, "Contextualize", "rewrite + expand"),
    box(330, 270, 150, 56, "Hybrid retrieve", "graph+BM25+vector"),
    box(505, 270, 120, 56, "RRF + rerank", "cross-encoder"),
    box(650, 270, 130, 56, "Pack context", "token budget"),
    box(805, 270, 170, 56, "Answer + citations", "LLM or offline"),
    arrow(140, 298, 165, 298), arrow(305, 298, 330, 298), arrow(480, 298, 505, 298), arrow(625, 298, 650, 298),
    arrow(780, 298, 805, 298),
    arrow(405, 270, 620, 200, "", True), arrow(405, 270, 770, 200, "", True), arrow(405, 270, 915, 200, "", True),
    box(805, 360, 170, 50, "SQLite checkpoints", "memory per thread", "st"), arrow(890, 326, 890, 360),
    box(330, 360, 150, 50, "Clarify", "which drive?", "warn"), arrow(405, 326, 405, 360, "ambiguous code"),
]), "Architecture: ingestion and query pipelines")

ONTO = svg(1000, 470, "".join([
    box(40, 40, 170, 60, "Equipment", "Asset (ISO 14224 unit)", "core"),
    box(300, 40, 190, 60, "FaultCode", "Failure mode / alarm", "core"),
    box(590, 40, 170, 60, "Cause", "Failure cause (FMEA)", "core"),
    box(590, 190, 170, 60, "Procedure", "Maintenance task", "core"),
    box(300, 190, 190, 60, "Parameter", "Setpoint / config item", "core"),
    box(40, 190, 170, 60, "Manual", "Controlled document", "core"),
    box(40, 330, 170, 56, "Chunk", "Evidence + page", "core"),
    arrow(210, 70, 300, 70, "HAS_FAULT"), arrow(490, 70, 590, 70, "HAS_CAUSE"),
    arrow(675, 100, 675, 190, "RESOLVED_BY"), arrow(590, 220, 490, 220, "ADJUSTS"),
    arrow(125, 100, 125, 190, "DOCUMENTED_IN"), arrow(125, 330, 125, 250, "PART_OF"),
    arrow(590, 240, 210, 350, "MENTIONED_IN (provenance)", True),
    '<path d="M760,205 C820,170 820,250 760,235" class="a" fill="none" marker-end="url(#ah)"/>',
    '<text x="800" y="205" class="l">REFERS_TO</text>',
    '<text x="840" y="300" class="lane">FUTURE EXTENSIONS</text>',
    box(820, 315, 150, 40, "Site / Line", "", "ext"), box(820, 365, 150, 40, "Work order (CMMS)", "", "ext"),
    box(820, 415, 150, 40, "Spare part / BOM", "", "ext"), box(600, 400, 190, 46, "Sensor tag / alarm (SCADA)", "", "ext"),
    box(330, 400, 190, 46, "Incident / fix outcome", "", "ext"),
]), "Business ontology")

INGEST = svg(1000, 150, "".join([
    box(10, 45, 150, 60, "1 Render/collect", "PDF"), box(185, 45, 150, 60, "2 Parse", "logical lines"),
    box(360, 45, 150, 60, "3 Chunk", "+ context header"), box(535, 45, 150, 60, "4 Extract", "schema JSON"),
    box(710, 45, 130, 60, "5 Graph", "MERGE"), box(865, 45, 125, 60, "6 Index", "Chroma, BM25"),
    arrow(160, 75, 185, 75), arrow(335, 75, 360, 75), arrow(510, 75, 535, 75), arrow(685, 75, 710, 75), arrow(840, 75, 865, 75),
]), "Ingestion steps")

FUNNEL = svg(1000, 250, "".join([
    box(20, 20, 220, 56, "Graph retriever", "entity link → traverse"), box(20, 96, 220, 56, "BM25", "identifier-aware tokens"),
    box(20, 172, 220, 56, "Vector (Chroma)", "bge-small, family filter"),
    box(320, 80, 180, 80, "RRF fusion", "Σ w / (60 + rank)"),
    box(570, 80, 180, 80, "Cross-encoder", "MiniLM on top 20"),
    box(810, 80, 170, 80, "Graph quota", "pin top-2 graph hits"),
    arrow(240, 48, 320, 105), arrow(240, 124, 320, 120), arrow(240, 200, 320, 135),
    arrow(500, 120, 570, 120), arrow(750, 120, 810, 120),
]), "Hybrid retrieval funnel")

AGENT = svg(1000, 230, "".join([
    box(10, 80, 90, 50, "START"), box(130, 80, 140, 50, "contextualize"), box(300, 80, 110, 50, "retrieve"),
    box(450, 20, 130, 50, "clarify", "", "warn"), box(450, 140, 140, 50, "pack_context"), box(620, 140, 120, 50, "generate"),
    box(780, 80, 120, 50, "remember"), box(920, 80, 70, 50, "END"),
    arrow(100, 105, 130, 105), arrow(270, 105, 300, 105), arrow(410, 95, 450, 50, "ambiguous"),
    arrow(410, 115, 450, 160), arrow(590, 165, 620, 165), arrow(740, 160, 780, 120), arrow(580, 45, 780, 95),
    arrow(900, 105, 920, 105),
    '<text x="500" y="222" class="l">State persisted after every node per thread_id (SqliteSaver)</text>',
]), "LangGraph agent")

GUARD = svg(1000, 120, "".join([
    box(10, 30, 150, 60, "Cypher in", "from LLM / user"),
    box(195, 30, 170, 60, "1 Static guard", "no writes, allow-list"),
    box(400, 30, 170, 60, "2 EXPLAIN", "query_type == 'r'"),
    box(605, 30, 170, 60, "3 READ tx", "server refuses writes"),
    box(810, 30, 180, 60, "4 Limits", "5 s timeout, 200 rows"),
    arrow(160, 60, 195, 60), arrow(365, 60, 400, 60), arrow(570, 60, 605, 60), arrow(775, 60, 810, 60),
]), "Read-only Cypher defence in depth")

# ----------------------------------------------------------------- data blocks
p = D["parsed"]
bench = D.get("bench", {})
bench_rows = [{"mode": m, **{k: v for k, v in a.items() if not isinstance(v, dict)}} for m, a in bench.items()]
agent = D["agent"]

AZURE_ANSWER = """The fault you are experiencing when ramping down a heavy flywheel quickly is likely the F0002 DC link
overvoltage fault. This occurs because the DC link voltage exceeded 830 V DC due to the regenerative
energy from the flywheel during rapid deceleration.

To prevent this fault, you should:
1. Increase the deceleration time in parameter P2.04 to allow a slower ramp down ...
2. Verify that the overvoltage controller in parameter P3.10 is enabled (set to 1) ...
3. If the load is regenerative and no braking resistor is installed, perform procedure PR-04
   Braking resistor check and install a braking resistor if none is fitted.
[xd200-007-389123], [xd200-004-9e8836]

-- follow-up: "I already increased the deceleration time and the overvoltage controller is on, it still trips."
Since you already increased the deceleration time (P2.04) and enabled the overvoltage controller (P3.10),
the next likely cause is an overhauling or regenerative load without a braking resistor.
Next step: perform procedure PR-04 Braking resistor check ... [xd200-007-389123, xd200-019-16a33d]"""

USE_CASES = [
    ("Field technician troubleshooting", "Technician at the cabinet", "Fault code or symptom → ranked causes, exact procedure steps, parameters, safety steps, page citations.", "MTTR, first-time-fix rate"),
    ("Remote / OEM support desk", "Service engineer", "Same answers for every caller, across product lines; the clarify step stops F0007-type mix-ups between drive families.", "Escalations, call handling time"),
    ("Maintenance planning (CMMS)", "Planner", "get_fault returns causes → procedures → parameters as structured JSON, ready to pre-fill a work order with steps and spare parts (e.g. XD2-FAN-01).", "Planned vs unplanned work"),
    ("Reliability engineering / FMEA", "Reliability engineer", "Cypher over the graph: shared root causes across faults, procedures with the widest coverage, families with the most trip-type faults.", "Repeat failures, MTBF"),
    ("Multi-vendor fleet harmonisation", "Fleet / asset manager", "Family-namespaced codes make overlaps visible; the same cause can be compared across drive families.", "Training effort, misdiagnosis rate"),
    ("Training and onboarding", "New technicians", "Conversational walkthroughs with citations back to the manual page; history-aware follow-ups.", "Time to competence"),
    ("Safety and audit trail", "HSE / quality", "Every answer cites chunk ids with page numbers; isolation steps are surfaced before procedures; read-only access to the knowledge base.", "Audit findings"),
    ("Engineering copilots", "Controls engineers", "MCP server lets Claude Desktop / Cursor query manuals and the graph while writing PLC or commissioning docs.", "Lookup time"),
]

STEPS = [
    ("s1", "Step 1: Source manuals → PDF",
     "Real vendor manuals are PDFs with running headers, footers and page breaks in the middle of fault entries. The demo corpus (two fictional drives, XD-200 and XD-700) is rendered into PDFs that have exactly those problems, so the parser is tested against realistic input.",
     "Raw text of page 2 as PyMuPDF returns it (note the header and footer lines):", pre(D["raw_page"])),
    ("s2", "Step 2: Parse into logical lines with page numbers",
     "Headers/footers are removed by frequency (only in the top/bottom zone, so repeated safety steps survive), hyphenation is undone, wrapped lines are re-joined unless the next line starts a structural element, and every line keeps its page number for provenance.",
     f"Family <b>{e(p['family'])}</b> detected from PDF metadata, {p['lines']} logical lines. Sample:", pre("\n".join(p["sample"]))),
    ("s3", "Step 3: Structure-aware chunking",
     "One chunk per fault entry, per procedure and per numbered section. Each chunk starts with a context header ([family | section]) so it is still self-explanatory when retrieved alone. Chunk ids are content hashes, stable across runs.",
     f"{len(D['chunks'])} chunks for the XD-200 manual:",
     table(D["chunks"], ["id", "kind", "pages", "section"]) + "<p class='cap'>Chunk text for F0002:</p>" + pre(D["chunk_text"])),
    ("s4", "Step 4: Knowledge extraction (schema-constrained)",
     "The same Pydantic schema is filled either by the rule extractor (offline, exact on this layout) or by an LLM in JSON mode. LLM output is grounded: every cause, action and step must be found in the chunk text or it is dropped. On the demo corpus the Azure gpt-4.1-mini extractor produced the same 38 fault→cause→procedure triples as the rules.",
     "Extraction for the F0002 chunk:", pre(D["extraction"])),
    ("s5", "Step 5: Build the knowledge graph",
     "Identifiers are canonicalized (F2 → F0002) and namespaced by family (XD-200:F0002). Causes are merged only when their content words agree, so 'Acceleration time is too short' never merges with 'Deceleration time is too short'. Every node and edge stores the chunk ids it came from. Neo4j loading is batched UNWIND … MERGE, idempotent.",
     "Graph statistics and the rendered fault card for XD-200:F0002 (every line cites its source chunk):",
     pre(D["stats"]) + pre(D["fault_card"])),
    ("s6", "Step 6: Indexes",
     "Chunks are embedded locally (fastembed, BAAI/bge-small-en-v1.5, ONNX) into ChromaDB; one 'fault profile' per fault is embedded into a second collection for semantic entity linking; BM25 uses a tokenizer that keeps P2.04, PR-03 and XD-200 intact and adds canonical fault codes.",
     "", ""),
    ("s7", "Step 7: Hybrid retrieval",
     "Graph, BM25 and vector rankings are fused with Reciprocal Rank Fusion, reranked with a cross-encoder, and the top graph hits are pinned when the entity link is trustworthy (identifier or confident semantic match). The PR-03 procedure chunk is found through Cause → RESOLVED_BY → Procedure even though it never mentions F0001.",
     f"Query <code>{e(D['retrieval']['query'])}</code>: family {e(str(D['retrieval']['families']))}, linked by <b>{e(D['retrieval']['linked_by'])}</b>. Ranks per retriever and final cross-encoder score:",
     table([{**r, "ranks": ", ".join(f"{k}:{v}" for k, v in r["ranks"].items())} for r in D["retrieval"]["rows"]],
           ["id", "section", "ranks", "rerank"])
     + "<p class='cap'>Same aggregation question in each mode (\"Which XD-200 faults can be caused by insulation failure in the motor cable?\"). Note the naive baselines pull XD-700 sections (section numbers 4/5) into an XD-200 answer:</p>"
     + table([{"mode": m, "sections": " | ".join(v)} for m, v in D["modes"].items()], ["mode", "sections"])),
    ("s8", "Step 8: Agent conversation (LangGraph + memory)",
     "The agent rewrites follow-ups, asks for clarification when a code is ambiguous across families, packs context into a token budget (graph facts first), answers with citations, and folds old turns into a summary. State is checkpointed per thread_id.",
     "Two real conversations (offline mode, deterministic answers):",
     "".join(f"<div class='turn'><div class='q'>👷 {e(t['q'])}</div><div class='meta'>standalone: {e(t['standalone'])} · active faults: {e(', '.join(t['active_faults']))}"
             f"{' · tried: ' + e(', '.join(t['tried'])) if t['tried'] else ''}</div>{pre(t['answer'][:1100] + (' …' if len(t['answer']) > 1100 else ''))}</div>"
             for t in agent)
     + "<p class='cap'>Same scenario with Azure OpenAI gpt-4.1-mini (query expansion bridges \"flywheel\" → deceleration / DC link overvoltage; follow-up skips what was tried):</p>"
     + pre(AZURE_ANSWER, "llm")),
    ("s9", "Step 9: Interfaces: CLI, FastAPI, MCP",
     "The same Services container powers the CLI, the FastAPI app (/chat, /search, /faults, /cypher, /ingest) and an MCP server with six read-only tools (troubleshoot, search_manuals, get_fault, list_equipment, graph_schema, run_cypher) for Claude Desktop and Cursor.",
     "Read-only Cypher, run on Neo4j through the guard: which faults share a cause?", pre(D["cypher"])
     + "<p class='cap'>Static guard decisions:</p>" + table(D["guard"], ["query", "result"])),
    ("s10", "Step 10: Evaluation (deterministic metrics + RAGAS)",
     "18 questions with content-based evidence labels. Deterministic metrics run without any API key; RAGAS context recall, context precision and faithfulness were judged by gpt-4.1 on Azure.",
     "Latest benchmark (Azure run):",
     table(bench_rows, ["mode", "evidence_recall", "complete", "mrr", "context_recall", "context_precision", "faithfulness", "avg_latency_s"])
     + "<p class='cap'>Hybrid finds all evidence for every question and improves context recall over the vector-only baseline (0.87 → 1.00). Faithfulness did not improve (0.91 vs 0.93), and BM25 alone is strong on this small, consistent corpus.</p>"),
]

steps_html = ""
for sid, title, expl, cap, body in STEPS:
    dia = {"s1": INGEST, "s7": FUNNEL, "s8": AGENT, "s9": GUARD}.get(sid, "")
    steps_html += f"""<section id="{sid}"><h2>{e(title)}</h2><p>{e(expl)}</p>{dia}
{'<p class="cap">' + cap + '</p>' if cap else ''}{body}</section>"""

WORKAROUNDS = [
    ("Same code, different meaning", "F0007 is a braking-resistor fault on XD-200 and encoder loss on XD-700", "Family-namespaced ids + clarify node"),
    ("Fuzzy merge merged opposites", "'Acceleration…' and 'Deceleration time is too short' scored 97/100", "Content-word set rule + fuzzy guard"),
    ("Reranker drops multi-hop evidence", "Procedure chunks share few words with the question", "Graph quota, only for trusted links"),
    ("Weak lexical entity links", "'lost … motor' matched an unrelated F0002 cause", "IDF scoring, link confidence, half weight in RRF"),
    ("Symptoms without vocabulary", "'flywheel', 'speed feedback' not in the manual", "LLM query expansion (search_terms)"),
    ("Identifiers split by tokenizers", "P2.04 → p2, 04", "Identifier-aware BM25 tokenizer"),
    ("No read-only users in Neo4j Community", "LLM-written Cypher could delete the graph", "4-layer guard: regex, EXPLAIN, READ tx, limits"),
    ("Header/footer noise vs real repeats", "Safety step repeated on most pages", "Only header/footer zones are candidates"),
    ("Azure deployments ≠ model names", "gpt-4.1-mini deployed as GPT35TURBO", "Deployment-name settings, deployment listing API"),
    ("RAGAS judge failures", "Closed event loop, truncated judgments", "One event loop, max_tokens 4096, --rescore"),
]

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ControlGraph: Graph RAG troubleshooting agent, end-to-end walkthrough</title>
<style>
:root {{ --bg:#f7f7f5; --card:#fff; --ink:#1d1f23; --mute:#5d6470; --line:#d9dce1; --acc:#2a5bd7; --acc2:#0f8a6a; --warn:#b26b00; --code:#f1f3f6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#15171a; --card:#1d2024; --ink:#e7e9ec; --mute:#a2a9b4; --line:#343941; --acc:#7da2ff; --acc2:#4cc9a1; --warn:#f0b35c; --code:#24282d; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
header {{ padding:48px 24px 24px; max-width:1180px; margin:auto; }}
header h1 {{ font-size:2rem; margin:0 0 8px; letter-spacing:-.01em }}
header p {{ color:var(--mute); max-width:780px; margin:0 }}
.layout {{ display:grid; grid-template-columns:230px 1fr; gap:28px; max-width:1180px; margin:auto; padding:0 24px 80px; }}
nav {{ position:sticky; top:16px; align-self:start; font-size:.9rem; }}
nav a {{ display:block; color:var(--mute); text-decoration:none; padding:3px 0 3px 10px; border-left:2px solid var(--line) }}
nav a:hover {{ color:var(--acc); border-color:var(--acc) }}
main {{ min-width:0 }}
section {{ overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:24px 28px; margin-bottom:22px; }}
h2 {{ margin:0 0 10px; font-size:1.3rem }} h3 {{ margin:18px 0 6px; font-size:1.05rem }}
p {{ max-width:860px }} .cap {{ color:var(--mute); font-size:.92rem; margin:14px 0 6px }}
pre.out {{ background:var(--code); border:1px solid var(--line); border-radius:8px; padding:12px 14px; overflow:auto; font:12.5px/1.5 ui-monospace,Consolas,monospace; max-height:380px; white-space:pre-wrap; }}
pre.llm {{ border-left:3px solid var(--acc2) }}
table {{ border-collapse:collapse; width:100%; font-size:.86rem; margin:6px 0 }}
th,td {{ border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top }}
th {{ color:var(--mute); font-weight:600 }}
code {{ background:var(--code); padding:1px 5px; border-radius:4px; font-size:.9em }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:12px }}
.card {{ border:1px solid var(--line); border-radius:10px; padding:12px 14px }}
.card b {{ display:block; margin-bottom:4px }} .card .who {{ color:var(--acc2); font-size:.82rem }} .card .kpi {{ color:var(--mute); font-size:.82rem; margin-top:6px }}
.turn {{ margin:10px 0 }} .turn .q {{ font-weight:600 }} .turn .meta {{ color:var(--mute); font-size:.82rem; margin:2px 0 4px }}
.kpis {{ display:flex; gap:12px; flex-wrap:wrap; margin-top:18px }}
.kpis div {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 16px }}
.kpis b {{ display:block; font-size:1.4rem }} .kpis span {{ color:var(--mute); font-size:.82rem }}
svg.dia {{ width:100%; height:auto; margin:10px 0 }}
svg .b {{ fill:var(--card); stroke:var(--acc); stroke-width:1.4 }} svg .st {{ fill:var(--code); stroke:var(--acc2); stroke-width:1.4 }}
svg .core {{ fill:var(--card); stroke:var(--acc2); stroke-width:1.8 }} svg .ext {{ fill:none; stroke:var(--mute); stroke-dasharray:5 4 }}
svg .warn {{ fill:var(--card); stroke:var(--warn); stroke-width:1.4 }}
svg .t {{ fill:var(--ink); font:600 13px system-ui,sans-serif; text-anchor:middle; dominant-baseline:middle }}
svg .s {{ fill:var(--mute); font:11px system-ui,sans-serif; text-anchor:middle; dominant-baseline:middle }}
svg .l {{ fill:var(--mute); font:10.5px system-ui,sans-serif; text-anchor:middle }}
svg .lane {{ fill:var(--mute); font:600 11px system-ui,sans-serif; letter-spacing:.06em }}
svg .a {{ stroke:var(--mute); stroke-width:1.3 }} svg .ahp {{ fill:var(--mute) }}
@media (max-width:860px) {{ .layout {{ grid-template-columns:1fr }} nav {{ display:none }} }}
</style></head><body>
<header>
<h1>ControlGraph: Graph RAG troubleshooting agent</h1>
<p>Turns industrial drive (VFD) manuals into a knowledge graph of equipment, fault codes, causes, procedures and parameters with page-level provenance, and answers technicians through a hybrid-retrieval LangGraph agent exposed over CLI, FastAPI and MCP. Every output on this page was produced by the actual code (<code>scripts/capture_walkthrough.py</code>).</p>
<div class="kpis">
<div><b>{D['stats'].get('FaultCode', '')}</b><span>fault codes</span></div>
<div><b>{D['stats'].get('Cause', '')}</b><span>causes</span></div>
<div><b>{D['stats'].get('Procedure', '')}</b><span>procedures</span></div>
<div><b>{D['stats'].get('relationships', '')}</b><span>relationships</span></div>
<div><b>{bench.get('hybrid', {}).get('complete', '')}</b><span>hybrid: questions with all evidence</span></div>
<div><b>{bench.get('vector', {}).get('context_recall', '')} → {bench.get('hybrid', {}).get('context_recall', '')}</b><span>RAGAS context recall, vector → hybrid</span></div>
</div>
</header>
<div class="layout">
<nav>
<a href="#problem">Problem</a><a href="#ontology">Business ontology</a><a href="#usecases">Use cases</a><a href="#arch">Architecture</a>
{''.join(f'<a href="#{s[0]}">{e(s[1].split(":")[0])}: {e(s[1].split(": ", 1)[1][:26])}</a>' for s in STEPS)}
<a href="#workarounds">Workarounds</a><a href="#stack">Tech stack</a><a href="#run">How to run</a>
</nav>
<main>
<section id="problem"><h2>The problem</h2>
<p>A troubleshooting manual is a graph written as text: <i>equipment → fault code → cause → corrective action → procedure / parameter</i>. The evidence for one answer is scattered: the fault table says "perform PR-03", the steps of PR-03 are two pages later and never mention the fault. Plain vector RAG retrieves the chunks most <i>similar</i> to the question and fails in three predictable ways:</p>
<table><thead><tr><th>Question</th><th>Why top-k similarity fails</th><th>What ControlGraph does</th></tr></thead><tbody>
<tr><td>"F0001 on my XD-200, how do I check the cable?"</td><td>Procedure chunk is not similar to the question (multi-hop)</td><td>Traverses Cause → RESOLVED_BY → Procedure</td></tr>
<tr><td>"Which faults can a bad braking resistor cause?"</td><td>Needs every matching entry, not the k most similar (aggregation)</td><td>Walks back from the cause to all linked faults</td></tr>
<tr><td>"What does F0007 mean?"</td><td>Two drives, two meanings; embeddings cannot tell them apart</td><td>Family-namespaced ids and a clarification question</td></tr>
<tr><td>"P2.04", "PR-03", "F 2"</td><td>Identifiers are split into meaningless sub-word tokens</td><td>Identifier-aware BM25 + canonical codes</td></tr>
</tbody></table></section>

<section id="ontology"><h2>Business ontology</h2>
<p>The graph schema is a small maintenance ontology. Each node type maps to a concept that maintenance organisations already manage (ISO 14224 reliability data, FMEA, CMMS work instructions), which is what makes the graph useful beyond chat.</p>
{ONTO}
<table><thead><tr><th>Entity</th><th>Business meaning</th><th>Key / properties</th><th>Example</th></tr></thead><tbody>
<tr><td>Equipment</td><td>Asset type / product family</td><td>id</td><td>XD-200</td></tr>
<tr><td>FaultCode</td><td>Failure mode as reported by the asset (alarm/trip)</td><td>family:code, name, severity, description</td><td>XD-200:F0002 DC link overvoltage (Trip)</td></tr>
<tr><td>Cause</td><td>Failure cause / root cause (FMEA "cause")</td><td>text, shared across faults when identical</td><td>Insulation failure in the motor cable or windings</td></tr>
<tr><td>Procedure</td><td>Maintenance task / work instruction (named PR-xx, or inline action)</td><td>title, steps[], kind</td><td>PR-03 Motor insulation check (5 steps)</td></tr>
<tr><td>Parameter</td><td>Configuration item / setpoint</td><td>family:Px.xx, name, description</td><td>P2.04 Deceleration time, default 5.0 s</td></tr>
<tr><td>Manual, Chunk</td><td>Controlled document and its evidence passages</td><td>page_start, page_end, section</td><td>xd200-007-389123, p.2</td></tr>
</tbody></table>
<p class="cap">Relationships carry provenance (<code>chunk_ids</code>) and, for RESOLVED_BY, the verbatim corrective action. The dashed nodes are natural extensions: linking SCADA alarm tags to FaultCode, CMMS work orders and their outcomes to Procedure, and spare parts to steps would turn the graph into a closed-loop reliability model.</p></section>

<section id="usecases"><h2>Use cases</h2><div class="grid">
{''.join(f'<div class="card"><b>{e(t)}</b><div class="who">{e(w)}</div>{e(d)}<div class="kpi">KPI: {e(k)}</div></div>' for t, w, d, k in USE_CASES)}
</div></section>

<section id="arch"><h2>Architecture</h2><p>Ingestion runs once per manual and fills three stores; the query path fuses them. The JSON in-memory graph is a drop-in replacement for Neo4j when Docker is not available.</p>{ARCH}</section>

{steps_html}

<section id="workarounds"><h2>Problems hit and workarounds</h2>
{table([{"problem": a, "symptom": b, "fix": c} for a, b, c in WORKAROUNDS], ["problem", "symptom", "fix"])}
<p class="cap">Full write-up with root causes: <code>docs/04-workarounds.md</code>.</p></section>

<section id="stack"><h2>Technology stack and why</h2>
<table><thead><tr><th>Layer</th><th>Choice</th><th>Why</th></tr></thead><tbody>
<tr><td>Parsing</td><td>PyMuPDF</td><td>Fast, page-aware text with reading order</td></tr>
<tr><td>Graph</td><td>Neo4j 5 Community (or JSON twin)</td><td>Typed traversal, full-text index, Cypher for analytics</td></tr>
<tr><td>Vectors</td><td>ChromaDB + fastembed bge-small (ONNX)</td><td>Local, no GPU, no API key; OpenAI / Azure / Gemini embeddings optional</td></tr>
<tr><td>Keywords</td><td>rank-bm25 with identifier-aware tokenizer</td><td>Exact codes and parameter numbers</td></tr>
<tr><td>Fusion / rerank</td><td>RRF (k=60) + MS MARCO MiniLM cross-encoder</td><td>Score-free fusion; precise reranking of 20 candidates</td></tr>
<tr><td>Agent</td><td>LangGraph + SqliteSaver</td><td>Explicit, testable control flow; durable memory per thread</td></tr>
<tr><td>LLMs</td><td>OpenAI, Azure OpenAI, Gemini (or none)</td><td>Extraction, rewriting/expansion, answers; offline mode is deterministic</td></tr>
<tr><td>Serving</td><td>FastAPI, MCP Python SDK 2.x</td><td>HTTP for apps; MCP for Claude Desktop / Cursor</td></tr>
<tr><td>Evaluation</td><td>RAGAS 0.4 + deterministic metrics</td><td>LLM-judged quality plus reproducible CI metrics</td></tr>
<tr><td>Ops</td><td>Docker Compose, uv, pytest</td><td>One-command Neo4j; reproducible env; 33 tests</td></tr>
</tbody></table></section>

<section id="run"><h2>How to run</h2>
<pre class="out">uv venv --python 3.12 .venv && uv sync --extra dev --extra eval
copy .env.example .env            # choose graph backend and LLM provider
docker compose up -d neo4j        # or CG_GRAPH_BACKEND=memory
uv run python scripts/make_sample_manuals.py
uv run controlgraph ingest "data/manuals/*.pdf" --reset
uv run controlgraph chat --thread demo
uv run uvicorn controlgraph.api.app:app          # http://localhost:8000/docs
uv run controlgraph bench --ragas                # needs an LLM provider
uv run pytest</pre>
<p class="cap">Demo manuals describe fictional products ("ExampleDrive"); drop your own PDFs into <code>data/manuals/</code>.</p></section>
</main></div></body></html>"""

Path("docs/controlgraph_walkthrough.html").write_text(HTML, encoding="utf-8")
print("wrote docs/controlgraph_walkthrough.html", len(HTML) // 1024, "KB")
