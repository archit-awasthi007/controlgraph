"""Command line interface.

    controlgraph ingest data/manuals/*.pdf --reset
    controlgraph search "F0002 during deceleration" --mode hybrid
    controlgraph chat --thread demo
    controlgraph cypher "MATCH (f:FaultCode) RETURN f.id, f.name LIMIT 5"
    controlgraph stats
    controlgraph bench --ragas
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

from .services import Services


def _print(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="controlgraph")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="parse, extract and index PDF manuals")
    p.add_argument("paths", nargs="+")
    p.add_argument("--extractor", choices=["auto", "rules", "llm", "hybrid"], default="auto")
    p.add_argument("--reset", action="store_true", help="wipe graph and indexes first")

    p = sub.add_parser("search", help="run retrieval only")
    p.add_argument("query")
    p.add_argument("--mode", choices=["vector", "bm25", "graph", "hybrid"], default="hybrid")
    p.add_argument("-k", type=int, default=None)

    p = sub.add_parser("chat", help="interactive troubleshooting chat")
    p.add_argument("--thread", default="cli")

    p = sub.add_parser("ask", help="one question through the agent")
    p.add_argument("question")
    p.add_argument("--thread", default="cli")

    p = sub.add_parser("cypher", help="read-only Cypher against Neo4j")
    p.add_argument("query")

    sub.add_parser("stats", help="graph statistics")

    p = sub.add_parser("bench", help="retrieval benchmark (+ RAGAS)")
    p.add_argument("--testset", default="eval/testset.json")
    p.add_argument("--modes", default="vector,bm25,graph,hybrid")
    p.add_argument("--ragas", action="store_true", help="also run LLM-judged RAGAS metrics")
    p.add_argument("--out", default="eval/results")
    p.add_argument("--rescore", action="store_true", help="re-run only the RAGAS judge on saved answers")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr)
    svc = Services()
    try:
        if args.cmd == "ingest":
            from .ingest.pipeline import ingest

            paths = [Path(x) for pat in args.paths for x in (glob.glob(pat) or [pat])]
            _print(ingest(paths, svc, extractor=args.extractor, reset=args.reset))
        elif args.cmd == "search":
            _print(svc.retriever.retrieve(args.query, mode=args.mode, k=args.k).to_dict())
        elif args.cmd in ("chat", "ask"):
            from langchain_core.messages import HumanMessage

            from .agent.graph import sqlite_checkpointer

            app = svc.agent(checkpointer=sqlite_checkpointer(svc.settings.state_dir / "checkpoints.sqlite"))
            cfg = {"configurable": {"thread_id": args.thread}}
            questions = [args.question] if args.cmd == "ask" else None
            while True:
                q = questions.pop(0) if questions else (None if questions is not None else input("\nyou> ").strip())
                if not q or q in ("exit", "quit"):
                    break
                out = app.invoke({"messages": [HumanMessage(q)]}, cfg)
                print(f"\ncontrolgraph> {out['answer']}")
                if out.get("citations"):
                    print("\nsources: " + "; ".join(f"{c['chunk_id']} ({c['family']} p.{c['pages'][0]})" for c in out["citations"][:6]))
                if questions is not None and not questions:
                    break
        elif args.cmd == "cypher":
            _print(svc.graph.run_read_query(args.query))
        elif args.cmd == "stats":
            _print(svc.graph.stats())
        elif args.cmd == "bench":
            from .eval.benchmark import run_benchmark

            _print(run_benchmark(svc, Path(args.testset), args.modes.split(","), args.ragas or args.rescore,
                                 Path(args.out), rescore=args.rescore))
    finally:
        svc.close()


if __name__ == "__main__":
    main()
