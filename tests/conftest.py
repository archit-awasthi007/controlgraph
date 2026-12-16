"""Offline test fixtures: in-memory graph, hash embedder, no reranker, no LLM.

Tests therefore need neither Docker, nor model downloads, nor API keys.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def manuals(tmp_path_factory) -> list[Path]:
    out = tmp_path_factory.mktemp("manuals")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_manuals.py"),
                    "--src", str(ROOT / "data" / "source"), "--out", str(out)], check=True, capture_output=True)
    return sorted(out.glob("*.pdf"))


@pytest.fixture(scope="session")
def svc(manuals, tmp_path_factory):
    from controlgraph.config import Settings
    from controlgraph.ingest.pipeline import ingest
    from controlgraph.services import Services

    data = tmp_path_factory.mktemp("data")
    s = Settings(CG_GRAPH_BACKEND="memory", CG_EMBEDDER="hash", CG_RERANKER="none",
                 CG_LLM_PROVIDER="none", CG_DATA_DIR=data, _env_file=None)
    services = Services(s)
    ingest(manuals, services, reset=True)
    return services
