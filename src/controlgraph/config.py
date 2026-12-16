"""Central configuration, loaded from environment variables / .env.

Every knob that changes behaviour lives here so the CLI, FastAPI app, MCP server
and benchmark all build identical pipelines.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    llm_provider: Literal["openai", "azure", "gemini", "none"] = Field("none", alias="CG_LLM_PROVIDER")
    openai_api_key: str = Field("", alias="OPENAI_API_KEY")
    gemini_api_key: str = Field("", alias="GEMINI_API_KEY")
    openai_model: str = Field("gpt-4.1-mini", alias="CG_OPENAI_MODEL")
    gemini_model: str = Field("gemini-2.5-flash", alias="CG_GEMINI_MODEL")
    # Azure OpenAI: "model" means *deployment name* on Azure.
    azure_endpoint: str = Field("", alias="AZURE_ENDPOINT")
    azure_api_key: str = Field("", alias="AZURE_API_KEY")
    azure_api_version: str = Field("2024-02-15-preview", alias="AZURE_API_VERSION")
    azure_chat_deployment: str = Field("", alias="CG_AZURE_CHAT_DEPLOYMENT")
    azure_embed_deployment: str = Field("", alias="CG_AZURE_EMBED_DEPLOYMENT")
    # Optional stronger model used only as the RAGAS judge (empty = same as chat model).
    judge_model: str = Field("", alias="CG_JUDGE_MODEL")

    # Embeddings / reranking
    embedder: Literal["fastembed", "openai", "azure", "gemini", "hash"] = Field("fastembed", alias="CG_EMBEDDER")
    fastembed_model: str = Field("BAAI/bge-small-en-v1.5", alias="CG_FASTEMBED_MODEL")
    openai_embed_model: str = Field("text-embedding-3-small", alias="CG_OPENAI_EMBED_MODEL")
    gemini_embed_model: str = Field("gemini-embedding-001", alias="CG_GEMINI_EMBED_MODEL")
    reranker: Literal["fastembed", "none"] = Field("fastembed", alias="CG_RERANKER")
    rerank_model: str = Field("Xenova/ms-marco-MiniLM-L-6-v2", alias="CG_RERANK_MODEL")

    # Graph store
    graph_backend: Literal["neo4j", "memory"] = Field("neo4j", alias="CG_GRAPH_BACKEND")
    neo4j_uri: str = Field("bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field("neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field("controlgraph-dev", alias="NEO4J_PASSWORD")
    neo4j_database: str = Field("neo4j", alias="NEO4J_DATABASE")

    # Paths
    data_dir: Path = Field(Path("./data"), alias="CG_DATA_DIR")

    # Retrieval and agent budgets
    top_k: int = Field(6, alias="CG_TOP_K")
    candidate_k: int = Field(20, alias="CG_CANDIDATE_K")
    rrf_k: int = Field(60, alias="CG_RRF_K")
    graph_quota: int = Field(2, alias="CG_GRAPH_QUOTA")
    context_token_budget: int = Field(2500, alias="CG_CONTEXT_TOKEN_BUDGET")
    history_token_budget: int = Field(1200, alias="CG_HISTORY_TOKEN_BUDGET")
    cypher_row_limit: int = Field(200, alias="CG_CYPHER_ROW_LIMIT")
    cypher_timeout_s: float = Field(5.0, alias="CG_CYPHER_TIMEOUT_S")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def llm_enabled(self) -> bool:
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key)
        if self.llm_provider == "azure":
            return bool(self.azure_api_key and self.azure_endpoint and self.azure_chat_deployment)
        return False


@lru_cache
def get_settings() -> Settings:
    return Settings()
