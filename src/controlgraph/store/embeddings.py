"""Embedding backends.

* fastembed : local ONNX models (default BAAI/bge-small-en-v1.5, 384-d). No torch,
              no GPU, no API key; ~130 MB download once. Good default for plants
              that cannot send manuals to a cloud API.
* openai    : text-embedding-3-small
* azure     : any Azure OpenAI embedding deployment (e.g. text-embedding-ada-002)
* gemini    : gemini-embedding-001 (asymmetric task types for docs vs queries)
* hash      : deterministic feature hashing. NOT semantic - only for unit tests
              and CI where no model may be downloaded.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from ..config import Settings


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self.client, self.model, self.name = OpenAI(api_key=api_key), model, f"openai:{model}"

    def embed_documents(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            r = self.client.embeddings.create(model=self.model, input=texts[i : i + 256])
            out += [d.embedding for d in r.data]
        return out

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class AzureOpenAIEmbedder(OpenAIEmbedder):
    def __init__(self, endpoint: str, api_key: str, api_version: str, deployment: str):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)
        self.model, self.name = deployment, f"azure:{deployment}"


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str):
        from google import genai

        self.client, self.model, self.name = genai.Client(api_key=api_key), model, f"gemini:{model}"

    def _embed(self, texts, task):
        from google.genai import types

        out = []
        for i in range(0, len(texts), 100):
            r = self.client.models.embed_content(
                model=self.model, contents=texts[i : i + 100],
                config=types.EmbedContentConfig(task_type=task),
            )
            out += [e.values for e in r.embeddings]
        return out

    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim, self.name = dim, f"hash:{dim}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        words = re.findall(r"[a-z0-9.\-]+", text.lower())
        feats = words + [w[i : i + 3] for w in words for i in range(max(1, len(w) - 2))]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def get_embedder(s: Settings) -> Embedder:
    if s.embedder == "openai":
        return OpenAIEmbedder(s.openai_api_key, s.openai_embed_model)
    if s.embedder == "azure":
        return AzureOpenAIEmbedder(s.azure_endpoint, s.azure_api_key, s.azure_api_version, s.azure_embed_deployment)
    if s.embedder == "gemini":
        return GeminiEmbedder(s.gemini_api_key, s.gemini_embed_model)
    if s.embedder == "hash":
        return HashEmbedder()
    return FastEmbedEmbedder(s.fastembed_model)
