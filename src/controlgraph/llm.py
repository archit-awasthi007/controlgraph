"""Thin provider-agnostic LLM wrapper (OpenAI, Azure OpenAI or Gemini).

We call the vendor SDKs directly instead of through LangChain chat models: the
agent only needs "system + user -> text" and "-> JSON", and keeping the surface
this small makes swapping providers (or mocking in tests) trivial.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Protocol

from .config import Settings

log = logging.getLogger(__name__)


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, *, json_mode: bool = False, temperature: float = 0.0) -> str: ...


def _retry(fn, attempts: int = 4):
    """Exponential backoff for 429/5xx; vendor SDK errors differ, so catch broadly."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == attempts - 1:
                raise
            wait = 2 ** i
            log.warning("LLM call failed (%s), retrying in %ss", type(e).__name__, wait)
            time.sleep(wait)


class OpenAILLM:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.name = f"openai:{model}"

    def complete(self, system, user, *, json_mode=False, temperature=0.0):
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}

        def call():
            r = self.client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **kwargs,
            )
            return r.choices[0].message.content or ""

        return _retry(call)


class AzureOpenAILLM(OpenAILLM):
    """Same chat-completions API; Azure routes by *deployment name* instead of model id."""

    def __init__(self, endpoint: str, api_key: str, api_version: str, deployment: str):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)
        self.model = deployment
        self.name = f"azure:{deployment}"


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.name = f"gemini:{model}"

    def complete(self, system, user, *, json_mode=False, temperature=0.0):
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        return _retry(lambda: self.client.models.generate_content(model=self.model, contents=user, config=cfg).text or "")


def get_llm(settings: Settings) -> LLM | None:
    """Return the configured LLM, or None for offline (rule-based) mode."""
    if not settings.llm_enabled:
        return None
    if settings.llm_provider == "openai":
        return OpenAILLM(settings.openai_api_key, settings.openai_model)
    if settings.llm_provider == "azure":
        return AzureOpenAILLM(settings.azure_endpoint, settings.azure_api_key,
                              settings.azure_api_version, settings.azure_chat_deployment)
    return GeminiLLM(settings.gemini_api_key, settings.gemini_model)


def parse_json(text: str) -> dict:
    """Models sometimes wrap JSON in ``` fences even in JSON mode; strip them."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(t)
