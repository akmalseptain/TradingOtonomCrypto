"""Provider-agnostic REST LLMClient adapters, retry handling, fallback chain, and builder."""

from __future__ import annotations

import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from src.core.config import LLMConfig, LLMProviderConfig
from src.core.errors import BotError
from src.llm.sanitize import sanitize_external_text
from src.llm.schemas import parse_and_validate_llm_json


class LLMClientError(BotError):
    """Base error for LLM provider failures."""


class LLMTimeoutError(LLMClientError):
    """Raised when an LLM request times out."""


class LLMInvalidOutputError(LLMClientError):
    """Raised when an LLM response is malformed JSON or violates the schema."""


class LLMClient(ABC):
    """Unified chat-completion interface returning schema-validated JSON dict + _meta."""

    provider_name: str
    model_name: str

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]: ...


class _BaseHTTPLLMClient(LLMClient):
    def __init__(
        self,
        provider_cfg: LLMProviderConfig,
        *,
        api_key: str = "",
        temperature: float = 0.1,
        max_retries: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = provider_cfg
        self.provider_name = provider_cfg.provider
        self.model_name = provider_cfg.model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep_fn
        self._logger = logger or logging.getLogger("trading_bot.llm")

    def _compute_cost(self, input_tokens: int, output_tokens: int) -> float:
        in_cost = (max(0, input_tokens) / 1_000_000.0) * float(self.cfg.price_per_1m_input)
        out_cost = (max(0, output_tokens) / 1_000_000.0) * float(self.cfg.price_per_1m_output)
        return round(in_cost + out_cost, 8)

    @abstractmethod
    def _build_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, str], dict[str, Any]]: ...

    @abstractmethod
    def _extract_response(self, data: dict[str, Any]) -> tuple[str, int, int]: ...

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]:
        url, headers, payload = self._build_request(messages)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            t0 = time.monotonic()
            try:
                with httpx.Client(timeout=float(timeout)) as http:
                    resp = http.post(url, headers=headers, json=payload)
                latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

                if resp.status_code in {429, 500, 502, 503, 504}:
                    err_text = sanitize_external_text(resp.text, max_len=200)
                    raise LLMClientError(f"HTTP {resp.status_code}: {err_text}")
                if resp.status_code >= 400:
                    err_text = sanitize_external_text(resp.text, max_len=200)
                    raise LLMClientError(f"HTTP {resp.status_code} non-retryable: {err_text}")

                try:
                    raw_json = resp.json()
                except json.JSONDecodeError as exc:
                    raise LLMInvalidOutputError(f"HTTP body bukan JSON: {exc}") from exc

                raw_text, in_tok, out_tok = self._extract_response(raw_json)
                try:
                    parsed = parse_and_validate_llm_json(raw_text, schema)
                except ValueError as exc:
                    raise LLMInvalidOutputError(str(exc)) from exc

                parsed["_meta"] = {
                    "provider": self.provider_name,
                    "model": self.model_name,
                    "latency_ms": latency_ms,
                    "input_tokens": int(in_tok),
                    "output_tokens": int(out_tok),
                    "cost_usd": self._compute_cost(int(in_tok), int(out_tok)),
                    "raw_text": raw_text,
                }
                return parsed
            except (httpx.TimeoutException, TimeoutError) as exc:
                last_exc = LLMTimeoutError(f"Timeout LLM ({self.provider_name}): {exc}")
            except httpx.HTTPError as exc:
                last_exc = LLMClientError(f"Error koneksi LLM ({self.provider_name}): {exc}")
            except LLMInvalidOutputError:
                raise
            except LLMClientError as exc:
                last_exc = exc
                if "non-retryable" in str(exc):
                    raise

            if attempt < self.max_retries:
                self._sleep(min(2.0, 0.25 * (2**attempt)))

        assert last_exc is not None
        raise last_exc


class OpenAICompatibleClient(_BaseHTTPLLMClient):
    """Adapter for OpenAI-compatible APIs (DeepSeek, OpenRouter, Groq, Together, vLLM, etc.)."""

    def _build_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = self.cfg.base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        return url, headers, payload

    def _extract_response(self, data: dict[str, Any]) -> tuple[str, int, int]:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise LLMInvalidOutputError("Respon OpenAI-compatible tidak memiliki choices")
        content = str(((choices[0].get("message") or {}).get("content")) or "")
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return content, in_tok, out_tok


class AnthropicClient(_BaseHTTPLLMClient):
    """Adapter for Anthropic Messages API."""

    def _build_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = (self.cfg.base_url or "https://api.anthropic.com").rstrip("/")
        url = base if base.endswith("/v1/messages") else f"{base}/v1/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") != "system"
        ]
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": 512,
            "temperature": self.temperature,
            "messages": chat_msgs,
        }
        if system_parts:
            payload["system"] = "\n".join(system_parts)
        return url, headers, payload

    def _extract_response(self, data: dict[str, Any]) -> tuple[str, int, int]:
        blocks = data.get("content") or []
        texts = [
            str(b.get("text") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        return "\n".join(texts), in_tok, out_tok


class GeminiClient(_BaseHTTPLLMClient):
    """Adapter for Google Gemini generateContent REST API."""

    def _build_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = (self.cfg.base_url or "https://generativelanguage.googleapis.com").rstrip("/")
        url = f"{base}/v1beta/models/{self.cfg.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "responseMimeType": "application/json",
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        return url, headers, payload

    def _extract_response(self, data: dict[str, Any]) -> tuple[str, int, int]:
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            raise LLMInvalidOutputError("Respon Gemini tidak memiliki candidates")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0)
        return text, in_tok, out_tok


class OllamaLocalClient(_BaseHTTPLLMClient):
    """Adapter for local Ollama server without external cloud keys."""

    def _build_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        base = (self.cfg.base_url or "http://127.0.0.1:11434").rstrip("/")
        url = base if base.endswith("/api/chat") else f"{base}/api/chat"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
        }
        return url, headers, payload

    def _extract_response(self, data: dict[str, Any]) -> tuple[str, int, int]:
        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        in_tok = int(data.get("prompt_eval_count") or 0)
        out_tok = int(data.get("eval_count") or 0)
        return content, in_tok, out_tok


class FallbackLLMClient(LLMClient):
    """Tries configured primary and fallback clients in sequence, failing safe if all fail."""

    def __init__(self, clients: Sequence[LLMClient]) -> None:
        if not clients:
            raise ValueError("FallbackLLMClient membutuhkan minimal 1 client")
        self.clients = list(clients)
        self.provider_name = self.clients[0].provider_name
        self.model_name = self.clients[0].model_name

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: type[BaseModel],
        timeout: float,
    ) -> dict[str, Any]:
        last_exc: Exception | None = None
        for idx, client in enumerate(self.clients):
            try:
                res = client.complete(messages, schema, timeout)
                meta = dict(res.get("_meta") or {})
                meta["fallback_index"] = idx
                res["_meta"] = meta
                return res
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc


def _is_localhost_url(url: str) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _build_single_adapter(
    pcfg: LLMProviderConfig,
    *,
    temperature: float,
    max_retries: int,
    env_map: Mapping[str, str],
    logger: logging.Logger,
) -> LLMClient | None:
    if not pcfg.model.strip():
        logger.warning("LLM provider '%s' diabaikan: 'model' masih kosong.", pcfg.provider)
        return None

    env_name = pcfg.api_key_env.strip()
    api_key = str(env_map.get(env_name, "") or "").strip() if env_name else ""

    if pcfg.provider == "local":
        return OllamaLocalClient(
            pcfg,
            temperature=temperature,
            max_retries=max_retries,
            logger=logger,
        )

    if pcfg.provider == "openai_compatible":
        if not pcfg.base_url.strip():
            logger.warning("LLM openai_compatible diabaikan: 'base_url' kosong.")
            return None
        if not api_key and not _is_localhost_url(pcfg.base_url):
            logger.warning(
                "LLM openai_compatible diabaikan: env '%s' kosong untuk URL non-lokal.",
                env_name,
            )
            return None
        return OpenAICompatibleClient(
            pcfg,
            api_key=api_key,
            temperature=temperature,
            max_retries=max_retries,
            logger=logger,
        )

    if not api_key:
        logger.warning(
            "LLM provider '%s' diabaikan: API key di env '%s' kosong.",
            pcfg.provider,
            env_name,
        )
        return None

    if pcfg.provider == "anthropic":
        return AnthropicClient(
            pcfg,
            api_key=api_key,
            temperature=temperature,
            max_retries=max_retries,
            logger=logger,
        )
    if pcfg.provider == "gemini":
        return GeminiClient(
            pcfg,
            api_key=api_key,
            temperature=temperature,
            max_retries=max_retries,
            logger=logger,
        )

    logger.warning("LLM provider tidak dikenal: %s", pcfg.provider)
    return None


def build_llm_client(
    llm_cfg: LLMConfig,
    *,
    env: Mapping[str, str] | None = None,
    logger: logging.Logger | None = None,
) -> LLMClient | None:
    """Build primary+fallback LLMClient from config & env, returning None if disabled/incomplete."""
    log = logger or logging.getLogger("trading_bot.llm")
    if not llm_cfg.enabled:
        return None

    env_map = os.environ if env is None else env
    specs: list[LLMProviderConfig] = [
        LLMProviderConfig(
            provider=llm_cfg.provider,
            base_url=llm_cfg.base_url,
            model=llm_cfg.model,
            api_key_env=llm_cfg.api_key_env,
            price_per_1m_input=llm_cfg.price_per_1m_input,
            price_per_1m_output=llm_cfg.price_per_1m_output,
        ),
        *llm_cfg.fallback_providers,
    ]

    adapters: list[LLMClient] = []
    for spec in specs:
        adapter = _build_single_adapter(
            spec,
            temperature=llm_cfg.temperature,
            max_retries=llm_cfg.max_retries,
            env_map=env_map,
            logger=log,
        )
        if adapter is not None:
            adapters.append(adapter)

    if not adapters:
        log.warning(
            "LLM diaktifkan namun tidak ada provider valid (model/API key kosong). "
            "Bot tetap berjalan normal dengan LLM mati."
        )
        return None

    return adapters[0] if len(adapters) == 1 else FallbackLLMClient(adapters)
