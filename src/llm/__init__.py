"""Optional, provider-agnostic LLM module (disabled by default; lazy-imported only when enabled)."""

from __future__ import annotations

import logging
from typing import Any

from src.core.clock import Clock
from src.core.config import BotConfig
from src.llm.client import (
    AnthropicClient,
    FallbackLLMClient,
    GeminiClient,
    LLMClient,
    LLMClientError,
    LLMInvalidOutputError,
    LLMTimeoutError,
    OllamaLocalClient,
    OpenAICompatibleClient,
    build_llm_client,
)
from src.llm.report import LLMABReportGenerator
from src.llm.repository import LLMDecisionRepository
from src.llm.sanitize import build_feature_payload, sanitize_external_text
from src.llm.schemas import LLMDecisionOutput, parse_and_validate_llm_json
from src.llm.service import LLMService
from src.llm.strategy import LLMStrategy, extract_signal_features
from src.storage.database import Database


def build_llm_runtime(
    config: BotConfig,
    db: Database,
    *,
    clock: Clock | None = None,
    logger: logging.Logger | None = None,
) -> tuple[LLMService, LLMStrategy | None]:
    """Create LLMService and optional experimental LLMStrategy when role=='strategy'."""
    service = LLMService(config, db, clock=clock, logger=logger)
    extra_strategy: Any = None
    if service.active and config.llm.role == "strategy":
        extra_strategy = LLMStrategy(config, service)
    return service, extra_strategy


__all__ = [
    "AnthropicClient",
    "FallbackLLMClient",
    "GeminiClient",
    "LLMABReportGenerator",
    "LLMClient",
    "LLMClientError",
    "LLMDecisionOutput",
    "LLMDecisionRepository",
    "LLMInvalidOutputError",
    "LLMService",
    "LLMStrategy",
    "LLMTimeoutError",
    "OllamaLocalClient",
    "OpenAICompatibleClient",
    "build_feature_payload",
    "build_llm_client",
    "build_llm_runtime",
    "extract_signal_features",
    "parse_and_validate_llm_json",
    "sanitize_external_text",
]
