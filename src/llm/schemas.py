"""Strict Pydantic schemas for structured JSON validation of LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


class LLMDecisionOutput(BaseModel):
    """Strict output contract enforced on every LLM advisor or strategy call."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "caution", "reject", "enter_long", "skip"]
    confidence: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=100.0)
    reasons: list[str] = Field(min_length=1, max_length=10)


def extract_json_text(raw_text: str) -> str:
    """Strip optional markdown code fences and isolate the JSON object payload."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def parse_and_validate_llm_json(
    raw_text: str,
    schema: type[BaseModel] = LLMDecisionOutput,
) -> dict[str, Any]:
    """Parse raw LLM output and enforce strict Pydantic validation."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Respons LLM kosong")
    json_str = extract_json_text(raw_text)
    try:
        parsed_obj = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Output LLM bukan JSON valid: {exc}") from exc
    try:
        validated = schema.model_validate(parsed_obj)
    except ValidationError as exc:
        raise ValueError(f"Output JSON LLM melanggar skema: {exc}") from exc
    return validated.model_dump()
