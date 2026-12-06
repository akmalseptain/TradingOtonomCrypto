"""Fail-safe LLM service managing quota, daily USD budget, auditing, advisor, and testing."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.models import Signal
from src.llm.client import (
    LLMClient,
    LLMInvalidOutputError,
    LLMTimeoutError,
    build_llm_client,
)
from src.llm.repository import LLMDecisionRepository
from src.llm.sanitize import (
    build_advisor_messages,
    build_feature_payload,
    build_strategy_messages,
)
from src.llm.schemas import LLMDecisionOutput
from src.storage.database import Database
from src.storage.repository import BaseRepository


class LLMService:
    """High-level LLM orchestrator enforcing fail-safe fallbacks, rate/budget limits, and audit."""

    def __init__(
        self,
        config: BotConfig,
        db: Database,
        *,
        client: LLMClient | None = None,
        clock: Clock | None = None,
        env: Mapping[str, str] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.llm")
        self.base_repo = BaseRepository(db, clock=self.clock)
        self.repo = LLMDecisionRepository(db, clock=self.clock)
        self.client: LLMClient | None = (
            client
            if client is not None
            else build_llm_client(config.llm, env=env, logger=self._logger)
        )

    @property
    def active(self) -> bool:
        return bool(self.config.llm.enabled and self.client is not None)

    def _today_key_and_start_ts(self, ref_ts: int) -> tuple[str, int]:
        dt_utc = datetime.fromtimestamp(ref_ts, tz=UTC)
        day_key = self.clock.trading_day_key(self.config.timezone, dt_utc)
        tz = ZoneInfo(self.config.timezone)
        start_local = datetime.strptime(day_key, "%Y-%m-%d").replace(tzinfo=tz)
        return day_key, int(start_local.astimezone(UTC).timestamp())

    def _check_quota(self, symbol: str, role: str, now_ts: int) -> tuple[bool, str]:
        today_key, day_start_ts = self._today_key_and_start_ts(now_ts)
        if self.base_repo.get_state("llm_disabled_day") == today_key:
            return False, "daily_budget_exhausted"

        budget = float(self.config.llm.daily_budget_usd)
        if budget > 0.0:
            spent = self.repo.sum_cost_since(day_start_ts)
            if spent >= budget:
                self.base_repo.set_state("llm_disabled_day", today_key)
                self._logger.warning(
                    "Budget LLM harian (%.4f >= %.4f USD) terlampaui; LLM mati hari ini.",
                    spent,
                    budget,
                )
                self.repo.record_decision(
                    ts=now_ts,
                    signal_id=None,
                    symbol=symbol,
                    role=role,
                    provider=self.client.provider_name if self.client else self.config.llm.provider,
                    model=self.client.model_name if self.client else self.config.llm.model,
                    prompt_obj={},
                    status="budget_exceeded",
                    error=f"daily_budget_usd {spent:.6f} >= {budget:.6f}",
                )
                return False, "daily_budget_exceeded"

        calls_hr = self.repo.count_calls_last_hour(now_ts)
        if calls_hr >= self.config.llm.max_calls_per_hour:
            self._logger.warning(
                "Batas panggilan LLM/jam (%d/%d) tercapai; panggilan diabaikan.",
                calls_hr,
                self.config.llm.max_calls_per_hour,
            )
            self.repo.record_decision(
                ts=now_ts,
                signal_id=None,
                symbol=symbol,
                role=role,
                provider=self.client.provider_name if self.client else self.config.llm.provider,
                model=self.client.model_name if self.client else self.config.llm.model,
                prompt_obj={},
                status="rate_limited",
                error=f"max_calls_per_hour {calls_hr} >= {self.config.llm.max_calls_per_hour}",
            )
            return False, "rate_limit_exceeded"

        return True, "ok"

    def _invoke_and_audit(
        self,
        *,
        symbol: str,
        role: str,
        signal_id: int | None,
        messages: list[dict[str, str]],
        now_ts: int,
    ) -> dict[str, Any] | None:
        if not self.active or self.client is None:
            return None

        quota_ok, _ = self._check_quota(symbol, role, now_ts)
        if not quota_ok:
            return None

        try:
            result = self.client.complete(messages, LLMDecisionOutput, self.config.llm.timeout_sec)
            meta = dict(result.get("_meta") or {})
            decision_id = self.repo.record_decision(
                ts=now_ts,
                signal_id=signal_id,
                symbol=symbol,
                role=role,
                provider=str(meta.get("provider") or self.client.provider_name),
                model=str(meta.get("model") or self.client.model_name),
                prompt_obj=messages,
                response_obj=result,
                decision=str(result["decision"]),
                confidence=float(result["confidence"]),
                risk_score=float(result["risk_score"]),
                reasons=list(result["reasons"]),
                latency_ms=float(meta.get("latency_ms") or 0.0),
                input_tokens=int(meta.get("input_tokens") or 0),
                output_tokens=int(meta.get("output_tokens") or 0),
                cost_usd=float(meta.get("cost_usd") or 0.0),
                status="ok",
                error="",
            )
            meta["decision_id"] = decision_id
            result["_meta"] = meta
            return result
        except LLMTimeoutError as exc:
            self._logger.warning("LLM timeout (%s %s): %s", role, symbol, exc)
            self.repo.record_decision(
                ts=now_ts,
                signal_id=signal_id,
                symbol=symbol,
                role=role,
                provider=self.client.provider_name,
                model=self.client.model_name,
                prompt_obj=messages,
                status="timeout",
                error=str(exc),
            )
            return None
        except LLMInvalidOutputError as exc:
            self._logger.warning("LLM output JSON invalid (%s %s): %s", role, symbol, exc)
            self.repo.record_decision(
                ts=now_ts,
                signal_id=signal_id,
                symbol=symbol,
                role=role,
                provider=self.client.provider_name,
                model=self.client.model_name,
                prompt_obj=messages,
                status="invalid_json",
                error=str(exc),
            )
            return None
        except Exception as exc:
            self._logger.warning("LLM gagal (%s %s): %s", role, symbol, exc)
            self.repo.record_decision(
                ts=now_ts,
                signal_id=signal_id,
                symbol=symbol,
                role=role,
                provider=self.client.provider_name,
                model=self.client.model_name,
                prompt_obj=messages,
                status="error",
                error=str(exc),
            )
            return None

    def advise_signal(
        self,
        signal: Signal,
        signal_id: int | None,
        features: dict[str, Any],
        external_notes: Sequence[str] = (),
        *,
        now_ts: int | None = None,
    ) -> dict[str, Any] | None:
        """Advisor role: evaluate risk/explanation for an existing 3-phase signal."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        enriched = {
            "symbol": signal.symbol,
            "entry": signal.entry,
            "stop": signal.stop,
            "tp1": signal.tp1,
            "rr": signal.rr,
            **features,
        }
        payload = build_feature_payload(enriched, external_notes=external_notes)
        messages = build_advisor_messages(payload)
        return self._invoke_and_audit(
            symbol=signal.symbol,
            role="advisor",
            signal_id=signal_id,
            messages=messages,
            now_ts=ref_now,
        )

    def evaluate_strategy_features(
        self,
        symbol: str,
        features: dict[str, Any],
        external_notes: Sequence[str] = (),
        *,
        now_ts: int | None = None,
    ) -> dict[str, Any] | None:
        """Strategy role: ask LLM whether engineered spot features support an entry."""
        ref_now = int(self.clock.now_ts()) if now_ts is None else int(now_ts)
        payload = build_feature_payload(
            {"symbol": symbol, **features}, external_notes=external_notes
        )
        messages = build_strategy_messages(payload)
        return self._invoke_and_audit(
            symbol=symbol,
            role="strategy",
            signal_id=None,
            messages=messages,
            now_ts=ref_now,
        )

    def test_connection(self) -> dict[str, Any]:
        """Run single schema-validated health probe for `python main.py llm test`."""
        probe_client = self.client
        if probe_client is None:
            from dataclasses import replace

            cfg_enabled = replace(self.config.llm, enabled=True)
            probe_client = build_llm_client(cfg_enabled, logger=self._logger)
        if probe_client is None:
            return {
                "ok": False,
                "error": (
                    "Konfigurasi LLM belum lengkap: isi llm.model, llm.base_url (jika perlu), "
                    f"dan environment key '{self.config.llm.api_key_env}'."
                ),
            }

        now_ts = int(self.clock.now_ts())
        payload = build_feature_payload(
            {
                "symbol": "BTC/USDT",
                "chg_24h_pct": 18.5,
                "vol_ratio": 4.2,
                "pullback_ratio": 0.32,
                "close_above_ema21": True,
                "rr_estimate": 2.0,
            }
        )
        messages = build_advisor_messages(payload)
        try:
            res = probe_client.complete(messages, LLMDecisionOutput, self.config.llm.timeout_sec)
            meta = dict(res.get("_meta") or {})
            self.repo.record_decision(
                ts=now_ts,
                signal_id=None,
                symbol="BTC/USDT",
                role="test",
                provider=str(meta.get("provider") or probe_client.provider_name),
                model=str(meta.get("model") or probe_client.model_name),
                prompt_obj=messages,
                response_obj=res,
                decision=str(res["decision"]),
                confidence=float(res["confidence"]),
                risk_score=float(res["risk_score"]),
                reasons=list(res["reasons"]),
                latency_ms=float(meta.get("latency_ms") or 0.0),
                input_tokens=int(meta.get("input_tokens") or 0),
                output_tokens=int(meta.get("output_tokens") or 0),
                cost_usd=float(meta.get("cost_usd") or 0.0),
                status="ok",
                error="",
            )
            return {
                "ok": True,
                "provider": meta.get("provider"),
                "model": meta.get("model"),
                "latency_ms": meta.get("latency_ms"),
                "input_tokens": meta.get("input_tokens"),
                "output_tokens": meta.get("output_tokens"),
                "cost_usd": meta.get("cost_usd"),
                "output": {k: v for k, v in res.items() if k != "_meta"},
            }
        except Exception as exc:
            self.repo.record_decision(
                ts=now_ts,
                signal_id=None,
                symbol="BTC/USDT",
                role="test",
                provider=probe_client.provider_name,
                model=probe_client.model_name,
                prompt_obj=messages,
                status="error",
                error=str(exc),
            )
            return {"ok": False, "error": str(exc)}
