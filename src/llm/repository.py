"""SQLite repository for llm_decisions audit log and rate/budget telemetry."""

from __future__ import annotations

import json
from typing import Any

from src.core.clock import Clock, SystemClock
from src.storage.database import Database


class LLMDecisionRepository:
    """Stores every LLM prompt, response, latency, token usage, cost, and error in SQLite."""

    def __init__(self, db: Database, clock: Clock | None = None) -> None:
        self.db = db
        self.clock: Clock = clock if clock is not None else SystemClock()

    def record_decision(
        self,
        *,
        ts: int,
        signal_id: int | None,
        symbol: str,
        role: str,
        provider: str,
        model: str,
        prompt_obj: Any,
        response_obj: Any = None,
        decision: str = "",
        confidence: float = 0.0,
        risk_score: float = 0.0,
        reasons: list[str] | None = None,
        latency_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        status: str = "ok",
        error: str = "",
    ) -> int:
        prompt_json = json.dumps(prompt_obj, ensure_ascii=True, sort_keys=True)
        response_json = (
            json.dumps(response_obj, ensure_ascii=True, sort_keys=True)
            if response_obj is not None
            else "{}"
        )
        reasons_json = json.dumps(reasons or [], ensure_ascii=True)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO llm_decisions (
                    ts, signal_id, symbol, role, provider, model,
                    prompt_json, response_json, decision, confidence, risk_score,
                    reasons_json, latency_ms, input_tokens, output_tokens,
                    cost_usd, status, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    int(ts),
                    signal_id,
                    symbol,
                    role,
                    provider,
                    model,
                    prompt_json,
                    response_json,
                    decision,
                    float(confidence),
                    float(risk_score),
                    reasons_json,
                    float(latency_ms),
                    int(input_tokens),
                    int(output_tokens),
                    float(cost_usd),
                    status,
                    error,
                ),
            )
            return int(cursor.lastrowid or 0)

    def count_calls_last_hour(self, now_ts: int) -> int:
        cutoff = int(now_ts) - 3600
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM llm_decisions
                WHERE ts >= ? AND status NOT IN ('budget_exceeded', 'rate_limited');
                """,
                (cutoff,),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def sum_cost_since(self, since_ts: int) -> float:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM llm_decisions WHERE ts >= ?;",
                (int(since_ts),),
            ).fetchone()
        return float(row["total"]) if row is not None else 0.0

    def list_decisions(self, *, limit: int = 200) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM llm_decisions ORDER BY ts DESC, id DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["reasons"] = json.loads(item["reasons_json"]) if item.get("reasons_json") else []
            out.append(item)
        return out

    def get_latest_for_signal(self, signal_id: int) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM llm_decisions
                WHERE signal_id = ? AND status = 'ok'
                ORDER BY id DESC LIMIT 1;
                """,
                (signal_id,),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["reasons"] = json.loads(item["reasons_json"]) if item.get("reasons_json") else []
        return item

    def attach_signal_id(self, decision_id: int, signal_id: int) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE llm_decisions SET signal_id = ? WHERE id = ?;",
                (int(signal_id), int(decision_id)),
            )
