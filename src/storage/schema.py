"""SQLite WAL schema definitions and forward-only migrations."""

from __future__ import annotations

_INITIAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    price REAL NOT NULL,
    change_24h REAL NOT NULL,
    vol_24h REAL NOT NULL,
    vol_1h REAL,
    spread REAL,
    depth_1pct REAL,
    passed_filter INTEGER NOT NULL DEFAULT 0 CHECK (passed_filter IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts ON snapshots (ts);
CREATE INDEX IF NOT EXISTS idx_snapshots_symbol_ts ON snapshots (symbol, ts);

CREATE TABLE IF NOT EXISTS watchlist_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    event TEXT NOT NULL CHECK (event IN ('enter', 'exit', 'update')),
    score REAL NOT NULL,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_watchlist_events_ts ON watchlist_events (ts);
CREATE INDEX IF NOT EXISTS idx_watchlist_events_symbol_ts ON watchlist_events (symbol, ts);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL UNIQUE,
    ts INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    ref_close REAL,
    entry REAL NOT NULL,
    stop REAL NOT NULL,
    tp1 REAL NOT NULL,
    trailing_pct REAL,
    rr REAL NOT NULL,
    size REAL NOT NULL,
    reason_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new'
        CHECK (status IN ('new', 'pending', 'taken', 'ignored', 'expired')),
    mode TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_signals_symbol_ts ON signals (symbol, ts);
CREATE INDEX IF NOT EXISTS idx_signals_status_ts ON signals (status, ts);

CREATE TABLE IF NOT EXISTS signal_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER NOT NULL,
    horizon TEXT NOT NULL,
    price REAL,
    return_pct REAL,
    mfe_pct REAL,
    mae_pct REAL,
    first_touch TEXT NOT NULL DEFAULT 'none'
        CHECK (first_touch IN ('tp', 'sl', 'none')),
    resolved_ts INTEGER NOT NULL,
    FOREIGN KEY (signal_id) REFERENCES signals (id) ON DELETE CASCADE,
    UNIQUE (signal_id, horizon)
);
CREATE INDEX IF NOT EXISTS idx_signal_outcomes_signal_id ON signal_outcomes (signal_id);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id INTEGER,
    symbol TEXT NOT NULL,
    qty REAL NOT NULL,
    entry REAL NOT NULL,
    stop REAL NOT NULL,
    tp1 REAL NOT NULL,
    trailing_state TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'partial_tp1', 'closed')),
    opened_ts INTEGER NOT NULL,
    closed_ts INTEGER,
    mode TEXT NOT NULL,
    FOREIGN KEY (signal_id) REFERENCES signals (id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions (status);
CREATE INDEX IF NOT EXISTS idx_positions_symbol_status ON positions (symbol, status);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id INTEGER,
    client_order_id TEXT UNIQUE,
    exchange_order_id TEXT,
    side TEXT NOT NULL,
    type TEXT NOT NULL,
    price REAL NOT NULL,
    qty REAL NOT NULL,
    status TEXT NOT NULL,
    fee REAL NOT NULL DEFAULT 0.0,
    ts INTEGER NOT NULL,
    FOREIGN KEY (position_id) REFERENCES positions (id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_position_id ON orders (position_id);
CREATE INDEX IF NOT EXISTS idx_orders_ts ON orders (ts);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id INTEGER NOT NULL,
    entry REAL NOT NULL,
    exit REAL NOT NULL,
    qty REAL NOT NULL,
    pnl_net REAL NOT NULL,
    r_multiple REAL NOT NULL,
    fee_total REAL NOT NULL,
    duration INTEGER NOT NULL,
    mfe REAL NOT NULL,
    mae REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    FOREIGN KEY (position_id) REFERENCES positions (id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_trades_position_id ON trades (position_id);

CREATE TABLE IF NOT EXISTS equity_curve (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    equity REAL NOT NULL,
    drawdown REAL NOT NULL,
    mode TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_equity_curve_ts ON equity_curve (ts);

CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    type TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    read INTEGER NOT NULL DEFAULT 0 CHECK (read IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_notifications_read_ts ON notifications (read, ts);

CREATE TABLE IF NOT EXISTS bot_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    command TEXT NOT NULL,
    args TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'done', 'failed'))
);
CREATE INDEX IF NOT EXISTS idx_commands_status_ts ON commands (status, ts);

CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    module TEXT NOT NULL,
    message TEXT NOT NULL,
    traceback TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_errors_ts ON errors (ts);
"""

_LLM_DECISIONS_SQL = """
CREATE TABLE IF NOT EXISTS llm_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    signal_id INTEGER,
    symbol TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('advisor', 'strategy', 'test')),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_json TEXT NOT NULL,
    response_json TEXT NOT NULL DEFAULT '{}',
    decision TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.0,
    risk_score REAL NOT NULL DEFAULT 0.0,
    reasons_json TEXT NOT NULL DEFAULT '[]',
    latency_ms REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'ok',
    error TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (signal_id) REFERENCES signals (id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_decisions_ts ON llm_decisions (ts);
CREATE INDEX IF NOT EXISTS idx_llm_decisions_signal_id ON llm_decisions (signal_id);
CREATE INDEX IF NOT EXISTS idx_llm_decisions_model ON llm_decisions (provider, model, role);
"""

_PORTFOLIO_AND_GAPS_SQL = """
ALTER TABLE signals ADD COLUMN strategy_id TEXT NOT NULL DEFAULT 'three_phase';
ALTER TABLE signals ADD COLUMN frozen_config_hash TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS idx_signals_strategy_ts ON signals (strategy_id, ts);

ALTER TABLE positions ADD COLUMN strategy_id TEXT NOT NULL DEFAULT 'three_phase';
CREATE INDEX IF NOT EXISTS idx_positions_strategy_status ON positions (strategy_id, status);

CREATE TABLE IF NOT EXISTS downtime_gaps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    detected_ts INTEGER NOT NULL,
    prev_ts INTEGER NOT NULL,
    gap_sec INTEGER NOT NULL,
    mode TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_downtime_gaps_ts ON downtime_gaps (detected_ts);
"""

MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "initial_schema", _INITIAL_SCHEMA_SQL),
    (2, "add_llm_decisions", _LLM_DECISIONS_SQL),
    (3, "add_portfolio_strategy_and_gaps", _PORTFOLIO_AND_GAPS_SQL),
]
