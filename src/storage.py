"""
SQLite persistence.
  - basket_signals   : one row per (event_id, scan_timestamp)
  - stat_arb_signals : one row per detected risk-free triple per scan
  - alerts_sent      : dedupe table so we don't spam the same signal every poll
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Iterator

from .basket_arb import BasketSignal
from .config import CONFIG
from .stat_arb_detector import StatArbSignal

SCHEMA = """
CREATE TABLE IF NOT EXISTS basket_signals (
    event_id            TEXT,
    scan_ts             INTEGER,
    event_title         TEXT,
    event_slug          TEXT,
    n_legs              INTEGER,
    live_legs           INTEGER,
    basket_sum          REAL,
    live_sum            REAL,
    expected_winners    INTEGER,
    remaining_winners   INTEGER,
    tradable_edge_pct   REAL,
    net_edge_pct        REAL,
    ask_side_edge_pct   REAL,
    annualized_edge     REAL,
    direction           TEXT,
    mid_side_cost       REAL,
    ask_side_cost       REAL,
    worst_case_loss_usd REAL,
    worst_case_loss_pct REAL,
    days_to_res         REAL,
    dead_count          INTEGER,
    limit_ladder_json   TEXT,
    PRIMARY KEY (event_id, scan_ts)
);

CREATE TABLE IF NOT EXISTS stat_arb_signals (
    event_id          TEXT,
    scan_ts           INTEGER,
    arb_type          TEXT,
    entity            TEXT,
    event_title       TEXT,
    event_slug        TEXT,
    market_a_slug     TEXT,
    market_b_slug     TEXT,
    market_any_slug   TEXT,
    price_a           REAL,
    price_b           REAL,
    price_any         REAL,
    total_cost        REAL,
    guaranteed_profit REAL,
    gross_roi_pct     REAL,
    net_roi_pct       REAL,
    execution_plan    TEXT,   -- JSON
    PRIMARY KEY (event_id, scan_ts, arb_type, market_a_slug, market_b_slug, market_any_slug)
);

CREATE TABLE IF NOT EXISTS alerts_sent (
    alert_key   TEXT PRIMARY KEY,
    sent_ts     INTEGER
);
"""


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    os.makedirs(os.path.dirname(CONFIG.db_path) or ".", exist_ok=True)
    c = sqlite3.connect(CONFIG.db_path)
    try:
        c.executescript(SCHEMA)
        yield c
        c.commit()
    finally:
        c.close()


def _serialize_ladder(ladder) -> str:
    """Serialize limit_ladder to JSON for SQLite storage."""
    return json.dumps([
        {
            "label": r.label,
            "undercut_pp": r.undercut_pp,
            "total_cost": round(r.total_cost, 4),
            "expected_payout": round(r.expected_payout, 2),
            "locked_profit_usd": round(r.locked_profit_usd, 4),
            "locked_edge_pct": round(r.locked_edge_pct, 2),
            "fill_confidence": r.fill_confidence,
            "per_leg_limit": [(q, round(p, 4)) for q, p in r.per_leg_limit],
        }
        for r in ladder
    ])


def persist_basket_signals(signals: list[BasketSignal]) -> None:
    ts = int(time.time())
    with _conn() as c:
        # Wipe old rows if schema mismatches (user may be upgrading from v1 columns).
        try:
            cols = {row[1] for row in c.execute("PRAGMA table_info(basket_signals)").fetchall()}
            required = {"live_legs", "live_sum", "expected_winners", "ask_side_edge_pct",
                        "worst_case_loss_usd", "limit_ladder_json"}
            if not required.issubset(cols):
                c.execute("DROP TABLE IF EXISTS basket_signals")
                c.executescript(SCHEMA)
        except sqlite3.Error:
            pass
        c.executemany(
            """
            INSERT OR REPLACE INTO basket_signals VALUES
              (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.event_id, ts, s.event_title, s.event_slug,
                    s.n_legs, s.live_legs,
                    s.basket_sum, s.live_sum,
                    s.expected_winners, s.remaining_winners,
                    s.tradable_edge_pct, s.net_edge_pct, s.ask_side_edge_pct,
                    s.annualized_edge_pct, s.direction,
                    s.mid_side_cost, s.ask_side_cost,
                    s.worst_case_loss_usd, s.worst_case_loss_pct,
                    s.days_to_resolution, len(s.dead_outcomes),
                    _serialize_ladder(s.limit_ladder),
                )
                for s in signals
            ],
        )


def already_alerted(alert_key: str, cooldown_seconds: int = 3600) -> bool:
    with _conn() as c:
        row = c.execute(
            "SELECT sent_ts FROM alerts_sent WHERE alert_key = ?", (alert_key,)
        ).fetchone()
    if not row:
        return False
    return (int(time.time()) - int(row[0])) < cooldown_seconds


def mark_alerted(alert_key: str) -> None:
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO alerts_sent VALUES (?, ?)",
            (alert_key, int(time.time())),
        )


def load_recent_signals(limit: int = 200) -> list[tuple]:
    with _conn() as c:
        return c.execute(
            """
            SELECT scan_ts, event_title, event_slug, n_legs, basket_sum,
                   expected_winners, remaining_winners,
                   net_edge_pct, ask_side_edge_pct, annualized_edge,
                   direction, mid_side_cost, ask_side_cost,
                   worst_case_loss_usd, worst_case_loss_pct,
                   days_to_res, dead_count, limit_ladder_json
            FROM basket_signals
            ORDER BY scan_ts DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def persist_stat_arb_signals(signals: list[StatArbSignal]) -> None:
    """Write detected risk-free arbs to SQLite (one row per triple per scan)."""
    if not signals:
        return
    ts = int(time.time())
    with _conn() as c:
        c.executemany(
            """
            INSERT OR REPLACE INTO stat_arb_signals VALUES
              (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.event_id, ts, s.arb_type, s.entity,
                    s.event_title, s.event_slug,
                    s.market_a.slug, s.market_b.slug, s.market_any.slug,
                    s.price_a, s.price_b, s.price_any,
                    s.total_cost, s.guaranteed_profit,
                    s.gross_roi_pct, s.net_roi_pct,
                    json.dumps(s.execution_plan),
                )
                for s in signals
            ],
        )
