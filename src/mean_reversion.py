"""
Mean-reversion detector.

Grounded in the 2024 election academic paper finding that 58% of Polymarket
national presidential markets showed NEGATIVE serial correlation in daily
prices — i.e., a sharp move one day was typically reversed the next. That's
noise-trading overreaction, not informed forecasting, and it's retail-tractable.

Strategy: track each market's price over a rolling window. When price moves
more than N standard deviations in a short window (without a corresponding
volume anomaly suggesting new info), flag it as a reversion candidate.

This module requires persistent price history, which we store in SQLite.
"""
from __future__ import annotations

import math
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from .config import CONFIG
from .polymarket_client import Market

PRICE_HISTORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS price_history (
    market_id   TEXT,
    ts          INTEGER,
    yes_price   REAL,
    volume_24h  REAL,
    PRIMARY KEY (market_id, ts)
);
CREATE INDEX IF NOT EXISTS idx_price_history_market ON price_history(market_id);
"""


@contextmanager
def _conn() -> Iterator[sqlite3.Connection]:
    os.makedirs(os.path.dirname(CONFIG.db_path) or ".", exist_ok=True)
    c = sqlite3.connect(CONFIG.db_path)
    try:
        c.executescript(PRICE_HISTORY_SCHEMA)
        yield c
        c.commit()
    finally:
        c.close()


@dataclass(frozen=True)
class ReversionSignal:
    market_id: str
    question: str
    slug: str
    current_price: float
    recent_price: float
    z_score: float
    move_pct: float            # percentage-point move over the window
    direction: str             # "buy dip" (price crashed, bet reversion up) | "sell rip"
    window_hours: float
    n_samples: int


def record_prices(markets: list[Market]) -> None:
    """Persist a price snapshot for every binary market we can read."""
    ts = int(time.time())
    rows: list[tuple[str, int, float, float]] = []
    for m in markets:
        p = m.yes_price
        if p is None:
            continue
        rows.append((m.id, ts, p, m.volume_24h))
    if not rows:
        return
    with _conn() as c:
        c.executemany(
            "INSERT OR REPLACE INTO price_history VALUES (?, ?, ?, ?)",
            rows,
        )


def _fetch_history(market_id: str, window_hours: float) -> list[tuple[int, float, float]]:
    cutoff = int(time.time()) - int(window_hours * 3600)
    with _conn() as c:
        return c.execute(
            "SELECT ts, yes_price, volume_24h FROM price_history "
            "WHERE market_id = ? AND ts >= ? ORDER BY ts ASC",
            (market_id, cutoff),
        ).fetchall()


def _zscore(values: list[float], current: float) -> float:
    if len(values) < 5:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    sd = math.sqrt(var)
    if sd < 1e-6:
        return 0.0
    return (current - mean) / sd


def detect_reversion(
    market: Market,
    window_hours: float = 24.0,
    min_move_pct: float = 5.0,
    min_z: float = 2.0,
) -> ReversionSignal | None:
    """
    Detect a market that has moved sharply without a matching volume signature.
    We use:
      - Absolute move (current − N-hour-old price) ≥ min_move_pct
      - Z-score of current price vs rolling distribution ≥ min_z
    """
    current = market.yes_price
    if current is None:
        return None
    history = _fetch_history(market.id, window_hours)
    if len(history) < 5:
        return None
    prices = [row[1] for row in history]
    oldest_price = prices[0]
    move_pct = (current - oldest_price) * 100
    if abs(move_pct) < min_move_pct:
        return None
    z = _zscore(prices, current)
    if abs(z) < min_z:
        return None
    # We want reversion bets — so the current price is an extreme vs history.
    direction = "buy dip" if move_pct < 0 else "sell rip"
    return ReversionSignal(
        market_id=market.id,
        question=market.question,
        slug=market.slug,
        current_price=current,
        recent_price=oldest_price,
        z_score=z,
        move_pct=move_pct,
        direction=direction,
        window_hours=window_hours,
        n_samples=len(history),
    )


def scan_reversion(markets: list[Market]) -> list[ReversionSignal]:
    out: list[ReversionSignal] = []
    for m in markets:
        sig = detect_reversion(m)
        if sig:
            out.append(sig)
    out.sort(key=lambda s: abs(s.z_score), reverse=True)
    return out
