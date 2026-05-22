"""
Cross-venue event matcher (Polymarket ↔ Kalshi).

Matching on prediction markets is genuinely hard — same event, different wording.
We use a two-stage approach:

  1. Keyword/title fuzzy match (rapidfuzz token_set_ratio).
  2. End-date proximity filter (resolution within N days).

Outputs spread signals where a matched pair's implied probabilities diverge
beyond a threshold (raw %, before fees).

Until Kalshi is live, this module returns an empty list — the scanner still runs
and the basket-arb detector produces signals from Polymarket alone.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from rapidfuzz import fuzz

from .polymarket_client import Event, Market


@dataclass(frozen=True)
class CrossVenueSignal:
    poly_question: str
    kalshi_question: str
    poly_price: float
    kalshi_price: float
    spread_pct: float  # |p1 - p2| * 100
    direction: str     # "buy polymarket, sell kalshi" | "buy kalshi, sell polymarket"
    match_confidence: int  # 0..100
    poly_end: str | None
    kalshi_end: str | None


def _extract_binary_market(event: Event) -> Market | None:
    """Pick the single YES market for events that are binary yes/no questions."""
    binary = [m for m in event.markets if len(m.outcomes) == 2]
    return binary[0] if len(binary) == 1 else None


def _end_date_close(a: str | None, b: str | None, max_days: int = 14) -> bool:
    if not (a and b):
        return True  # no date info → don't exclude
    try:
        da = datetime.fromisoformat(a.replace("Z", "+00:00"))
        db = datetime.fromisoformat(b.replace("Z", "+00:00"))
        return abs((da - db).days) <= max_days
    except ValueError:
        return True


def match(
    poly_events: Iterable[Event],
    kalshi_events: Iterable[Event],
    min_confidence: int = 85,
    min_spread_pct: float = 3.0,
) -> list[CrossVenueSignal]:
    poly_binary = [(e, m) for e in poly_events if (m := _extract_binary_market(e))]
    kalshi_binary = [(e, m) for e in kalshi_events if (m := _extract_binary_market(e))]

    signals: list[CrossVenueSignal] = []
    for p_event, p_m in poly_binary:
        p_price = p_m.yes_price
        if p_price is None:
            continue
        for k_event, k_m in kalshi_binary:
            conf = fuzz.token_set_ratio(p_m.question.lower(), k_m.question.lower())
            if conf < min_confidence:
                continue
            if not _end_date_close(p_m.end_date, k_m.end_date):
                continue
            k_price = k_m.yes_price
            if k_price is None:
                continue
            spread = abs(p_price - k_price) * 100
            if spread < min_spread_pct:
                continue
            direction = (
                "buy polymarket, sell kalshi"
                if p_price < k_price
                else "buy kalshi, sell polymarket"
            )
            signals.append(
                CrossVenueSignal(
                    poly_question=p_m.question,
                    kalshi_question=k_m.question,
                    poly_price=p_price,
                    kalshi_price=k_price,
                    spread_pct=spread,
                    direction=direction,
                    match_confidence=conf,
                    poly_end=p_m.end_date,
                    kalshi_end=k_m.end_date,
                )
            )
    signals.sort(key=lambda s: s.spread_pct, reverse=True)
    return signals
