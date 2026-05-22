"""
Macro overlay — translate prediction-market probabilities into macro signals.

Reads curated markets (Fed rate decisions, recession, election, etc.) and pulls
matching FRED series (DGS10, DGS3MO, FEDFUNDS, UNRATE) so you can compare what
prediction markets imply vs. what the bond market / FRED data shows.

If FRED_API_KEY is not set, the module gracefully returns just the Polymarket side.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import CONFIG

try:
    from fredapi import Fred
    _FRED_AVAILABLE = True
except ImportError:
    _FRED_AVAILABLE = False


# A short curated list — expand as you identify more monetizable markets.
# Keyword patterns matched against Polymarket event titles (lowercased).
MACRO_TOPICS: dict[str, dict[str, Any]] = {
    "fed_rate_decision": {
        "keywords": ["fed rate", "fomc", "interest rate decision", "rate cut", "rate hike"],
        "fred_series": "FEDFUNDS",
        "fred_label": "Effective Fed Funds Rate",
    },
    "recession": {
        "keywords": ["recession", "gdp contraction", "economic contraction"],
        "fred_series": "USREC",
        "fred_label": "NBER Recession Indicator",
    },
    "10y_yield": {
        "keywords": ["10-year yield", "10y treasury", "bond yield"],
        "fred_series": "DGS10",
        "fred_label": "10-Year Treasury Yield",
    },
    "unemployment": {
        "keywords": ["unemployment", "jobs report", "nfp"],
        "fred_series": "UNRATE",
        "fred_label": "US Unemployment Rate",
    },
}


@dataclass(frozen=True)
class MacroSignal:
    topic: str
    market_title: str
    implied_probability: float
    fred_series: str
    fred_label: str
    fred_latest: float | None
    interpretation: str


def _match_topic(event_title: str) -> str | None:
    title = event_title.lower()
    for topic, cfg in MACRO_TOPICS.items():
        if any(kw in title for kw in cfg["keywords"]):
            return topic
    return None


def _fred_latest(series: str) -> float | None:
    if not (_FRED_AVAILABLE and CONFIG.fred_api_key):
        return None
    try:
        fred = Fred(api_key=CONFIG.fred_api_key)
        s = fred.get_series(series).dropna()
        return float(s.iloc[-1]) if len(s) else None
    except Exception:
        return None


def build_macro_signals(events_with_prices: list[tuple[str, float]]) -> list[MacroSignal]:
    """
    events_with_prices: list of (event_title, implied_probability) pulled from Polymarket.
    Returns a signal per macro topic we recognized.
    """
    signals: list[MacroSignal] = []
    for title, prob in events_with_prices:
        topic = _match_topic(title)
        if not topic:
            continue
        cfg = MACRO_TOPICS[topic]
        latest = _fred_latest(cfg["fred_series"])
        interpretation = _interpret(topic, prob, latest)
        signals.append(
            MacroSignal(
                topic=topic,
                market_title=title,
                implied_probability=prob,
                fred_series=cfg["fred_series"],
                fred_label=cfg["fred_label"],
                fred_latest=latest,
                interpretation=interpretation,
            )
        )
    return signals


def _interpret(topic: str, prob: float, fred_latest: float | None) -> str:
    """Very lightweight narrative — the value is in the data, not the prose."""
    prob_pct = prob * 100
    if topic == "fed_rate_decision":
        lean = "market pricing a cut" if prob_pct > 55 else "market pricing a hold/hike"
        if fred_latest is not None:
            return f"{lean}. Current FFR {fred_latest:.2f}%."
        return lean
    if topic == "recession":
        if prob_pct > 50:
            return f"Recession odds elevated ({prob_pct:.1f}%). Cross-check with yield curve."
        return f"Low recession odds ({prob_pct:.1f}%)."
    return f"Implied probability {prob_pct:.1f}%."
