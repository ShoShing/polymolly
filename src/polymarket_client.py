"""
Polymarket Gamma API client.

Gamma is Polymarket's public read-only metadata/price API. No auth required.
Docs: https://docs.polymarket.com/#gamma-markets-api

Key concept:
    An `event` groups related `markets`. For a "Who will win X" categorical event,
    each candidate is a separate binary market; their YES prices should sum to ~$1.
    That's the structural invariant we exploit for basket arbitrage detection.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

from .config import CONFIG


# ------------ basket-detection helpers ------------

# Phrases that disqualify a market from being a "mutually exclusive + collectively
# exhaustive" basket leg. A market asking "Will X finish top 10?" is NOT mutually
# exclusive with "Will Y finish top 10?" — they can both resolve YES.
_NON_EXCLUSIVE_PATTERNS = (
    r"\btop\s*\d+\b",
    r"\bany\b",
    r"\bat\s+least\b",
    r"\bmore\s+than\b",
    r"\bor\s+more\b",
    r"\bor\s+fewer\b",
    r"\babove\b",
    r"\bbelow\b",
    r"\bover\b",
    r"\bunder\b",
    r"\bbetween\b",
    r"\bexceed\b",
    r"\ball\s+of\b",
    r"\bmake(s)?\s+the\s+playoffs\b",
    r"\breach(es)?\s+(the\s+)?(final|semifinal|quarterfinal|playoff)",
    r"\bqualify\b",
    r"\beliminated\b",
    r"\brelegat(ed|ion)\b",
    r"\bany\s+(trophy|title|major|championship|medal)\b",
    r"\bmedal\b",
    r"\≥|\≤|>=|<=",
    # Multi-actor events — each entity is independent, not a mutually-exclusive basket.
    # "Will <country> recognize Palestine before 2027?" — many countries can, all YES.
    r"\brecogni[sz]e(s|d)?\b",
    r"\blegali[sz]e(s|d)?\b",
    r"\bratif(y|ies|ied)\b",
    r"\bban(s|ned)?\b",
    r"\bapprov(e|es|ed)\b",
    r"\bsanction(s|ed)?\b",
    r"\bsign(s|ed)?\b",
    r"\bjoin(s|ed)?\b",
    r"\badopt(s|ed)?\b",
)
_NON_EXCLUSIVE_RE = re.compile("|".join(_NON_EXCLUSIVE_PATTERNS), re.IGNORECASE)


def _is_non_exclusive_question(q: str) -> bool:
    return bool(_NON_EXCLUSIVE_RE.search(q or ""))


_STOPWORDS = {
    "will", "be", "the", "a", "an", "of", "in", "on", "at", "to", "by", "for",
    "with", "is", "are", "and", "or", "this", "season", "year", "?",
}


def _template_tokens(q: str) -> frozenset[str]:
    """Lowercased non-stopword tokens — used to test template homogeneity."""
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9']+", (q or "").lower())
    return frozenset(w for w in words if w not in _STOPWORDS)


def _legs_share_template(questions: list[str], min_jaccard: float = 0.30) -> bool:
    """
    True if pairwise Jaccard overlap among leg-question tokens is high enough that
    they plausibly share a "Will X win Y?" skeleton (just the X varies).
    """
    tok_sets = [_template_tokens(q) for q in questions if q]
    tok_sets = [s for s in tok_sets if s]
    if len(tok_sets) < 2:
        return False
    overlaps = []
    for i in range(len(tok_sets)):
        for j in range(i + 1, len(tok_sets)):
            a, b = tok_sets[i], tok_sets[j]
            if not a or not b:
                continue
            jac = len(a & b) / len(a | b)
            overlaps.append(jac)
    if not overlaps:
        return False
    # Median pairwise Jaccard — more robust than mean.
    overlaps.sort()
    mid = overlaps[len(overlaps) // 2]
    return mid >= min_jaccard


# ------------ domain types ------------

@dataclass(frozen=True)
class Market:
    """A single binary YES/NO market on Polymarket."""
    id: str
    question: str
    slug: str
    outcomes: list[str]          # typically ["Yes", "No"]
    prices: list[float]          # last trade price per outcome, 0..1
    volume_24h: float
    liquidity: float
    active: bool
    closed: bool
    end_date: str | None

    @property
    def yes_price(self) -> float | None:
        """Return the YES-side price if identifiable, else None."""
        for outcome, price in zip(self.outcomes, self.prices):
            if outcome.strip().lower() in {"yes", "true"}:
                return price
        # Categorical single-outcome markets: first price is the "event happens" probability.
        return self.prices[0] if self.prices else None


@dataclass(frozen=True)
class Event:
    """A group of related markets (e.g., candidates in an election)."""
    id: str
    slug: str
    title: str
    description: str
    category: str | None
    markets: list[Market] = field(default_factory=list)
    volume_24h: float = 0.0

    @property
    def is_basket(self) -> bool:
        """
        True iff this event is plausibly a mutually-exclusive + collectively-exhaustive
        basket (candidates of a single race), as opposed to a thematic event page with
        overlapping "Top N" / "any of …" / threshold markets.

        Layered gates:
          1. ≥3 markets, shared end_date (pre-existing coarse filter).
          2. No leg uses non-exclusive phrasing ("top 10", "any", "at least", …).
          3. Legs share a common question skeleton (high token overlap).
          4. Basket sum of YES prices lands in a plausible range [0.70, 1.50].
             Way outside that range and it's almost certainly not a real basket.
        """
        if len(self.markets) < 3:
            return False
        end_dates = {m.end_date for m in self.markets if m.end_date}
        if len(end_dates) > 1:
            return False

        # Gate 2: any leg that isn't mutually exclusive poisons the whole event.
        if any(_is_non_exclusive_question(m.question) for m in self.markets):
            return False

        # Gate 3: legs must share a template skeleton.
        if not _legs_share_template([m.question for m in self.markets]):
            return False

        # Gate 4: sum sanity — real baskets sit near 1.0.
        yes_prices = [m.yes_price for m in self.markets if m.yes_price is not None]
        if len(yes_prices) < 3:
            return False
        s = sum(yes_prices)
        if not (0.70 <= s <= 1.50):
            return False
        return True


# ------------ client ------------

class PolymarketClient:
    """Thin wrapper over Gamma. Synchronous for simplicity — good enough at 60s polls."""

    def __init__(self, timeout: float = 15.0) -> None:
        self._client = httpx.Client(
            base_url=CONFIG.polymarket_gamma_base,
            timeout=timeout,
            headers={"User-Agent": "polymarket-radar/0.1"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "PolymarketClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ---- raw ----

    def _get(self, path: str, **params: Any) -> Any:
        r = self._client.get(path, params=params)
        r.raise_for_status()
        return r.json()

    # ---- public ----

    def fetch_active_events(
        self,
        limit: int = 100,
        offset: int = 0,
        min_volume: float | None = None,
    ) -> list[Event]:
        """Fetch active, non-closed events with their nested markets."""
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "active": "true",
            "closed": "false",
            "archived": "false",
        }
        raw = self._get("/events", **params)
        events = [self._parse_event(e) for e in raw if e]
        if min_volume is not None:
            events = [e for e in events if e.volume_24h >= min_volume]
        return events

    def fetch_all_active_events(self, page_size: int = 100, hard_cap: int = 2000) -> list[Event]:
        """Paginate through all active events up to a safety cap."""
        out: list[Event] = []
        offset = 0
        while offset < hard_cap:
            batch = self.fetch_active_events(limit=page_size, offset=offset)
            if not batch:
                break
            out.extend(batch)
            if len(batch) < page_size:
                break
            offset += page_size
        return out

    # ---- parsing ----

    @staticmethod
    def _parse_market(raw: dict[str, Any]) -> Market | None:
        try:
            outcomes_raw = raw.get("outcomes") or "[]"
            prices_raw = raw.get("outcomePrices") or "[]"
            outcomes = json.loads(outcomes_raw) if isinstance(outcomes_raw, str) else list(outcomes_raw)
            prices = [float(p) for p in (json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw)]
            return Market(
                id=str(raw.get("id", "")),
                question=str(raw.get("question", "")),
                slug=str(raw.get("slug", "")),
                outcomes=outcomes,
                prices=prices,
                volume_24h=float(raw.get("volume24hr") or 0),
                liquidity=float(raw.get("liquidity") or 0),
                active=bool(raw.get("active", False)),
                closed=bool(raw.get("closed", False)),
                end_date=raw.get("endDate"),
            )
        except (ValueError, TypeError, json.JSONDecodeError):
            return None

    @classmethod
    def _parse_event(cls, raw: dict[str, Any]) -> Event:
        markets_raw: Iterable[dict[str, Any]] = raw.get("markets") or []
        markets = [m for m in (cls._parse_market(m) for m in markets_raw) if m is not None]
        return Event(
            id=str(raw.get("id", "")),
            slug=str(raw.get("slug", "")),
            title=str(raw.get("title", "")),
            description=str(raw.get("description", "") or ""),
            category=raw.get("category"),
            markets=markets,
            volume_24h=float(raw.get("volume24hr") or 0),
        )
