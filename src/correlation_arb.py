"""
Cross-Market Correlation Mispricing detector.

Catches the arbitrage opportunities that slip past basket_arb and intra_market_arb:
when *independent* markets on the same underlying entity price inconsistently
against each other, violating basic probability axioms.

-------------------------------------------------------------------------------
Core math (three hard constraints — all must hold under consistent pricing)
-------------------------------------------------------------------------------

For any entity E and mutually related binary markets:

  (1) SUBSET:               A ⊆ B  ⇒  P(A) ≤ P(B)
      ─ e.g., A = "E wins the League", B = "E wins any trophy"
      ─ If P(A) > P(B) + tolerance → mispricing
      ─ Arb: buy B's YES, sell A's YES

  (2) UNION LOWER BOUND:    P(A ∪ B) ≥ max(P(A), P(B))
      ─ If umbrella < max(specifics) → mispricing
      ─ Arb: buy umbrella YES, sell specific YES

  (3) UNION UPPER BOUND:    P(A ∪ B) ≤ P(A) + P(B)  (Bonferroni)
      ─ If umbrella > Σ specifics + tolerance → mispricing
      ─ Arb: sell umbrella YES, buy specific YES(s)

Example (the soccer case you specified):
  Market A: "Team Red wins League"         → P_A
  Market B: "Team Red wins any trophy"     → P_B
  Market C: "Team Red wins Cup"            → P_C

  Consistent pricing requires all of:
      P_A ≤ P_B
      P_C ≤ P_B
      max(P_A, P_C) ≤ P_B ≤ P_A + P_C

  If P_A = 0.30, P_C = 0.15, P_B = 0.25:
      max(P_A, P_C) = 0.30  >  0.25 = P_B
      → (2) VIOLATED by 5pp → BUY P_B YES, SELL P_A YES at equal notional
      → Locked PnL on resolution regardless of who wins what.

-------------------------------------------------------------------------------
Entity extraction strategy
-------------------------------------------------------------------------------

Polymarket questions follow tight templates. We parse:
    "Will <ENTITY> win <OBJECT>?"             → specific
    "Will <ENTITY> win any <CATEGORY>?"       → umbrella
    "Will <ENTITY> be <STATE>?"               → specific (elimination etc.)

Entities are matched across markets using rapidfuzz token_set_ratio (threshold 90)
to handle capitalization / accents / "FC" suffixes. This is deliberately conservative
— false positives on entity matching would create phantom arb signals, which is worse
than missing a real one.

-------------------------------------------------------------------------------
Frictions
-------------------------------------------------------------------------------

Two-leg correlation trade incurs roughly: spread + gas + slippage on both legs.
We charge 0.6% total (vs 0.3% for intra-market) because you're fighting two books.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .polymarket_client import Event, Market


# Round-trip friction for a two-leg correlation trade.
CORRELATION_FRICTION_PCT = 0.6

# Tolerance (in probability points) before flagging a violation. Below this,
# the gap is probably within normal spread noise, not a real edge.
DEFAULT_MIN_GAP_PCT = 2.0

# rapidfuzz threshold for deciding two entity strings refer to the same entity.
_ENTITY_MATCH_THRESHOLD = 90


# ------------------------------------------------------------------
# Entity + market-type extraction
# ------------------------------------------------------------------

_UMBRELLA_PATTERNS = re.compile(
    r"\b(any\s+(trophy|title|major|championship|cup|medal)|"
    r"any\s+of\s+the|win\s+anything|win\s+a\s+(trophy|title|major)|"
    r"at\s+least\s+one\s+(trophy|title))\b",
    re.IGNORECASE,
)

_SPECIFIC_WIN_RE = re.compile(
    r"^\s*will\s+(?P<entity>.+?)\s+"
    r"(win|secure|claim|be\s+the|lift|take\s+home)\s+"
    r"(the\s+)?(?P<object>.+?)\s*\??\s*$",
    re.IGNORECASE,
)

_UMBRELLA_Q_RE = re.compile(
    r"^\s*will\s+(?P<entity>.+?)\s+"
    r"(win|claim|secure|lift)\s+"
    r"(?P<umbrella>any\s+(trophy|title|major|championship|cup|medal).*?)\s*\??\s*$",
    re.IGNORECASE,
)

_STATE_RE = re.compile(
    r"^\s*will\s+(?P<entity>.+?)\s+(be|become|get)\s+(?P<state>.+?)\s*\??\s*$",
    re.IGNORECASE,
)


def _clean_entity(raw: str) -> str:
    """Normalize an entity string for fuzzy matching."""
    s = raw.strip()
    # Strip common noise suffixes.
    s = re.sub(r"\b(fc|f\.c\.|ac|sc|cf)\b\.?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" ?.,")
    return s


@dataclass(frozen=True)
class MarketFacet:
    """A market re-described in terms useful to the correlation engine."""
    market: Market
    entity: str
    kind: str         # "specific" | "umbrella"
    object_: str      # what specifically — the trophy / state / league name
    yes_price: float


def extract_facet(market: Market) -> MarketFacet | None:
    """Return a MarketFacet if we can confidently classify this market."""
    q = (market.question or "").strip()
    if not q:
        return None
    p = market.yes_price
    if p is None or not (0 < p < 1):
        return None

    # Umbrella first — it's a strict superset of the specific pattern.
    m = _UMBRELLA_Q_RE.match(q)
    if m:
        return MarketFacet(
            market=market,
            entity=_clean_entity(m.group("entity")),
            kind="umbrella",
            object_=m.group("umbrella").strip(),
            yes_price=p,
        )

    m = _SPECIFIC_WIN_RE.match(q)
    if m:
        obj = m.group("object").strip(" ?.,")
        # Defensive: if the object is itself umbrella-phrased, reclassify.
        kind = "umbrella" if _UMBRELLA_PATTERNS.search(obj) else "specific"
        return MarketFacet(
            market=market,
            entity=_clean_entity(m.group("entity")),
            kind=kind,
            object_=obj,
            yes_price=p,
        )

    m = _STATE_RE.match(q)
    if m:
        state = m.group("state").strip(" ?.,")
        return MarketFacet(
            market=market,
            entity=_clean_entity(m.group("entity")),
            kind="specific",
            object_=state,
            yes_price=p,
        )

    return None


# ------------------------------------------------------------------
# Entity grouping (fuzzy)
# ------------------------------------------------------------------

def _canonicalize_entities(facets: list[MarketFacet]) -> dict[str, list[MarketFacet]]:
    """
    Collapse facets to groups keyed by a canonical entity string, using fuzzy matching.
    Entities with few characters (e.g., "a", "b") are discarded as extraction noise.
    """
    groups: dict[str, list[MarketFacet]] = {}
    for f in facets:
        if len(f.entity) < 3:
            continue
        attached = False
        for key in list(groups.keys()):
            if fuzz.token_set_ratio(f.entity.lower(), key.lower()) >= _ENTITY_MATCH_THRESHOLD:
                groups[key].append(f)
                attached = True
                break
        if not attached:
            groups[f.entity] = [f]
    # Drop singletons — no cross-market relation possible.
    return {k: v for k, v in groups.items() if len(v) >= 2}


# ------------------------------------------------------------------
# Signal type
# ------------------------------------------------------------------

@dataclass(frozen=True)
class CorrelationSignal:
    kind: str                     # "subset" | "union_lower" | "union_upper"
    entity: str
    primary_market: Market        # the market that should be priced higher
    supporting_markets: list[Market]
    p_primary: float
    p_supporting_agg: float       # max / sum depending on kind
    raw_gap_pct: float
    net_edge_pct: float
    direction: str                # human-readable action
    rationale: str
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------
# Violation detectors
# ------------------------------------------------------------------

def _check_umbrella_group(
    entity: str,
    facets: list[MarketFacet],
    min_gap_pct: float,
    friction_pct: float,
) -> list[CorrelationSignal]:
    """
    Apply constraints (1), (2), (3) to an entity's umbrella + specifics.
    Returns at most one signal per (entity, umbrella_market) pair per kind.
    """
    umbrellas = [f for f in facets if f.kind == "umbrella"]
    specifics = [f for f in facets if f.kind == "specific"]
    if not umbrellas or not specifics:
        return []

    out: list[CorrelationSignal] = []
    for u in umbrellas:
        specs = [s for s in specifics if s.market.id != u.market.id]
        if not specs:
            continue

        max_spec = max(specs, key=lambda s: s.yes_price)
        sum_spec = sum(s.yes_price for s in specs)

        # --- (2) Union lower bound: umbrella ≥ max(specifics) ---
        gap_lower_pp = (max_spec.yes_price - u.yes_price) * 100
        if gap_lower_pp > min_gap_pct:
            net_edge = max(0.0, gap_lower_pp - friction_pct)
            if net_edge > 0:
                out.append(CorrelationSignal(
                    kind="union_lower",
                    entity=entity,
                    primary_market=u.market,
                    supporting_markets=[max_spec.market],
                    p_primary=u.yes_price,
                    p_supporting_agg=max_spec.yes_price,
                    raw_gap_pct=gap_lower_pp,
                    net_edge_pct=net_edge,
                    direction=(
                        f"BUY umbrella YES @ {u.yes_price:.3f}, "
                        f"SELL specific YES @ {max_spec.yes_price:.3f}"
                    ),
                    rationale=(
                        f"P(win {u.object_}) = {u.yes_price:.3f} but "
                        f"P(win {max_spec.object_}) alone = {max_spec.yes_price:.3f}. "
                        f"Since '{max_spec.object_}' ⊆ '{u.object_}', umbrella must be ≥ specific. "
                        f"Gap = {gap_lower_pp:.2f}pp."
                    ),
                    notes=[
                        "Constraint (2): P(A ∪ B) ≥ max(P(A), P(B))",
                        "Locked payoff scenarios:",
                        f"  - Entity wins {max_spec.object_}: +1 from umbrella, −1 from specific = 0",
                        f"  - Entity wins other trophy only: +1 from umbrella, 0 from specific = +1",
                        f"  - Entity wins nothing: 0 − 0 = 0, but cash outlay = {u.yes_price - max_spec.yes_price:.3f}",
                        f"  - Net: paid {u.yes_price - max_spec.yes_price:.3f}, receive ≥ 0 always, >0 in outcome where entity wins any non-{max_spec.object_} trophy.",
                    ],
                ))

        # --- (3) Union upper bound: umbrella ≤ sum(specifics) ---
        # Only meaningful when the specifics are *disjoint* or near-disjoint
        # under the umbrella. Most sports trophies are mutually exclusive in
        # the same season for a single entity (exception: domestic double).
        # We conservatively require ≥2 specifics to invoke this bound.
        if len(specs) >= 2:
            gap_upper_pp = (u.yes_price - sum_spec) * 100
            if gap_upper_pp > min_gap_pct:
                net_edge = max(0.0, gap_upper_pp - friction_pct)
                if net_edge > 0:
                    out.append(CorrelationSignal(
                        kind="union_upper",
                        entity=entity,
                        primary_market=u.market,
                        supporting_markets=[s.market for s in specs],
                        p_primary=u.yes_price,
                        p_supporting_agg=sum_spec,
                        raw_gap_pct=gap_upper_pp,
                        net_edge_pct=net_edge,
                        direction=(
                            f"SELL umbrella YES @ {u.yes_price:.3f}, "
                            f"BUY all {len(specs)} specific YES (Σ = {sum_spec:.3f})"
                        ),
                        rationale=(
                            f"P(win {u.object_}) = {u.yes_price:.3f} but "
                            f"Σ P(specific trophies) = {sum_spec:.3f}. "
                            f"Bonferroni bound: umbrella ≤ Σ specifics. "
                            f"Gap = {gap_upper_pp:.2f}pp."
                        ),
                        notes=[
                            "Constraint (3): P(A ∪ B) ≤ P(A) + P(B)",
                            "Risk: bound is tight only when specifics are disjoint. "
                            "If entity can plausibly win >1 trophy this season (domestic double), "
                            "the upper bound loosens — verify the real-world dependency.",
                        ],
                    ))
    return out


def _check_pairwise_subset(
    entity: str,
    facets: list[MarketFacet],
    min_gap_pct: float,
    friction_pct: float,
) -> list[CorrelationSignal]:
    """
    Generalized subset check for cases we can detect textually:
      - "win League" ⊆ "win any trophy" (covered by umbrella check above)
      - "win Champions League" ⊆ "reach CL final"  (TODO once we add state markets)

    For now this is a no-op beyond the umbrella case. Kept as a hook so future
    subset-relation keyword maps can be added without restructuring.
    """
    return []


# ------------------------------------------------------------------
# Public entry point
# ------------------------------------------------------------------

def suggest_playbook(sig: CorrelationSignal, bankroll_usd: float = 1000.0) -> list[str]:
    """Playbook for correlation arb — always a pair trade (long one leg, short another)."""
    edge = sig.net_edge_pct / 100
    kelly = max(0.0, min(0.25, edge / 2))
    stake = round(bankroll_usd * kelly, 2)
    lines: list[str] = []
    kind_desc = {
        "union_lower": "umbrella market is priced LOWER than one of its component specifics — impossible",
        "union_upper": "umbrella market is priced HIGHER than the sum of its disjoint specifics — Bonferroni violation",
        "subset": "specific market is priced HIGHER than its parent — subset violation",
    }.get(sig.kind, sig.kind)

    lines.append(f"🧩 PAIR TRADE — {kind_desc}. Entity: {sig.entity}.")
    lines.append(f"Execute EXACTLY: {sig.direction}")
    lines.append(
        f"1. Place BOTH orders simultaneously. Correlation arb needs both legs filled — "
        f"if only one fills you have a directional bet, not an arbitrage."
    )
    if sig.kind == "union_lower":
        lines.append(
            "2. Payoff scenarios (per $1 sized):\n"
            f"   • Entity wins the specific trophy → umbrella pays $1, specific costs $1 → net $0.\n"
            f"   • Entity wins a DIFFERENT trophy → umbrella pays $1, specific pays $0 → net +$1.\n"
            f"   • Entity wins nothing → both pay $0 → net $0, outlay was ${(sig.p_primary - sig.p_supporting_agg):.3f}.\n"
            f"   Expected profit: always ≥ 0 at resolution, strictly > 0 when entity wins any non-primary trophy."
        )
    elif sig.kind == "union_upper":
        lines.append(
            "2. Payoff: you sold the overpriced umbrella (collected its premium) and bought all specifics. "
            "If entity wins ANY specific, you pay out $1 on umbrella but receive $1 on the winning specific. "
            "If entity wins nothing, umbrella pays 0, specifics pay 0, you keep the premium differential."
        )
    lines.append(f"3. Size: ~${stake:,.2f} per leg (half-Kelly on {sig.net_edge_pct:.2f}% net edge).")
    lines.append(
        "⚠ Key risk: our entity matcher could be wrong (different 'Team Red' in two events). "
        "Click through to both market pages and confirm the SAME team/entity before firing."
    )
    if sig.kind == "union_upper":
        lines.append(
            "⚠ Bonferroni tightness: this arb assumes the specifics are mutually exclusive under the umbrella. "
            "If the entity can plausibly win multiple (e.g., a domestic double), the upper bound loosens — "
            "verify real-world dependency before sizing up."
        )
    return lines


def scan_correlation(
    events: list[Event],
    min_gap_pct: float = DEFAULT_MIN_GAP_PCT,
    friction_pct: float = CORRELATION_FRICTION_PCT,
) -> list[CorrelationSignal]:
    """
    Run the correlation detector across all markets in all events.

    Returns signals sorted by net edge descending.
    """
    # Flatten markets, extract classifiable facets.
    all_markets: list[Market] = [m for e in events for m in e.markets if not m.closed and m.active]
    facets = [f for f in (extract_facet(m) for m in all_markets) if f is not None]
    if not facets:
        return []

    groups = _canonicalize_entities(facets)

    signals: list[CorrelationSignal] = []
    for entity, group in groups.items():
        signals.extend(_check_umbrella_group(entity, group, min_gap_pct, friction_pct))
        signals.extend(_check_pairwise_subset(entity, group, min_gap_pct, friction_pct))

    # De-dupe: keep strongest signal per (kind, entity, primary market).
    best: dict[tuple[str, str, str], CorrelationSignal] = {}
    for s in signals:
        key = (s.kind, s.entity, s.primary_market.id)
        if key not in best or s.net_edge_pct > best[key].net_edge_pct:
            best[key] = s
    out = sorted(best.values(), key=lambda s: s.net_edge_pct, reverse=True)
    return out
