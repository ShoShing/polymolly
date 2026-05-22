"""
StatArbDetector — scans Polymarket events for risk-free 2-event arbitrage.

Bridges the pure-math StatArbScanner to real Polymarket data:

  1. Reuses correlation_arb.extract_facet() to classify markets as
     'specific' or 'umbrella' and extract entity names.
  2. Groups facets by canonical entity (fuzzy match ≥ 90%).
  3. For each entity group with ≥1 umbrella + ≥2 specifics, enumerates
     (specific_A, specific_B, umbrella) triples and feeds YES prices into
     StatArbScanner.scan_for_arbitrage().
  4. Returns only triples where an arb is detected AND net ROI (after
     friction) still beats the minimum threshold.

The math in StatArbScanner is direction-of-trade agnostic — it just asks
"is the implied joint distribution consistent?". The detector's job is
pairing markets correctly and filtering for real-world tradability.

Friction model:
    3-leg trade (Negative Intersection):   0.9% round-trip
    2-leg trade (Subset Mispricing):       0.6% round-trip
    (These match intra_market_arb and correlation_arb frictions.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from .correlation_arb import extract_facet, _canonicalize_entities
from .polymarket_client import Event, Market
from .stat_arb_scanner import StatArbScanner

# Round-trip friction by leg count.
_FRICTION_3LEG_PCT = 0.9
_FRICTION_2LEG_PCT = 0.6

# Minimum ROI (after friction) to surface a signal. 0.5% is roughly 2x
# a typical Polymarket spread — below that it's not worth the slippage risk.
_DEFAULT_MIN_ROI_PCT = 0.5


@dataclass(frozen=True)
class StatArbSignal:
    """One detected risk-free arb triple."""
    event_id: str
    event_title: str
    event_slug: str
    entity: str
    arb_type: str                     # "Negative_Intersection" | "Subset_Mispricing"
    market_a: Market
    market_b: Market
    market_any: Market
    price_a: float
    price_b: float
    price_any: float
    implied_probs: dict[str, float]
    execution_plan: list[dict]        # list of {action, market, price, share_cost}
    total_cost: float                 # USD per $1 guaranteed payout
    guaranteed_profit: float          # USD (gross, before friction)
    gross_roi_pct: float
    net_roi_pct: float                # after friction — the honest number
    rationale: str
    notes: list[str] = field(default_factory=list)


def _apply_friction(gross_roi_pct: float, n_legs: int) -> float:
    """Haircut gross ROI for round-trip friction."""
    friction = _FRICTION_3LEG_PCT if n_legs >= 3 else _FRICTION_2LEG_PCT
    return gross_roi_pct - friction


def scan_stat_arb(
    events: list[Event],
    min_net_roi_pct: float = _DEFAULT_MIN_ROI_PCT,
) -> list[StatArbSignal]:
    """
    Enumerate (specific, specific, umbrella) triples per entity and feed
    each to the StatArbScanner. Returns signals sorted by net ROI desc.
    """
    scanner = StatArbScanner()

    # Build event index so we can carry event metadata through.
    market_to_event: dict[str, Event] = {}
    for e in events:
        for m in e.markets:
            if not m.closed and m.active:
                market_to_event[m.id] = e

    # Extract facets once per market.
    all_markets = [m for e in events for m in e.markets if not m.closed and m.active]
    facets = [f for f in (extract_facet(m) for m in all_markets) if f is not None]
    if not facets:
        return []

    groups = _canonicalize_entities(facets)

    signals: list[StatArbSignal] = []
    for entity, group in groups.items():
        umbrellas = [f for f in group if f.kind == "umbrella"]
        specifics = [f for f in group if f.kind == "specific"]
        if not umbrellas or len(specifics) < 2:
            continue

        for u in umbrellas:
            for s_a, s_b in combinations(specifics, 2):
                # Guard against self-comparison if market classifier misclassified.
                if len({s_a.market.id, s_b.market.id, u.market.id}) < 3:
                    continue

                try:
                    result = scanner.scan_for_arbitrage(
                        price_a=s_a.yes_price,
                        price_b=s_b.yes_price,
                        price_any=u.yes_price,
                        market_a=s_a.object_,
                        market_b=s_b.object_,
                        market_any=u.object_,
                    )
                except ValueError:
                    # Prices outside [0.01, 0.99] — un-tradable edge of book.
                    continue

                if not result["arbitrage_found"]:
                    continue

                n_legs = len(result["execution_plan"])
                net_roi = _apply_friction(result["roi_percentage"], n_legs)
                if net_roi < min_net_roi_pct:
                    continue

                event = market_to_event.get(u.market.id)
                if event is None:
                    continue

                signals.append(StatArbSignal(
                    event_id=event.id,
                    event_title=event.title,
                    event_slug=event.slug,
                    entity=entity,
                    arb_type=result["type"],
                    market_a=s_a.market,
                    market_b=s_b.market,
                    market_any=u.market,
                    price_a=s_a.yes_price,
                    price_b=s_b.yes_price,
                    price_any=u.yes_price,
                    implied_probs=result["implied_probs"],
                    execution_plan=result["execution_plan"],
                    total_cost=result["total_cost"],
                    guaranteed_profit=result["guaranteed_profit"],
                    gross_roi_pct=result["roi_percentage"],
                    net_roi_pct=net_roi,
                    rationale=result["rationale"],
                    notes=[
                        f"Friction charged: {_FRICTION_3LEG_PCT if n_legs >= 3 else _FRICTION_2LEG_PCT}% "
                        f"({n_legs}-leg trade).",
                        "Entity matched via fuzzy ≥ 90% — click through to confirm same entity across legs.",
                    ],
                ))

    # De-dupe: keep best ROI per (event, arb_type, primary market id).
    best: dict[tuple, StatArbSignal] = {}
    for s in signals:
        key = (s.event_id, s.arb_type, s.market_any.id, s.market_a.id, s.market_b.id)
        if key not in best or s.net_roi_pct > best[key].net_roi_pct:
            best[key] = s

    return sorted(best.values(), key=lambda s: s.net_roi_pct, reverse=True)


def suggest_playbook(sig: StatArbSignal, bankroll_usd: float = 1000.0) -> list[str]:
    """
    Execution playbook for a stat-arb signal. Risk-free in theory — but the
    three legs must be filled simultaneously or you're exposed.
    """
    # Half-Kelly of net ROI, capped at 25% of bankroll (no single-trade concentration).
    edge = max(sig.net_roi_pct, 0.0) / 100.0
    kelly = min(0.25, edge / 2.0)
    # Per-leg stake = total notional / n_legs so the sum matches the Kelly fraction
    # of bankroll. Total notional = leg_price_sum × shares.
    total_stake = bankroll_usd * kelly
    n_legs = len(sig.execution_plan)

    lines: list[str] = []
    if sig.arb_type == "Negative_Intersection":
        lines.append(
            f"⚡ RISK-FREE ARB (Negative Intersection) — P(A) + P(B) < P(Any), "
            f"implied P(A∩B) < 0 is impossible. Entity: {sig.entity}."
        )
    else:
        lines.append(
            f"⚡ RISK-FREE ARB (Subset Mispricing) — a specific market is priced higher "
            f"than its umbrella. Entity: {sig.entity}."
        )

    lines.append(f"Total cost per $1 payout: **${sig.total_cost:.4f}**  →  "
                 f"guaranteed profit **${sig.guaranteed_profit:.4f}** (ROI {sig.net_roi_pct:.2f}% net).")

    lines.append("Execute EXACTLY these legs, all at once:")
    for i, leg in enumerate(sig.execution_plan, start=1):
        action_pretty = "BUY YES" if leg["action"] == "BUY_YES" else "BUY NO"
        lines.append(
            f"  {i}. {action_pretty} — *{leg['market']}* — price {leg['price']:.3f}, "
            f"share cost ${leg['share_cost']:.3f}"
        )

    lines.append(
        f"Recommended size: ${total_stake:,.2f} total across all {n_legs} legs "
        f"(half-Kelly @ {sig.net_roi_pct:.2f}% edge, capped at 25% of bankroll)."
    )

    lines.append(
        "⚠ Execution risk: all legs MUST fill at the quoted prices. If one leg moves "
        "before all orders fill, you have a directional bet, not an arb. Use limit orders "
        "at exactly the quoted prices — if any fails to fill in seconds, cancel the others."
    )
    lines.append(
        "⚠ Entity verification: our fuzzy matcher could mis-pair legs. Click through "
        "every market and confirm the SAME entity/season/definition on all three before firing."
    )
    if sig.arb_type == "Negative_Intersection":
        lines.append(
            "Intuition: you own YES-A, YES-B, and NO-Any. In every possible resolution — "
            "A wins, B wins, both win, or neither wins — at least one of your three legs pays $1. "
            "Cost < $1 ⇒ guaranteed profit."
        )
    else:
        lines.append(
            "Intuition: you own NO on the overpriced specific + YES on the umbrella. "
            "Since the specific is a subset of the umbrella, if the specific happens the umbrella "
            "must happen too — so one of your legs always pays $1. Cost < $1 ⇒ guaranteed profit."
        )

    return lines
