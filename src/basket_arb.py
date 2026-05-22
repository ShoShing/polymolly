"""
Basket arbitrage detector — with execution-layer intelligence.

A "basket" is a set of mutually-exclusive outcomes with a known total number of
winners (T). For a standard single-winner election T = 1; for EPL relegation T
= 3; for a "Top-10 draft picks" market T = 10. At fair pricing the sum of YES
prices across all legs equals T. Deviations are structural mispricings.

This module handles:

  1. Basket-target inference — round(basket_sum) recovers T self-consistently.
     A Σ YES ≈ 3.1 event is recognized as a 3-winner basket, not a 210% arb.

  2. Two-sided dead-leg classification
        yes_locked : YES ≥ 0.97  (leg effectively already a winner)
        no_locked  : YES ≤ 0.03  (leg effectively already eliminated)
        live       : everything in between (the tradable middle)

  3. Honest, ask-side executable cost.
        mid-side  : Σ (1 − YES)   — theoretical, not available to a taker
        ask-side  : Σ NO_ask      — what you actually pay to lift offers
     The gap between them is where retail edge gets eaten.

  4. Limit-price ladder — three rungs (aggressive / balanced / patient)
     undercutting estimated ask by fixed pp amounts, each with the edge
     locked in and a qualitative fill-probability label.

  5. Worst-case loss — if one yes_locked leg surprise-flips (stays alive),
     an extra winner must emerge from the live pool, costing $1 of payout.
     The signal reports this loss in absolute and % terms.

Architectural notes:

  The detector is pure (domain + application layers only). It operates on
  `polymarket_client.Event` value objects and returns a `BasketSignal`
  dataclass — no I/O, no globals. The dashboard (presentation) and scheduler
  (infrastructure) consume this object.

  Friction, spread estimate, and locked thresholds are all module-level
  constants exposed as function parameters so production can tune without
  code edits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .polymarket_client import Event, Market


# ----------------------------------------------------------------------
# Tuning constants
# ----------------------------------------------------------------------

# Round-trip Polymarket cost on a basket trade: gas + spread + slippage.
# We keep this separate from the 1.5pp per-leg spread estimate below — this
# is "post-fill friction" while the spread estimate is "pre-fill cost of taking".
DEFAULT_FRICTION_PCT = 0.5

# Annualized opportunity cost floor. Replace with live FRED DGS3MO pull.
DEFAULT_RISK_FREE_APR = 4.5

# Estimated half-spread per side (pp) when the real order book isn't in Gamma.
# 1.5pp = conservative for thin sports markets. Tune with live CLOB data.
DEFAULT_SPREAD_PP = 1.5

# Thresholds defining the three leg classifications.
YES_LOCKED_THRESHOLD = 0.97        # YES ≥ here → virtually certain winner
NO_LOCKED_THRESHOLD = 0.03         # YES ≤ here → virtually eliminated

# Min live legs required to call a basket tradable. <3 and you should trade
# the intra-market arb directly instead of wrapping it in a basket.
MIN_LIVE_LEGS = 3

# The basket must have enough total probability mass in the live pool to
# warrant a trade. Below this, the "arb" is a rounding error.
MIN_LIVE_MASS = 0.10

# Hard sanity band for basket sum — outside this, something is weird
# (maybe the event isn't a basket, maybe price feed is stale).
BASKET_SUM_MIN = 0.5
BASKET_SUM_MAX = 15.0


# ----------------------------------------------------------------------
# Domain value objects
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class LegSnapshot:
    """A single leg with the prices and classification needed for execution."""
    market: Market
    yes_price: float                 # last/mid observed
    classification: str              # "yes_locked" | "no_locked" | "live"
    yes_ask_est: float               # estimated YES ask (buy-YES cost)
    no_ask_est: float                # estimated NO ask  (buy-NO cost)


@dataclass(frozen=True)
class LimitRung:
    """One row in the limit-price ladder, per-leg limit prices + portfolio edge."""
    label: str                       # "aggressive" | "balanced" | "patient"
    undercut_pp: float               # how many pp below estimated ask each leg is placed
    per_leg_limit: list[tuple[str, float]]   # [(question, no_limit_price), ...]
    total_cost: float
    expected_payout: float
    locked_profit_usd: float
    locked_edge_pct: float
    fill_confidence: str             # "high" | "medium" | "low"


@dataclass(frozen=True)
class BasketSignal:
    # ---- identity ----
    event_id: str
    event_title: str
    event_slug: str

    # ---- basket structure ----
    expected_winners: int            # inferred T (1 for election, 3 for relegation, ...)
    n_legs: int                      # total legs (live + yes_locked + no_locked)
    live_legs: int                   # the tradable middle count
    basket_sum: float                # Σ YES across ALL legs (naive view)
    live_sum: float                  # Σ YES across live legs only
    remaining_winners: int           # T − yes_locked_count (winners still unresolved)

    # ---- edge metrics ----
    raw_edge_pct: float              # |basket_sum − T| × 100 (naive)
    tradable_edge_pct: float         # after dead-leg residual risk (mid-side)
    direction: str                   # "overlay" | "underlay"
    net_edge_pct: float              # tradable_edge − friction (the honest number)
    ask_side_edge_pct: float         # edge if you paid estimated asks (executable-now)
    annualized_edge_pct: float
    beats_risk_free: bool
    days_to_resolution: float | None

    # ---- execution detail ----
    mid_side_cost: float             # Σ (1-YES) across live legs for overlay trade
    ask_side_cost: float             # Σ NO_ask  across live legs (executable now)
    limit_ladder: list[LimitRung] = field(default_factory=list)

    # ---- risk ----
    worst_case_payout: float = 0.0       # payout if one yes_locked leg surprise-flips
    worst_case_loss_usd: float = 0.0     # negative number in USD per basket unit
    worst_case_loss_pct: float = 0.0     # as % of ask-side cost

    # ---- classifications ----
    yes_locked_legs: list[tuple[str, float]] = field(default_factory=list)
    no_locked_legs: list[tuple[str, float]] = field(default_factory=list)
    live_legs_detail: list[LegSnapshot] = field(default_factory=list)

    # ---- back-compat fields kept for existing consumers ----
    dead_outcomes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    legs: list[tuple[str, float]] = field(default_factory=list)


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------

def _days_until(end_date_iso: str | None) -> float | None:
    if not end_date_iso:
        return None
    try:
        dt = datetime.fromisoformat(end_date_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = dt - datetime.now(timezone.utc)
        return max(0.0, delta.total_seconds() / 86400.0)
    except ValueError:
        return None


def _annualize(edge_pct: float, days: float | None) -> float:
    if not days or days <= 0:
        return edge_pct
    return edge_pct * (365.0 / days)


def _infer_expected_winners(basket_sum: float) -> int:
    """
    Recover T (the basket's true winner count) from the observed Σ YES.
    Self-calibrating: market pricing centers around T, so round(Σ) ≈ T.
    """
    candidate = round(basket_sum)
    return max(1, candidate)


def _classify_leg(yes_price: float) -> str:
    if yes_price >= YES_LOCKED_THRESHOLD:
        return "yes_locked"
    if yes_price <= NO_LOCKED_THRESHOLD:
        return "no_locked"
    return "live"


def _estimate_asks(yes_price: float, spread_pp: float) -> tuple[float, float]:
    """
    Approximate ask prices when book depth isn't available.

    YES ask ≈ YES price + spread_pp/100
    NO  ask ≈ (1 − YES price) + spread_pp/100

    Clipped to [0.01, 0.99] so downstream math stays sane.
    """
    spread = spread_pp / 100.0
    yes_ask = min(0.99, max(0.01, yes_price + spread))
    no_ask = min(0.99, max(0.01, (1.0 - yes_price) + spread))
    return yes_ask, no_ask


def _fill_confidence_label(undercut_pp: float) -> str:
    """Qualitative label for how likely a limit order at given undercut gets filled."""
    if undercut_pp <= 1.0:
        return "high"
    if undercut_pp <= 2.5:
        return "medium"
    return "low"


# ----------------------------------------------------------------------
# Execution-layer builders
# ----------------------------------------------------------------------

def _build_limit_ladder(
    live_snaps: list[LegSnapshot],
    remaining_winners: int,
    direction: str,
    rungs_pp: tuple[float, float, float] = (1.0, 2.0, 3.0),
) -> list[LimitRung]:
    """
    Build three limit-order rungs (aggressive → patient) for the overlay trade.

    Overlay strategy:  BUY NO on every live leg. Payout = (n_live − remaining_winners)
                       guaranteed when all legs fill. Rungs undercut NO-ask by 1/2/3pp.
    Underlay strategy: BUY YES on every live leg. Payout = remaining_winners guaranteed.
                       Rungs undercut YES-ask by 1/2/3pp.

    For a 1-pp undercut, fill probability is "high" — you're inside the spread by a
    hair. For 3pp, "low" — only fills on volatility spikes.
    """
    if not live_snaps:
        return []

    n_live = len(live_snaps)
    ladder: list[LimitRung] = []
    labels = ("aggressive", "balanced", "patient")

    for label, undercut_pp in zip(labels, rungs_pp):
        undercut = undercut_pp / 100.0
        per_leg: list[tuple[str, float]] = []
        total_cost = 0.0
        for snap in live_snaps:
            if direction == "overlay":
                limit = max(0.01, snap.no_ask_est - undercut)
            else:
                limit = max(0.01, snap.yes_ask_est - undercut)
            per_leg.append((snap.market.question, limit))
            total_cost += limit

        if direction == "overlay":
            expected_payout = float(n_live - remaining_winners)
        else:
            expected_payout = float(remaining_winners)

        locked_profit = expected_payout - total_cost
        edge_pct = (locked_profit / total_cost * 100.0) if total_cost > 0 else 0.0

        ladder.append(LimitRung(
            label=label,
            undercut_pp=undercut_pp,
            per_leg_limit=per_leg,
            total_cost=total_cost,
            expected_payout=expected_payout,
            locked_profit_usd=locked_profit,
            locked_edge_pct=edge_pct,
            fill_confidence=_fill_confidence_label(undercut_pp),
        ))
    return ladder


def _compute_worst_case(
    n_live: int,
    remaining_winners: int,
    yes_locked_count: int,
    cost: float,
    direction: str,
) -> tuple[float, float, float]:
    """
    Worst-case scenario: ONE 'locked' leg surprise-flips the opposite way.

    Overlay (we hold NO on all live legs):
        Normal payout = n_live − remaining_winners
        Bad case: a yes_locked leg flips (doesn't win) → one extra winner from
                  live pool → payout drops by $1.

    Underlay (we hold YES on all live legs):
        Normal payout = remaining_winners
        Bad case: a no_locked leg flips (surprise wins) → one fewer winner from
                  live pool → payout drops by $1.

    Returns (worst_payout, loss_usd, loss_pct_of_cost).
    """
    if direction == "overlay":
        # Only relevant if there are yes_locked legs that could surprise-flip.
        if yes_locked_count == 0:
            return (float(n_live - remaining_winners), 0.0, 0.0)
        normal_payout = float(n_live - remaining_winners)
        worst_payout = max(0.0, normal_payout - 1.0)
    else:
        # Underlay: a no_locked leg surprise-winning reduces live winners by 1.
        normal_payout = float(remaining_winners)
        worst_payout = max(0.0, normal_payout - 1.0)

    loss_usd = worst_payout - cost
    loss_pct = (loss_usd / cost * 100.0) if cost > 0 else 0.0
    return worst_payout, loss_usd, loss_pct


# ----------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------

def analyze_basket(
    event: Event,
    friction_pct: float = DEFAULT_FRICTION_PCT,
    risk_free_apr: float = DEFAULT_RISK_FREE_APR,
    spread_pp: float = DEFAULT_SPREAD_PP,
) -> BasketSignal | None:
    """
    Return a BasketSignal if the event has positive, executable edge after:
      1. Inferring the true basket target T = round(Σ YES).
      2. Classifying legs into yes_locked / no_locked / live.
      3. Computing mid-side and ask-side cost for the implied overlay/underlay.
      4. Subtracting friction.
    """
    if not event.is_basket:
        return None

    # --- Collect valid legs ---
    valid: list[tuple[Market, float]] = []
    for m in event.markets:
        p = m.yes_price
        if p is None or not (0 <= p <= 1):
            continue
        valid.append((m, p))
    n_total = len(valid)
    if n_total < 3:
        return None

    basket_sum = sum(p for _, p in valid)
    if not (BASKET_SUM_MIN <= basket_sum <= BASKET_SUM_MAX):
        return None

    T = _infer_expected_winners(basket_sum)

    # --- Classify legs ---
    yes_locked: list[tuple[Market, float]] = []
    no_locked: list[tuple[Market, float]] = []
    live: list[tuple[Market, float]] = []
    for m, p in valid:
        cls = _classify_leg(p)
        if cls == "yes_locked":
            yes_locked.append((m, p))
        elif cls == "no_locked":
            no_locked.append((m, p))
        else:
            live.append((m, p))

    n_live = len(live)
    if n_live < MIN_LIVE_LEGS:
        return None

    # --- Basket sub-sums ---
    yes_locked_sum = sum(p for _, p in yes_locked)
    live_sum = sum(p for _, p in live)
    no_locked_sum = basket_sum - yes_locked_sum - live_sum

    # After accounting for locked winners, how many winners remain in the live pool?
    remaining_winners = max(0, T - len(yes_locked))

    # If live mass is too thin or remaining winners == 0, there's nothing to trade.
    if live_sum < MIN_LIVE_MASS or remaining_winners == 0 or remaining_winners >= n_live:
        return None

    # --- Determine trade direction on the LIVE basket ---
    # The live sub-basket should sum to `remaining_winners` at fair pricing.
    live_target = float(remaining_winners)
    if live_sum > live_target:
        direction = "overlay"     # short the live basket (BUY NO on all live)
    else:
        direction = "underlay"    # long the live basket (BUY YES on all live)

    raw_edge_pct = abs(basket_sum - T) * 100.0

    # --- Build LegSnapshots for live legs with estimated asks ---
    live_snaps: list[LegSnapshot] = []
    for m, p in live:
        yes_ask, no_ask = _estimate_asks(p, spread_pp)
        live_snaps.append(LegSnapshot(
            market=m,
            yes_price=p,
            classification="live",
            yes_ask_est=yes_ask,
            no_ask_est=no_ask,
        ))

    # --- Mid-side cost / tradable edge ---
    # Overlay: BUY NO on live legs — cost Σ(1-YES), payout (n_live - remaining_winners).
    # Underlay: BUY YES on live legs — cost live_sum, payout remaining_winners.
    if direction == "overlay":
        mid_side_cost = sum(1.0 - p for _, p in live)
        mid_side_payout = float(n_live - remaining_winners)
        # Charge residual risk from no_locked legs "waking up" (surprise winners).
        no_locked_count = len(no_locked)
        residual_risk = no_locked_sum
        tradable_edge = (mid_side_payout - mid_side_cost) - residual_risk
    else:
        mid_side_cost = live_sum
        mid_side_payout = float(remaining_winners)
        # Underlay risk: yes_locked might un-lock (lose its guaranteed-winner status),
        # OR no_locked might wake up. Both reduce the winners from our live pool.
        residual_risk = no_locked_sum
        tradable_edge = (mid_side_payout - mid_side_cost) - residual_risk

    tradable_edge_pct = (tradable_edge / mid_side_cost * 100.0) if mid_side_cost > 0 else 0.0
    net_edge_pct = tradable_edge_pct - friction_pct

    # --- Ask-side executable cost ---
    if direction == "overlay":
        ask_side_cost = sum(s.no_ask_est for s in live_snaps)
        ask_side_payout = float(n_live - remaining_winners)
    else:
        ask_side_cost = sum(s.yes_ask_est for s in live_snaps)
        ask_side_payout = float(remaining_winners)
    ask_side_edge_pct = (
        (ask_side_payout - ask_side_cost) / ask_side_cost * 100.0
        if ask_side_cost > 0 else 0.0
    ) - friction_pct

    # --- Limit ladder ---
    ladder = _build_limit_ladder(live_snaps, remaining_winners, direction)

    # --- Worst-case ---
    worst_payout, worst_loss_usd, worst_loss_pct = _compute_worst_case(
        n_live=n_live,
        remaining_winners=remaining_winners,
        yes_locked_count=len(yes_locked),
        cost=ask_side_cost,
        direction=direction,
    )

    # --- Time / annualization ---
    days = _days_until(live[0][0].end_date) if live else None
    annualized = _annualize(net_edge_pct, days)

    # --- Notes (human-readable breadcrumbs for the UI) ---
    notes: list[str] = [
        f"Expected winners (T) = {T}  (inferred from Σ YES = {basket_sum:.3f}).",
        f"Legs: {n_total} total → {len(yes_locked)} locked-winner, "
        f"{len(no_locked)} locked-eliminated, {n_live} live.",
        f"Remaining winners to resolve among live legs: {remaining_winners} "
        f"of {n_live}.",
        f"Live Σ YES = {live_sum:.3f} vs target {live_target:.1f} → "
        f"{direction} of {abs(live_sum - live_target)*100:.2f}pp.",
        f"Mid-side cost ${mid_side_cost:.4f} → payout ${mid_side_payout:.2f} "
        f"→ tradable edge {tradable_edge_pct:.2f}%  (after friction {net_edge_pct:.2f}%).",
        f"Ask-side cost ${ask_side_cost:.4f} (est. {spread_pp:.1f}pp spread/leg) "
        f"→ edge {ask_side_edge_pct:.2f}% if you lift offers now.",
    ]
    if yes_locked:
        notes.append(
            f"⚠ Worst-case (one locked-winner surprise-flips): "
            f"payout drops to ${worst_payout:.2f} → loss of ${worst_loss_usd:.2f} "
            f"({worst_loss_pct:.1f}% of stake)."
        )
    if days is not None:
        notes.append(
            f"Capital locks ~{days:.1f} days → annualized {annualized:.1f}% APR "
            f"({'beats' if annualized >= risk_free_apr else 'below'} "
            f"T-bill {risk_free_apr:.1f}%)."
        )
    notes.append(
        "Residual risks: partial fills on thin books, UMA resolution dispute, "
        "spread slippage, and rare locked-leg flips (priced in above)."
    )

    return BasketSignal(
        event_id=event.id,
        event_title=event.title,
        event_slug=event.slug,
        expected_winners=T,
        n_legs=n_total,
        live_legs=n_live,
        basket_sum=basket_sum,
        live_sum=live_sum,
        remaining_winners=remaining_winners,
        raw_edge_pct=raw_edge_pct,
        tradable_edge_pct=tradable_edge_pct,
        direction=direction,
        net_edge_pct=net_edge_pct,
        ask_side_edge_pct=ask_side_edge_pct,
        annualized_edge_pct=annualized,
        beats_risk_free=(annualized >= risk_free_apr),
        days_to_resolution=days,
        mid_side_cost=mid_side_cost,
        ask_side_cost=ask_side_cost,
        limit_ladder=ladder,
        worst_case_payout=worst_payout,
        worst_case_loss_usd=worst_loss_usd,
        worst_case_loss_pct=worst_loss_pct,
        yes_locked_legs=[(m.question, p) for m, p in yes_locked],
        no_locked_legs=[(m.question, p) for m, p in no_locked],
        live_legs_detail=live_snaps,
        dead_outcomes=[f"{m.question} @ {p:.3f}" for m, p in no_locked],
        notes=notes,
        legs=[(m.question, p) for m, p in live],
    )


# ----------------------------------------------------------------------
# Playbook (presentation — human-readable step list)
# ----------------------------------------------------------------------

def suggest_playbook(sig: BasketSignal, bankroll_usd: float = 1000.0) -> list[str]:
    """
    Step-by-step execution playbook. Assumes user is a retail taker using
    Polymarket's limit-order UI.
    """
    edge = max(sig.net_edge_pct, 0.0) / 100.0
    kelly_fraction = min(0.25, edge / 2.0)
    stake_dollars = round(bankroll_usd * kelly_fraction, 2)
    # Stake is total portfolio commit; per-leg share count = stake / mid_side_cost.
    shares_per_leg = round(stake_dollars / max(sig.mid_side_cost, 1e-6))

    lines: list[str] = []
    side_label = "BUY NO" if sig.direction == "overlay" else "BUY YES"

    # --- Headline ---
    lines.append(
        f"**{side_label} on all {sig.live_legs} live legs** — "
        f"{sig.direction} of {abs(sig.live_sum - sig.remaining_winners)*100:.2f}pp on "
        f"the live sub-basket (target {sig.remaining_winners} winner"
        f"{'s' if sig.remaining_winners != 1 else ''}, observed {sig.live_sum:.3f})."
    )

    # --- Structural context (locked legs) ---
    if sig.yes_locked_legs:
        lines.append(
            f"Locked-winner legs ({len(sig.yes_locked_legs)}) — already priced ≥97¢ YES, "
            f"counted as guaranteed winners so they don't need to be traded:"
        )
        for q, p in sig.yes_locked_legs[:5]:
            lines.append(f"    · {q[:70]}  @ YES={p:.3f}")
    if sig.no_locked_legs:
        lines.append(
            f"Locked-eliminated legs ({len(sig.no_locked_legs)}) — priced ≤3¢ YES, "
            f"counted as guaranteed losers and skipped:"
        )
        for q, p in sig.no_locked_legs[:3]:
            lines.append(f"    · {q[:70]}  @ YES={p:.3f}")
        if len(sig.no_locked_legs) > 3:
            lines.append(f"    · … and {len(sig.no_locked_legs) - 3} more")

    # --- Limit ladder ---
    lines.append(
        f"Place limit orders on the {sig.live_legs} LIVE legs. Three options — "
        f"pick ONE row and place all {sig.live_legs} limits simultaneously:"
    )
    for rung in sig.limit_ladder:
        lines.append(
            f"  • **{rung.label.upper()}** ({rung.undercut_pp:.0f}pp under ask, "
            f"fill-prob {rung.fill_confidence}): "
            f"total cost ${rung.total_cost:.3f}, payout ${rung.expected_payout:.2f}, "
            f"**locked edge {rung.locked_edge_pct:.2f}%**"
        )

    # --- Per-leg action detail for the balanced rung ---
    if len(sig.limit_ladder) >= 2:
        balanced = sig.limit_ladder[1]
        lines.append(f"Balanced rung per-leg limits ({side_label}):")
        for q, price in balanced.per_leg_limit:
            lines.append(f"    · {q[:70]}  → limit {price:.3f}")

    # --- Sizing ---
    if shares_per_leg > 0:
        lines.append(
            f"**Size**: {shares_per_leg} shares on each leg "
            f"(~${stake_dollars:.2f} of ${bankroll_usd:.0f} bankroll, "
            f"half-Kelly on {sig.net_edge_pct:.2f}% net edge, capped 25%)."
        )
    else:
        lines.append(
            f"⚠ Edge is too thin for meaningful size at ${bankroll_usd:.0f} bankroll — "
            f"half-Kelly on {sig.net_edge_pct:.2f}% rounds to <1 share. Either size up "
            f"(accepting concentration risk) or skip."
        )

    # --- Fill rules ---
    lines.append(
        "**Fill rules**: (a) place ALL limits simultaneously, (b) if any leg fails to "
        "fill within 10 minutes, CANCEL the rest — partial fills convert the arb into a "
        "directional bet, (c) re-try later at the next rung down (better price, lower fill prob)."
    )

    # --- Worst-case ---
    if sig.yes_locked_legs:
        lines.append(
            f"**Worst case**: one locked-winner leg ({len(sig.yes_locked_legs)} of them) "
            f"surprise-flips (market says {(100 - sum(p*100 for _,p in sig.yes_locked_legs)/len(sig.yes_locked_legs)):.1f}% "
            f"implied chance per leg). Payout falls to ${sig.worst_case_payout:.2f} → "
            f"loss ${sig.worst_case_loss_usd:.2f} ({sig.worst_case_loss_pct:.1f}% of stake)."
        )

    # --- Time ---
    if sig.days_to_resolution:
        lines.append(
            f"**Capital lockup**: ~{sig.days_to_resolution:.0f} days → "
            f"annualized {sig.annualized_edge_pct:.1f}% APR "
            f"({'beats' if sig.beats_risk_free else 'below'} T-bill). "
            "Can't exit early without paying spread again."
        )

    return lines


# ----------------------------------------------------------------------
# Scanner entry point
# ----------------------------------------------------------------------

def scan(events: list[Event], min_net_edge_pct: float = 1.0) -> list[BasketSignal]:
    """Scan events; return signals above `min_net_edge_pct`, sorted by APR desc."""
    out: list[BasketSignal] = []
    for ev in events:
        sig = analyze_basket(ev)
        if sig and sig.net_edge_pct >= min_net_edge_pct:
            out.append(sig)
    out.sort(key=lambda s: s.annualized_edge_pct, reverse=True)
    return out


# ----------------------------------------------------------------------
# Back-compat helper (scheduler still calls this)
# ----------------------------------------------------------------------

def detect_dead_outcomes(markets: list[Market], price_floor: float = 0.03) -> list[str]:
    """Kept for import compatibility — identifies no_locked legs."""
    out: list[str] = []
    for m in markets:
        p = m.yes_price
        if p is None:
            continue
        if 0 < p <= price_floor and m.volume_24h < 50:
            out.append(f"{m.question} @ {p:.3f} (24h vol ${m.volume_24h:,.0f})")
    return out
