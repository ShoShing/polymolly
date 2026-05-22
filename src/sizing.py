"""
Position sizing + capital-efficiency filter.

Two primitives:
  1. kelly_fraction(edge, odds)  → Kelly-criterion optimal bet fraction.
  2. hurdle_filter(signal)        → true if annualized return beats T-bill + risk premium.

The hurdle filter is what separates "edge exists" from "edge is worth taking."
A 1% guaranteed edge over 6 months is 2% APR — less than T-bills. Your capital
is literally losing real yield by being locked on Polymarket.
"""
from __future__ import annotations

from dataclasses import dataclass

# Current-ish 3-month T-bill rate as of 2026. In production, pull from
# FRED series DGS3MO using src.macro._fred_latest — I've left this as a
# constant for offline runs.
DEFAULT_RISK_FREE_APR = 4.5

# Risk premium we demand above T-bills before committing capital.
# 3% premium means we need 7.5% APR annualized to take the trade.
DEFAULT_RISK_PREMIUM_APR = 3.0


@dataclass(frozen=True)
class SizingDecision:
    """Result of the sizing engine for a single signal."""
    take_trade: bool
    kelly_fraction: float
    suggested_fraction_of_bankroll: float   # Kelly * 0.5 (half-Kelly, more stable)
    annualized_edge_pct: float
    hurdle_rate_pct: float
    rejection_reasons: list[str]


def kelly_fraction(edge: float, odds: float) -> float:
    """
    Kelly criterion for binary bets.
      edge: expected return per $1 bet (e.g. 0.03 = 3% edge)
      odds: net odds received on a win (payoff/stake, e.g. 1.0 = even money)
    Returns the fraction of bankroll to wager.
    Negative or zero means don't bet.
    """
    if odds <= 0:
        return 0.0
    f = edge / odds
    return max(0.0, min(f, 1.0))


def hurdle_rate(risk_free_apr: float = DEFAULT_RISK_FREE_APR,
                risk_premium: float = DEFAULT_RISK_PREMIUM_APR) -> float:
    """The minimum APR a trade must clear to be worth locking capital."""
    return risk_free_apr + risk_premium


def evaluate_basket_signal(
    net_edge_pct: float,
    days_to_resolution: float | None,
    n_legs: int,
    risk_free_apr: float = DEFAULT_RISK_FREE_APR,
    risk_premium: float = DEFAULT_RISK_PREMIUM_APR,
) -> SizingDecision:
    """
    Decide whether a basket signal is worth sizing and how much bankroll to allocate.
    """
    rejections: list[str] = []
    hurdle = hurdle_rate(risk_free_apr, risk_premium)
    days = days_to_resolution or 1.0
    annualized = net_edge_pct * (365.0 / days) if days > 0 else net_edge_pct

    if annualized < hurdle:
        rejections.append(
            f"Annualized {annualized:.1f}% < hurdle {hurdle:.1f}% (T-bill {risk_free_apr:.1f}% + "
            f"risk premium {risk_premium:.1f}%). Capital earns more in cash."
        )
    if n_legs < 3:
        rejections.append(f"Only {n_legs} legs — not a true exhaustive basket.")
    if net_edge_pct < 0.5:
        rejections.append(f"Net edge {net_edge_pct:.2f}% too thin for execution risk.")

    # Treat basket arb as near-even-money odds (you collect the edge on $1 notional).
    # Edge per $1 risked is the net_edge_pct / 100.
    edge = net_edge_pct / 100.0
    kelly = kelly_fraction(edge=edge, odds=1.0)
    # Half-Kelly is the industry standard for robust sizing — full-Kelly is
    # too aggressive when edge estimates are noisy (which ours always are).
    half_kelly = kelly * 0.5

    return SizingDecision(
        take_trade=len(rejections) == 0,
        kelly_fraction=kelly,
        suggested_fraction_of_bankroll=half_kelly,
        annualized_edge_pct=annualized,
        hurdle_rate_pct=hurdle,
        rejection_reasons=rejections,
    )
