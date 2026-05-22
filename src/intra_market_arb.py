"""
Intra-market arbitrage detector.

The simplest edge in prediction markets, confirmed by the IMDEA arXiv paper
(2508.03474) as one of two dominant arb forms on Polymarket:

    For ANY binary market, YES_price + NO_price must equal 1.00.
    Deviations are executable: buy the cheap side and sell the expensive side,
    or simply buy both sides when sum < 1.00 and collect the guaranteed $1.

This is faster-resolving than basket arb because it doesn't require multi-leg
coordination. But windows are shorter too (~2.7s avg in 2025 per the
"Unravelling the Probabilistic Forest" paper), so retail polling at 60s mostly
catches the slower long-tail markets where HFT bots have de-prioritized.
"""
from __future__ import annotations

from dataclasses import dataclass

from .polymarket_client import Market


# Conservative friction estimate per round-trip on Polymarket CLOB:
# spread + gas + potential slippage on larger sizes.
INTRA_MARKET_FRICTION_PCT = 0.3


@dataclass(frozen=True)
class IntraMarketSignal:
    market_id: str
    question: str
    slug: str
    yes_price: float
    no_price: float
    sum_yn: float
    raw_edge_pct: float
    direction: str              # "buy both (sum<1)" | "sell both (sum>1)"
    net_edge_pct: float
    volume_24h: float
    liquidity: float
    end_date: str | None


def _extract_yes_no(market: Market) -> tuple[float, float] | None:
    """Return (yes_price, no_price) if the market has a clean binary structure."""
    if len(market.outcomes) != 2 or len(market.prices) != 2:
        return None
    lo = [o.strip().lower() for o in market.outcomes]
    try:
        y_idx = lo.index("yes")
        n_idx = lo.index("no")
    except ValueError:
        # Some markets use true/false
        try:
            y_idx = lo.index("true")
            n_idx = lo.index("false")
        except ValueError:
            return None
    y, n = market.prices[y_idx], market.prices[n_idx]
    if not (0 < y < 1) or not (0 < n < 1):
        return None
    return y, n


def analyze_market(market: Market, min_volume: float = 1000.0) -> IntraMarketSignal | None:
    """Detect YES+NO ≠ 1 mispricings. Requires enough volume to be fillable."""
    if market.closed or not market.active:
        return None
    if market.volume_24h < min_volume:
        return None
    pair = _extract_yes_no(market)
    if pair is None:
        return None
    y, n = pair
    total = y + n
    raw_edge = abs(total - 1.0) * 100
    net_edge = max(0.0, raw_edge - INTRA_MARKET_FRICTION_PCT)
    if net_edge <= 0:
        return None
    return IntraMarketSignal(
        market_id=market.id,
        question=market.question,
        slug=market.slug,
        yes_price=y,
        no_price=n,
        sum_yn=total,
        raw_edge_pct=raw_edge,
        direction="buy both (sum<1)" if total < 1 else "sell both (sum>1)",
        net_edge_pct=net_edge,
        volume_24h=market.volume_24h,
        liquidity=market.liquidity,
        end_date=market.end_date,
    )


def suggest_playbook(sig: IntraMarketSignal, bankroll_usd: float = 1000.0) -> list[str]:
    """Step-by-step execution for a YES+NO≠1 mispricing. Simplest trade possible."""
    edge = sig.net_edge_pct / 100
    kelly = max(0.0, min(0.25, edge / 2))
    stake = round(bankroll_usd * kelly, 2)
    lines: list[str] = []
    if sig.sum_yn < 1:
        lines.append(
            f"⚡ BUY BOTH — YES = {sig.yes_price:.3f}, NO = {sig.no_price:.3f}, Σ = {sig.sum_yn:.3f} < $1."
        )
        lines.append(
            f"1. BUY YES and BUY NO at the posted prices. Cost = ${sig.sum_yn:.3f} per $1 payout. "
            f"Guaranteed $1 return at resolution regardless of outcome."
        )
        lines.append(
            f"2. Size: ~${stake:,.2f} notional each side (half-Kelly on {sig.net_edge_pct:.2f}% edge). "
            f"Book depth: ${sig.liquidity:,.0f} liquidity, ${sig.volume_24h:,.0f} 24h volume."
        )
        lines.append(
            f"3. Locked profit per $1: {(1-sig.sum_yn)*100:.2f}pp raw, {sig.net_edge_pct:.2f}% net after fees."
        )
    else:
        lines.append(
            f"⚡ SELL BOTH — YES = {sig.yes_price:.3f}, NO = {sig.no_price:.3f}, Σ = {sig.sum_yn:.3f} > $1."
        )
        lines.append(
            f"1. SELL YES and SELL NO at the posted prices. Collect ${sig.sum_yn:.3f}; "
            f"pay $1 at resolution regardless. Profit = ${sig.sum_yn - 1:.3f} per contract."
        )
        lines.append(
            f"2. Size: ~${stake:,.2f} notional (half-Kelly). Check margin requirements — "
            f"selling both sides ties up $1 collateral per contract."
        )
    lines.append(
        "⚠ These windows close fast (median ~3s on liquid markets per IMDEA 2025). "
        "If posted doesn't fill in 10s, someone already grabbed it — move on."
    )
    return lines


def scan_markets(markets: list[Market], min_net_edge_pct: float = 0.5) -> list[IntraMarketSignal]:
    """Run detector over every market; return signals sorted by edge descending."""
    out: list[IntraMarketSignal] = []
    for m in markets:
        sig = analyze_market(m)
        if sig and sig.net_edge_pct >= min_net_edge_pct:
            out.append(sig)
    out.sort(key=lambda s: s.net_edge_pct, reverse=True)
    return out
