"""
Background scanner loop.

On each cycle we:
  1. Pull all active Polymarket events (→ flat list of markets).
  2. Persist price snapshots for the mean-reversion history table.
  3. Run THREE detectors in parallel:
       - basket_arb    (categorical markets, Σ YES ≠ 1.00 across legs)
       - intra_market  (binary markets, YES + NO ≠ 1.00 within one market)
       - mean_reversion (z-score of current price vs 24h history)
  4. Filter each basket signal through the capital-efficiency hurdle.
  5. Alert novel signals via Telegram (with dedupe cooldown).
"""
from __future__ import annotations

import logging
import time

from .alerter import (
    format_basket_signal,
    format_correlation_signal,
    format_intra_market_signal,
    format_reversion_signal,
    format_stat_arb_signal,
    send_sync,
)
from .basket_arb import scan as basket_scan
from .config import CONFIG
from .correlation_arb import scan_correlation
from .intra_market_arb import scan_markets as intra_scan
from .kalshi_client import KalshiClient
from .matcher import match as match_cross_venue
from .mean_reversion import record_prices, scan_reversion
from .polymarket_client import PolymarketClient
from .sizing import evaluate_basket_signal
from .stat_arb_detector import scan_stat_arb
from .storage import (
    already_alerted,
    mark_alerted,
    persist_basket_signals,
    persist_stat_arb_signals,
)

log = logging.getLogger("scanner")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


def run_once(min_edge_pct: float | None = None) -> dict[str, int]:
    """Single scan cycle. Returns counts per detector."""
    min_edge = min_edge_pct if min_edge_pct is not None else CONFIG.min_spread_pct

    with PolymarketClient() as pm:
        poly_events = pm.fetch_all_active_events()
    log.info("Fetched %d Polymarket events", len(poly_events))

    all_markets = [m for e in poly_events for m in e.markets]
    record_prices(all_markets)
    log.info("Persisted %d price snapshots", len(all_markets))

    # ----- basket -----
    liquid_events = [e for e in poly_events if e.volume_24h >= CONFIG.min_volume_usd]
    basket_signals = basket_scan(liquid_events, min_net_edge_pct=min_edge)
    log.info("Basket: %d raw signals ≥ %.2f%% net edge", len(basket_signals), min_edge)

    # Capital-efficiency filter
    basket_takeable = []
    for s in basket_signals:
        decision = evaluate_basket_signal(
            net_edge_pct=s.net_edge_pct,
            days_to_resolution=s.days_to_resolution,
            n_legs=s.n_legs,
        )
        if decision.take_trade:
            basket_takeable.append((s, decision))
    log.info("Basket: %d clear the hurdle rate", len(basket_takeable))
    persist_basket_signals([s for s, _ in basket_takeable])

    # ----- intra-market -----
    intra_signals = intra_scan(all_markets, min_net_edge_pct=min_edge)
    log.info("Intra-market: %d signals", len(intra_signals))

    # ----- mean reversion -----
    reversion_signals = scan_reversion(all_markets)
    log.info("Reversion: %d signals", len(reversion_signals))

    # ----- cross-market correlation (subset + union-bound violations) -----
    correlation_signals = scan_correlation(poly_events, min_gap_pct=max(2.0, min_edge))
    log.info("Correlation: %d signals", len(correlation_signals))

    # ----- statistical arbitrage (2-event risk-free via inclusion-exclusion) -----
    stat_arb_signals = scan_stat_arb(poly_events, min_net_roi_pct=max(0.5, min_edge))
    log.info("Stat-arb: %d risk-free triples", len(stat_arb_signals))
    persist_stat_arb_signals(stat_arb_signals)

    # ----- cross-venue (stub until Kalshi live) -----
    with KalshiClient() as k:
        kalshi_events = k.fetch_all_active_events()
    cross = match_cross_venue(poly_events, kalshi_events, min_spread_pct=min_edge)
    log.info("Cross-venue: %d signals (Kalshi configured=%s)", len(cross), bool(kalshi_events))

    # ----- alert dispatch -----
    fired = {"basket": 0, "intra": 0, "reversion": 0, "correlation": 0, "stat_arb": 0}
    for s, decision in basket_takeable:
        key = f"basket::{s.event_id}::{round(s.net_edge_pct, 1)}"
        if not already_alerted(key):
            send_sync(format_basket_signal(s, decision=decision))
            mark_alerted(key)
            fired["basket"] += 1
    for s in intra_signals:
        key = f"intra::{s.market_id}::{round(s.net_edge_pct, 1)}"
        if not already_alerted(key):
            send_sync(format_intra_market_signal(s))
            mark_alerted(key)
            fired["intra"] += 1
    for s in reversion_signals:
        key = f"rev::{s.market_id}::{round(s.z_score, 1)}"
        if not already_alerted(key):
            send_sync(format_reversion_signal(s))
            mark_alerted(key)
            fired["reversion"] += 1
    for s in correlation_signals:
        key = f"corr::{s.kind}::{s.primary_market.id}::{round(s.net_edge_pct, 1)}"
        if not already_alerted(key):
            send_sync(format_correlation_signal(s))
            mark_alerted(key)
            fired["correlation"] += 1
    for s in stat_arb_signals:
        key = (
            f"statarb::{s.arb_type}::{s.market_any.id}::"
            f"{s.market_a.id}::{s.market_b.id}::{round(s.net_roi_pct, 1)}"
        )
        if not already_alerted(key):
            send_sync(format_stat_arb_signal(s))
            mark_alerted(key)
            fired["stat_arb"] += 1

    log.info("Alerts fired: %s", fired)
    return fired


def run_forever() -> None:
    log.info("Radar scanner starting, poll=%ds", CONFIG.poll_interval_seconds)
    while True:
        try:
            run_once()
        except Exception:  # noqa: BLE001 — never kill the loop
            log.exception("scan cycle failed")
        time.sleep(CONFIG.poll_interval_seconds)


if __name__ == "__main__":
    run_forever()
