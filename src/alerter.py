"""
Telegram alerter. Silently no-ops if credentials aren't set.

Setup (one-time):
  1. In Telegram, message @BotFather → /newbot → name it → copy token → put in TELEGRAM_BOT_TOKEN.
  2. Start a chat with your new bot, send any message.
  3. Message @userinfobot → it replies with your numeric chat id → put in TELEGRAM_CHAT_ID.
"""
from __future__ import annotations

import asyncio
import logging

from .basket_arb import BasketSignal
from .config import CONFIG
from .correlation_arb import CorrelationSignal
from .intra_market_arb import IntraMarketSignal
from .matcher import CrossVenueSignal
from .mean_reversion import ReversionSignal
from .sizing import SizingDecision
from .stat_arb_detector import StatArbSignal

log = logging.getLogger("alerter")

try:
    from telegram import Bot
    from telegram.constants import ParseMode
    _TG_AVAILABLE = True
except ImportError:
    _TG_AVAILABLE = False


def _is_configured() -> bool:
    return bool(_TG_AVAILABLE and CONFIG.telegram_bot_token and CONFIG.telegram_chat_id)


async def _send(text: str) -> None:
    if not _is_configured():
        log.info("Telegram not configured — would have sent:\n%s", text)
        return
    bot = Bot(token=CONFIG.telegram_bot_token)
    try:
        await bot.send_message(
            chat_id=CONFIG.telegram_chat_id,
            text=text,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )
    except Exception as e:  # noqa: BLE001 — we want broad resilience here
        log.warning("Telegram send failed: %s", e)


def send_sync(text: str) -> None:
    """Blocking wrapper — fine from scheduler-thread context."""
    try:
        asyncio.run(_send(text))
    except RuntimeError:
        loop = asyncio.get_event_loop()
        loop.create_task(_send(text))


# ---- formatters ----

def format_basket_signal(s: BasketSignal, decision: SizingDecision | None = None) -> str:
    emoji = "🔺" if s.direction == "overlay" else "🔻"
    lines = [
        f"<b>{emoji} Basket {s.direction} — {s.event_title}</b>",
        f"Sum of YES = <b>{s.basket_sum:.4f}</b>  ({s.n_legs} legs)",
        f"Net edge: <b>{s.net_edge_pct:.2f}%</b>   Annualized: <b>{s.annualized_edge_pct:.2f}% APR</b>",
        f"Beats risk-free: {'✅' if s.beats_risk_free else '❌'}",
    ]
    if s.days_to_resolution is not None:
        lines.append(f"Resolves in ~{s.days_to_resolution:.1f} days")
    if s.dead_outcomes:
        lines.append(f"Dead-outcome candidates: {len(s.dead_outcomes)}")
    if decision is not None:
        lines.append(
            f"Half-Kelly size: <b>{decision.suggested_fraction_of_bankroll * 100:.2f}%</b> of bankroll  "
            f"(hurdle {decision.hurdle_rate_pct:.1f}% APR)"
        )
    lines.append(f"https://polymarket.com/event/{s.event_slug}")
    return "\n".join(lines)


def format_intra_market_signal(s: IntraMarketSignal) -> str:
    return (
        f"<b>⚡ Intra-market mispricing — {s.question[:80]}</b>\n"
        f"YES {s.yes_price:.3f}  +  NO {s.no_price:.3f}  =  <b>{s.sum_yn:.4f}</b>\n"
        f"Net edge: <b>{s.net_edge_pct:.2f}%</b>   Action: {s.direction}\n"
        f"24h volume: ${s.volume_24h:,.0f}   Liquidity: ${s.liquidity:,.0f}\n"
        f"https://polymarket.com/market/{s.slug}"
    )


def format_reversion_signal(s: ReversionSignal) -> str:
    arrow = "📉" if s.move_pct < 0 else "📈"
    return (
        f"<b>{arrow} Mean-reversion candidate — {s.question[:80]}</b>\n"
        f"Moved {s.move_pct:+.1f}pp over {s.window_hours:.0f}h (z = {s.z_score:+.2f})\n"
        f"Current {s.current_price:.3f}  ←  was {s.recent_price:.3f}\n"
        f"Action: <b>{s.direction}</b>\n"
        f"(n = {s.n_samples} samples — exploit: 58% of Polymarket markets show negative serial correlation)\n"
        f"https://polymarket.com/market/{s.slug}"
    )


def format_crossvenue_signal(s: CrossVenueSignal) -> str:
    return (
        f"<b>⚡ Cross-venue spread {s.spread_pct:.2f}%</b>\n"
        f"Polymarket: {s.poly_price:.3f}  |  Kalshi: {s.kalshi_price:.3f}\n"
        f"Action: {s.direction}\n"
        f"{s.poly_question}"
    )


def format_stat_arb_signal(s: StatArbSignal) -> str:
    """
    Highest-priority alert format — these are risk-free arbs (if executed atomically).
    """
    type_label = {
        "Negative_Intersection": "Negative Intersection (P_A + P_B < P_Any)",
        "Subset_Mispricing": "Subset Mispricing (specific > umbrella)",
    }.get(s.arb_type, s.arb_type)

    leg_lines = []
    for leg in s.execution_plan:
        action = "BUY YES" if leg["action"] == "BUY_YES" else "BUY NO"
        leg_lines.append(
            f"  · {action} @ {leg['price']:.3f} → {leg['market'][:60]}  "
            f"(cost ${leg['share_cost']:.3f})"
        )

    lines = [
        f"<b>⚡ RISK-FREE ARB — {type_label}</b>",
        f"Event: <b>{s.event_title}</b>",
        f"Entity: <b>{s.entity}</b>",
        f"Total cost per $1 payout: <b>${s.total_cost:.4f}</b>",
        f"Guaranteed profit: <b>${s.guaranteed_profit:.4f}</b>",
        f"Gross ROI: {s.gross_roi_pct:.2f}%   Net ROI (after friction): <b>{s.net_roi_pct:.2f}%</b>",
        "Legs:",
        *leg_lines,
        f"Why: {s.rationale}",
        f"https://polymarket.com/event/{s.event_slug}",
    ]
    return "\n".join(lines)


def format_correlation_signal(s: CorrelationSignal) -> str:
    kind_emoji = {
        "subset": "🧩",
        "union_lower": "🧩",
        "union_upper": "🧩",
    }.get(s.kind, "🧩")
    kind_label = {
        "subset": "Subset violation",
        "union_lower": "Union lower-bound violation",
        "union_upper": "Union upper-bound violation",
    }.get(s.kind, s.kind)

    supporting = "\n".join(
        f"  · {m.question[:70]}  (slug: {m.slug})" for m in s.supporting_markets[:3]
    )
    lines = [
        f"<b>{kind_emoji} Correlation arb — {kind_label}</b>",
        f"Entity: <b>{s.entity}</b>",
        f"Primary: {s.primary_market.question[:80]}",
        f"  → YES = {s.p_primary:.3f}",
        f"Supporting markets:",
        supporting,
        f"Gap: <b>{s.raw_gap_pct:.2f}pp</b>   Net edge: <b>{s.net_edge_pct:.2f}%</b>",
        f"Action: {s.direction}",
        f"Why: {s.rationale}",
        f"https://polymarket.com/market/{s.primary_market.slug}",
    ]
    return "\n".join(lines)
