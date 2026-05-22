"""Centralized config loaded from .env (fail loud on missing values at call-site, not import-time)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _get(key: str, default: str | None = None) -> str | None:
    v = os.getenv(key, default)
    return v.strip() if isinstance(v, str) else v


@dataclass(frozen=True)
class Config:
    # Polymarket
    polymarket_gamma_base: str = "https://gamma-api.polymarket.com"
    polymarket_clob_base: str = "https://clob.polymarket.com"

    # Kalshi (stub)
    kalshi_api_base: str = _get("KALSHI_API_BASE", "https://api.elections.kalshi.com/trade-api/v2") or ""
    kalshi_email: str = _get("KALSHI_EMAIL", "") or ""
    kalshi_password: str = _get("KALSHI_PASSWORD", "") or ""

    # FRED
    fred_api_key: str = _get("FRED_API_KEY", "") or ""

    # Telegram
    telegram_bot_token: str = _get("TELEGRAM_BOT_TOKEN", "") or ""
    telegram_chat_id: str = _get("TELEGRAM_CHAT_ID", "") or ""

    # Scanner
    min_spread_pct: float = float(_get("MIN_SPREAD_PCT", "3.0") or 3.0)
    poll_interval_seconds: int = int(_get("POLL_INTERVAL_SECONDS", "60") or 60)
    min_volume_usd: float = float(_get("MIN_VOLUME_USD", "5000") or 5000)

    # Local
    db_path: str = "data/radar.db"


CONFIG = Config()
