"""
Kalshi adapter — STUB.

Kalshi requires US KYC + authenticated API access. You're blocked on that today.
This stub defines the same domain shape as polymarket_client.py so the matcher /
analyzer code is venue-agnostic. When you get credentials, fill in `login()` and
`fetch_active_events()` and everything downstream works unchanged.

Kalshi API docs: https://trading-api.readme.io/reference/
"""
from __future__ import annotations

from typing import Any

from .config import CONFIG
from .polymarket_client import Event, Market  # reuse domain types


class KalshiClient:
    """Stub. Raises NotImplementedError on network calls until you wire it up."""

    def __init__(self) -> None:
        self.email = CONFIG.kalshi_email
        self.password = CONFIG.kalshi_password
        self.base = CONFIG.kalshi_api_base
        self._token: str | None = None

    def is_configured(self) -> bool:
        return bool(self.email and self.password)

    # ---- public interface matching PolymarketClient ----

    def fetch_active_events(self, limit: int = 100, offset: int = 0) -> list[Event]:
        if not self.is_configured():
            return []  # silent no-op so the app runs Polymarket-only
        raise NotImplementedError(
            "Kalshi fetch not implemented yet. When you have KYC + API key:\n"
            "  1. POST {base}/login with {email, password} → capture token\n"
            "  2. GET {base}/events?status=open with Authorization: Bearer <token>\n"
            "  3. Map each Kalshi event → Event, each market → Market (yes_price, volume, end_date)\n"
            "  4. Delete this NotImplementedError."
        )

    def fetch_all_active_events(self, page_size: int = 100, hard_cap: int = 2000) -> list[Event]:
        return self.fetch_active_events(limit=page_size)

    # ---- helpers for future use ----

    def login(self) -> str:
        raise NotImplementedError("Implement when KALSHI_EMAIL/KALSHI_PASSWORD are set.")

    def close(self) -> None:
        pass

    def __enter__(self) -> "KalshiClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
