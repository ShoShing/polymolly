"""
StatArbScanner — statistical arbitrage detector for 2-event prediction markets.

Core math (inclusion-exclusion principle):
    P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
    ⇒ P(A ∩ B) = P(A) + P(B) − P(A ∪ B)

A consistent probability measure MUST satisfy:
    Boole 1 (intersection ≥ 0):         P(A) + P(B) − P(A∪B) ≥ 0
    Boole 2 (union ≥ max):              P(A∪B) ≥ max(P(A), P(B))
    Boole 3 (Bonferroni upper bound):   P(A∪B) ≤ P(A) + P(B)

When market-implied prices violate any of these, a RISK-FREE arbitrage portfolio
exists. The scanner detects two canonical violations:

    Condition 1 — Negative Intersection
        P(A) + P(B) < P(A∪B)  ⇔  implied P(A∩B) < 0.
        Portfolio: BUY YES-A + BUY YES-B + BUY NO-Any.
        Logic: at least one of A, B, or (neither) must happen → one share pays $1.

    Condition 2 — Subset Mispricing
        P(A∪B) < P(A)   (or symmetrically < P(B)).
        Portfolio: BUY NO-A (the overpriced sub-event) + BUY YES-Any.
        Logic: if A happens, Any must happen by definition — NO-A is too cheap
        relative to YES-Any.

Payouts are in Polymarket-style $1-per-share contracts. A "NO" share on a market
priced at YES=p costs (1 − p) and pays $1 if the event does NOT occur, which is
economically identical to shorting the YES at p.

The class is intentionally pure — no network, no state. Feed it three prices,
get back a JSON-serializable verdict. Wire it into any data pipeline later by
calling scan_for_arbitrage() in a loop over candidate triples.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# Tradable price bounds on Polymarket (the book clips at $0.01 and $0.99).
_MIN_PRICE = 0.01
_MAX_PRICE = 0.99

# Numerical tolerance — below this we consider a "violation" to be noise,
# not a real mispricing worth executing (fees + slippage would eat it).
_EPS = 1e-9


class StatArbScanner:
    """
    Detect risk-free arbitrage across a triple of related YES-price markets:
        market A   (P_A)    — e.g., "Arsenal wins League"
        market B   (P_B)    — e.g., "Arsenal wins Cup"
        market Any (P_Any)  — e.g., "Arsenal wins at least one trophy"

    Assumption: A and B are mutually possible sub-events whose union IS the
    Any market. If A and B are NOT mutually exclusive, the intersection
    P(A∩B) is the unobserved degree of freedom — but Boole's bounds still
    hold, and violations of those bounds are the arb signals.

    Usage:
        scanner = StatArbScanner()
        result = scanner.scan_for_arbitrage(
            price_a=0.60, price_b=0.29, price_any=0.69,
            market_a="Arsenal wins League",
            market_b="Arsenal wins Cup",
            market_any="Arsenal wins at least one trophy",
        )
        if result["arbitrage_found"]:
            print(result)
    """

    def __init__(
        self,
        min_price: float = _MIN_PRICE,
        max_price: float = _MAX_PRICE,
        min_roi_pct: float = 0.0,
    ) -> None:
        """
        Args:
            min_price:   Reject inputs below this (un-tradable book edge).
            max_price:   Reject inputs above this (un-tradable book edge).
            min_roi_pct: Filter out arbs with ROI below this threshold (default
                         0 — return every mathematically-valid arb).
        """
        if not (0 < min_price < max_price < 1):
            raise ValueError("min_price / max_price must satisfy 0 < min < max < 1.")
        self.min_price = min_price
        self.max_price = max_price
        self.min_roi_pct = min_roi_pct

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    def _validate(self, price_a: float, price_b: float, price_any: float) -> None:
        """Raise ValueError on any invalid price. Called from both public methods."""
        for name, p in (("price_a", price_a), ("price_b", price_b), ("price_any", price_any)):
            if not isinstance(p, (int, float)):
                raise TypeError(f"{name} must be numeric, got {type(p).__name__}.")
            if not (self.min_price <= p <= self.max_price):
                raise ValueError(
                    f"{name} = {p} is outside tradable range "
                    f"[{self.min_price}, {self.max_price}]."
                )

    # ------------------------------------------------------------------
    # Method 1 — implied joint distribution over {A, B}
    # ------------------------------------------------------------------
    def calculate_implied_probs(
        self, price_a: float, price_b: float, price_any: float
    ) -> dict[str, float]:
        """
        Decompose the three market prices into the implied 4-state distribution:
            both     = P(A ∩ B)            = P(A) + P(B) − P(A∪B)
            only_a   = P(A \\ B)            = P(A) − P(A∩B)
            only_b   = P(B \\ A)            = P(B) − P(A∩B)
            none     = P(¬A ∩ ¬B)          = 1 − P(A∪B)

        Returns a dict with those four entries. Note: values CAN be negative
        (or >1) when the market is internally inconsistent — that's the whole
        point of the scanner. Negative values are the arb signal itself.

        This function does NOT clamp or normalize — it reports the raw implied
        probabilities so downstream code can reason about violations.
        """
        self._validate(price_a, price_b, price_any)

        both = price_a + price_b - price_any
        only_a = price_a - both          # = price_any - price_b
        only_b = price_b - both          # = price_any - price_a
        none = 1.0 - price_any

        return {
            "both": both,
            "only_a": only_a,
            "only_b": only_b,
            "none": none,
        }

    # ------------------------------------------------------------------
    # Method 2 — arbitrage scanner
    # ------------------------------------------------------------------
    def scan_for_arbitrage(
        self,
        price_a: float,
        price_b: float,
        price_any: float,
        market_a: str = "A",
        market_b: str = "B",
        market_any: str = "A ∪ B",
    ) -> dict[str, Any]:
        """
        Evaluate the triple against Condition 1 and Condition 2.

        Returns a JSON-serializable dict:
            {
              "arbitrage_found":   bool,
              "type":              "Negative_Intersection" | "Subset_Mispricing" | None,
              "implied_probs":     {"both": ..., "only_a": ..., "only_b": ..., "none": ...},
              "execution_plan":    [ { "action": "BUY_YES"|"BUY_NO", "market": str,
                                        "price": float, "share_cost": float }, ... ],
              "total_cost":        float,    # USD per $1 guaranteed payout
              "guaranteed_profit": float,    # USD (may be 0 in worst-case state)
              "worst_case_payout": float,    # lowest payout across all 4 states
              "roi_percentage":    float,    # guaranteed_profit / total_cost * 100
              "rationale":         str,
            }

        If no arb (or ROI below self.min_roi_pct), returns a dict with
        arbitrage_found=False and the implied_probs for transparency.
        """
        self._validate(price_a, price_b, price_any)
        probs = self.calculate_implied_probs(price_a, price_b, price_any)

        # ----- Condition 1: Negative Intersection -----
        #   P(A) + P(B) < P(A∪B)  ⇒  implied P(both) < 0.
        if probs["both"] < -_EPS:
            return self._build_condition_1_response(
                price_a, price_b, price_any, market_a, market_b, market_any, probs
            )

        # ----- Condition 2: Subset Mispricing -----
        #   P(A∪B) < P(A)   or   P(A∪B) < P(B).
        #
        #   only_a = price_any − price_b  →  only_a < 0  ⇔  B > Any  (B is the violator)
        #   only_b = price_any − price_a  →  only_b < 0  ⇔  A > Any  (A is the violator)
        if probs["only_b"] < -_EPS:
            # A is priced higher than A∪B — impossible since A ⊆ (A∪B).
            return self._build_condition_2_response(
                over_price=price_a,
                over_market=market_a,
                other_price=price_b,
                other_market=market_b,
                price_any=price_any,
                market_any=market_any,
                probs=probs,
                over_label="A",
            )
        if probs["only_a"] < -_EPS:
            # B is priced higher than A∪B — impossible since B ⊆ (A∪B).
            return self._build_condition_2_response(
                over_price=price_b,
                over_market=market_b,
                other_price=price_a,
                other_market=market_a,
                price_any=price_any,
                market_any=market_any,
                probs=probs,
                over_label="B",
            )

        # No violation — market is internally consistent (Boole's bounds all hold).
        return {
            "arbitrage_found": False,
            "type": None,
            "implied_probs": probs,
            "execution_plan": [],
            "total_cost": 0.0,
            "guaranteed_profit": 0.0,
            "worst_case_payout": 0.0,
            "roi_percentage": 0.0,
            "rationale": (
                f"No arbitrage. Implied P(A∩B) = {probs['both']:.4f} ∈ [0, 1]; "
                f"P(A∪B) ≥ max(P(A), P(B)) holds; P(A∪B) ≤ P(A)+P(B) holds. "
                f"Market is internally consistent — any trade has directional risk."
            ),
        }

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------
    def _build_condition_1_response(
        self,
        price_a: float,
        price_b: float,
        price_any: float,
        market_a: str,
        market_b: str,
        market_any: str,
        probs: dict[str, float],
    ) -> dict[str, Any]:
        """
        Condition 1 — Negative Intersection.
            P_A + P_B < P_Any  ⇒  implied P(A∩B) < 0 (impossible).

        Portfolio (1 share each):
            BUY YES-A    at price_a           → pays $1 iff A
            BUY YES-B    at price_b           → pays $1 iff B
            BUY NO-Any   at (1 - price_any)   → pays $1 iff neither A nor B

        Payout in each of the 4 states:
            both only ...... YES-A pays + YES-B pays = $2
            only A ......... YES-A pays            = $1
            only B ......... YES-B pays            = $1
            none ........... NO-Any pays           = $1
        Worst-case = $1. Total cost = p_a + p_b + (1 - p_any).
        Since p_a + p_b < p_any  ⇒  cost < 1  ⇒  guaranteed profit.
        """
        cost_a = price_a
        cost_b = price_b
        cost_no_any = 1.0 - price_any
        total_cost = cost_a + cost_b + cost_no_any
        worst_case_payout = 1.0
        guaranteed_profit = worst_case_payout - total_cost
        roi = (guaranteed_profit / total_cost) * 100.0 if total_cost > 0 else 0.0

        if roi < self.min_roi_pct:
            return {
                "arbitrage_found": False,
                "type": None,
                "implied_probs": probs,
                "execution_plan": [],
                "total_cost": round(total_cost, 6),
                "guaranteed_profit": round(guaranteed_profit, 6),
                "worst_case_payout": worst_case_payout,
                "roi_percentage": round(roi, 4),
                "rationale": f"ROI {roi:.4f}% below min_roi_pct {self.min_roi_pct}%.",
            }

        return {
            "arbitrage_found": True,
            "type": "Negative_Intersection",
            "implied_probs": probs,
            "execution_plan": [
                {"action": "BUY_YES", "market": market_a, "price": price_a, "share_cost": cost_a},
                {"action": "BUY_YES", "market": market_b, "price": price_b, "share_cost": cost_b},
                {"action": "BUY_NO", "market": market_any, "price": price_any, "share_cost": cost_no_any},
            ],
            "total_cost": round(total_cost, 6),
            "guaranteed_profit": round(guaranteed_profit, 6),
            "worst_case_payout": worst_case_payout,
            "roi_percentage": round(roi, 4),
            "rationale": (
                f"P(A) + P(B) = {price_a + price_b:.4f} < P(A∪B) = {price_any:.4f}. "
                f"Implied P(A∩B) = {probs['both']:.4f} < 0 is impossible. "
                f"Portfolio pays ≥ $1 in every state at cost ${total_cost:.4f}."
            ),
        }

    def _build_condition_2_response(
        self,
        over_price: float,
        over_market: str,
        other_price: float,
        other_market: str,
        price_any: float,
        market_any: str,
        probs: dict[str, float],
        over_label: str,
    ) -> dict[str, Any]:
        """
        Condition 2 — Subset Mispricing.
            P(A∪B) < P(over)   where `over` ∈ {A, B}.

        Since (over) ⊆ (A∪B) by definition, P(over) ≤ P(A∪B) must hold.
        When the market violates this, NO-over is too cheap relative to YES-Any.

        Portfolio (1 share each):
            BUY NO-over  at (1 - over_price)  → pays $1 iff over does NOT happen
            BUY YES-Any  at price_any         → pays $1 iff A or B happens

        Payout table (with 'over' = A for illustration — symmetric for B):
            both ........ YES-Any pays            = $1  (NO-A loses)
            only A ...... YES-Any pays            = $1  (NO-A loses)
            only B ...... NO-A pays + YES-Any pays = $2
            none ........ NO-A pays               = $1
        Worst-case = $1. Total cost = (1 - over_price) + price_any.
        Since price_any < over_price  ⇒  cost < 1  ⇒  guaranteed profit.
        """
        cost_no_over = 1.0 - over_price
        cost_yes_any = price_any
        total_cost = cost_no_over + cost_yes_any
        worst_case_payout = 1.0
        guaranteed_profit = worst_case_payout - total_cost
        roi = (guaranteed_profit / total_cost) * 100.0 if total_cost > 0 else 0.0

        if roi < self.min_roi_pct:
            return {
                "arbitrage_found": False,
                "type": None,
                "implied_probs": probs,
                "execution_plan": [],
                "total_cost": round(total_cost, 6),
                "guaranteed_profit": round(guaranteed_profit, 6),
                "worst_case_payout": worst_case_payout,
                "roi_percentage": round(roi, 4),
                "rationale": f"ROI {roi:.4f}% below min_roi_pct {self.min_roi_pct}%.",
            }

        return {
            "arbitrage_found": True,
            "type": "Subset_Mispricing",
            "implied_probs": probs,
            "execution_plan": [
                {"action": "BUY_NO", "market": over_market, "price": over_price, "share_cost": cost_no_over},
                {"action": "BUY_YES", "market": market_any, "price": price_any, "share_cost": cost_yes_any},
            ],
            "total_cost": round(total_cost, 6),
            "guaranteed_profit": round(guaranteed_profit, 6),
            "worst_case_payout": worst_case_payout,
            "roi_percentage": round(roi, 4),
            "rationale": (
                f"P({over_label}) = {over_price:.4f} > P(A∪B) = {price_any:.4f}, "
                f"but {over_label} ⊆ (A∪B) ⇒ P({over_label}) ≤ P(A∪B). "
                f"Portfolio pays ≥ $1 in every state at cost ${total_cost:.4f}. "
                f"(Other market P({'B' if over_label == 'A' else 'A'}) = {other_price:.4f} not traded.)"
            ),
        }


# ----------------------------------------------------------------------
# Built-in verification (runs only when executed directly)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json

    scanner = StatArbScanner()

    test_cases = [
        # (label, price_a, price_b, price_any, expected_type)
        ("Arsenal (consistent, no arb)", 0.60, 0.29, 0.69, None),
        ("Arsenal tight (still no arb)", 0.60, 0.29, 0.75, None),
        ("Negative Intersection",        0.30, 0.25, 0.70, "Negative_Intersection"),
        ("Subset Mispricing (A > Any)",  0.50, 0.20, 0.45, "Subset_Mispricing"),
        ("Subset Mispricing (B > Any)",  0.20, 0.55, 0.50, "Subset_Mispricing"),
        ("Edge of no-arb boundary",      0.40, 0.30, 0.70, None),  # P(both)=0 exactly
    ]

    print("=" * 78)
    print(f"{'Test case':<38} {'Expected':<24} {'Got':<24} OK")
    print("=" * 78)
    for label, pa, pb, pany, expected in test_cases:
        result = scanner.scan_for_arbitrage(pa, pb, pany)
        got = result["type"]
        ok = "✓" if got == expected else "✗"
        print(f"{label:<38} {str(expected):<24} {str(got):<24} {ok}")

    print("\n" + "=" * 78)
    print("Arsenal full response (no arb):")
    print("=" * 78)
    res = scanner.scan_for_arbitrage(
        0.60, 0.29, 0.69,
        market_a="Arsenal wins League",
        market_b="Arsenal wins Cup",
        market_any="Arsenal wins at least one trophy",
    )
    print(json.dumps(res, indent=2))

    print("\n" + "=" * 78)
    print("Negative Intersection full response:")
    print("=" * 78)
    res = scanner.scan_for_arbitrage(
        0.30, 0.25, 0.70,
        market_a="Event A", market_b="Event B", market_any="A or B",
    )
    print(json.dumps(res, indent=2))

    print("\n" + "=" * 78)
    print("Subset Mispricing full response:")
    print("=" * 78)
    res = scanner.scan_for_arbitrage(
        0.50, 0.20, 0.45,
        market_a="Event A", market_b="Event B", market_any="A or B",
    )
    print(json.dumps(res, indent=2))
