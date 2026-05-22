"""
Synthetic EPL relegation test — verifies the upgraded basket_arb detector
handles multi-winner baskets with locked legs correctly.

Scenario: EPL relegation, 9 teams, T=3 winners (3 get relegated).
  - Wolves (0.999) and Burnley (0.996) → yes_locked (already relegated)
  - Newcastle (0.004), Crystal Palace (0.003), Fulham (0.002) → no_locked (safe)
  - West Ham (0.35), Tottenham (0.512), Nottm Forest (0.18), Leeds (0.06) → live
  basket_sum ≈ 3.106  →  T = 3
  remaining_winners = 3 - 2 = 1
  live_sum ≈ 1.102  vs target 1.0  →  overlay (live_sum > remaining)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.polymarket_client import Market, Event
from src.basket_arb import analyze_basket, suggest_playbook


def _mkm(question: str, yes: float, slug: str = "test") -> Market:
    return Market(
        id=slug,
        question=question,
        slug=slug,
        outcomes=["Yes", "No"],
        prices=[yes, round(1 - yes, 4)],
        volume_24h=10000.0,
        liquidity=5000.0,
        active=True,
        closed=False,
        end_date="2025-06-01T00:00:00Z",
    )


def build_epl_event() -> Event:
    markets = [
        _mkm("Wolves relegated?",        0.999, "wolves"),
        _mkm("Burnley relegated?",        0.996, "burnley"),
        _mkm("West Ham relegated?",       0.350, "westham"),
        _mkm("Tottenham relegated?",      0.512, "spurs"),
        _mkm("Nottm Forest relegated?",   0.180, "forest"),
        _mkm("Leeds relegated?",          0.060, "leeds"),
        _mkm("Newcastle relegated?",      0.004, "newcastle"),
        _mkm("Crystal Palace relegated?", 0.003, "palace"),
        _mkm("Fulham relegated?",         0.002, "fulham"),
    ]
    return Event(
        id="epl-releg",
        slug="epl-relegation-2025",
        title="EPL Relegation 2024-25",
        description="Which 3 teams will be relegated?",
        category="sports",
        markets=markets,
        volume_24h=500000.0,
    )


def test_epl_basket():
    ev = build_epl_event()

    # Force is_basket = True (our question text contains "relegated" which
    # triggers the non-exclusive filter — patch around it for this test).
    # We test analyze_basket directly by monkey-patching.
    original_is_basket = Event.is_basket.fget
    Event.is_basket = property(lambda self: len(self.markets) >= 3)
    try:
        sig = analyze_basket(ev)
    finally:
        Event.is_basket = property(original_is_basket)

    assert sig is not None, "Expected a BasketSignal but got None"

    # --- T inference ---
    assert sig.expected_winners == 3, f"T should be 3, got {sig.expected_winners}"

    # --- Leg classification ---
    assert len(sig.yes_locked_legs) == 2, f"2 yes_locked expected, got {len(sig.yes_locked_legs)}"
    assert len(sig.no_locked_legs) == 3, f"3 no_locked expected, got {len(sig.no_locked_legs)}"
    assert sig.live_legs == 4, f"4 live legs expected, got {sig.live_legs}"

    # --- Remaining winners ---
    assert sig.remaining_winners == 1, f"remaining_winners should be 1, got {sig.remaining_winners}"

    # --- Direction ---
    assert sig.direction == "overlay", f"Direction should be overlay, got {sig.direction}"

    # --- Live sum should be ~1.102 ---
    expected_live_sum = 0.35 + 0.512 + 0.18 + 0.06
    assert abs(sig.live_sum - expected_live_sum) < 0.01, \
        f"live_sum should be ~{expected_live_sum:.3f}, got {sig.live_sum:.3f}"

    # --- Ask-side cost should be close to $3.00 (4 NO legs ~ 0.65+0.49+0.82+0.94 + spread) ---
    mid_cost = (1 - 0.35) + (1 - 0.512) + (1 - 0.18) + (1 - 0.06)
    assert sig.mid_side_cost > 2.8, f"mid_side_cost too low: {sig.mid_side_cost}"
    assert sig.ask_side_cost > sig.mid_side_cost, "ask_side_cost must exceed mid_side_cost (spread)"

    # --- Limit ladder has 3 rungs ---
    assert len(sig.limit_ladder) == 3, f"Expected 3 ladder rungs, got {len(sig.limit_ladder)}"
    labels = [r.label for r in sig.limit_ladder]
    assert labels == ["aggressive", "balanced", "patient"], f"Wrong rung labels: {labels}"

    # --- Worst-case loss should be computed (we have yes_locked legs) ---
    assert sig.worst_case_loss_usd < 0, f"worst_case should be negative, got {sig.worst_case_loss_usd}"

    # --- Playbook generation ---
    playbook = suggest_playbook(sig, bankroll_usd=1000.0)
    assert len(playbook) > 3, "Playbook should have multiple steps"

    print("ALL ASSERTIONS PASSED")
    print(f"  T = {sig.expected_winners}")
    print(f"  yes_locked = {len(sig.yes_locked_legs)}, no_locked = {len(sig.no_locked_legs)}, live = {sig.live_legs}")
    print(f"  remaining_winners = {sig.remaining_winners}")
    print(f"  direction = {sig.direction}")
    print(f"  live_sum = {sig.live_sum:.4f}")
    print(f"  mid_side_cost = ${sig.mid_side_cost:.4f}")
    print(f"  ask_side_cost = ${sig.ask_side_cost:.4f}")
    print(f"  ask_side_edge = {sig.ask_side_edge_pct:.2f}%")
    print(f"  worst_case_loss = ${sig.worst_case_loss_usd:.2f} ({sig.worst_case_loss_pct:.1f}%)")
    print(f"  ladder rungs: {[(r.label, f'${r.total_cost:.3f}', f'{r.locked_edge_pct:.2f}%') for r in sig.limit_ladder]}")
    return sig


if __name__ == "__main__":
    test_epl_basket()
