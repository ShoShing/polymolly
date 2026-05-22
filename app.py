"""
Polymarket Radar — Streamlit dashboard.
Run with:  streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.basket_arb import BasketSignal, scan, suggest_playbook as basket_playbook
from src.config import CONFIG
from src.correlation_arb import scan_correlation, suggest_playbook as corr_playbook
from src.intra_market_arb import scan_markets as intra_scan, suggest_playbook as intra_playbook
from src.macro import build_macro_signals
from src.mean_reversion import record_prices, scan_reversion
from src.polymarket_client import PolymarketClient
from src.sizing import evaluate_basket_signal
from src.stat_arb_detector import scan_stat_arb, suggest_playbook as stat_arb_playbook

st.set_page_config(
    page_title="Polymarket Radar",
    page_icon="📡",
    layout="wide",
)

# ---------- cached data ----------

@st.cache_data(ttl=60)
def load_events() -> list:
    with PolymarketClient() as pm:
        return pm.fetch_all_active_events()


@st.cache_data(ttl=60)
def compute_signals(min_edge: float) -> list[BasketSignal]:
    events = load_events()
    liquid = [e for e in events if e.volume_24h >= CONFIG.min_volume_usd]
    return scan(liquid, min_net_edge_pct=min_edge)


@st.cache_data(ttl=60)
def compute_stat_arb(min_roi: float) -> list:
    events = load_events()
    return scan_stat_arb(events, min_net_roi_pct=min_roi)


# ---------- sidebar ----------

with st.sidebar:
    st.header("📡 Radar Settings")
    min_edge = st.slider("Min net edge (%)", 0.0, 20.0, 1.0, 0.1)
    bankroll = st.number_input(
        "Your bankroll ($)",
        min_value=100, max_value=1_000_000, value=1000, step=100,
        help="Used to size the suggested stake (half-Kelly per leg).",
    )
    st.caption(f"Volume floor: ${CONFIG.min_volume_usd:,.0f}")
    if st.button("🔄 Refresh now"):
        load_events.clear()
        compute_signals.clear()
        st.rerun()
    st.divider()
    st.caption(
        "Kalshi: stubbed (no US KYC). Fill `KALSHI_EMAIL`/`KALSHI_PASSWORD` in `.env` "
        "and implement `kalshi_client.py` when you have access."
    )

# ---------- header ----------

st.title("📡 Polymarket Radar")
st.caption(
    "Basket-arbitrage detection + macro overlay. "
    "**This is edge detection, not financial advice. No trade is risk-free.**"
)

events = load_events()
signals = compute_signals(min_edge)

_stat_arb_preview = compute_stat_arb(0.5)
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Active events", f"{len(events):,}")
col2.metric("Basket-eligible", sum(1 for e in events if e.is_basket))
col3.metric("Basket signals", len(signals))
col4.metric("Risk-free arbs", len(_stat_arb_preview))
col5.metric(
    "Top annualized edge",
    f"{max((s.annualized_edge_pct for s in signals), default=0):.1f}% APR",
)

st.divider()

# ---------- signals table ----------

@st.cache_data(ttl=60)
def compute_intra_market() -> list:
    events = load_events()
    markets = [m for e in events for m in e.markets]
    # Persist snapshots so the reversion detector accumulates history over time.
    try:
        record_prices(markets)
    except Exception:
        pass
    return intra_scan(markets, min_net_edge_pct=0.3)


@st.cache_data(ttl=60)
def compute_reversion() -> list:
    events = load_events()
    markets = [m for e in events for m in e.markets]
    return scan_reversion(markets)


@st.cache_data(ttl=60)
def compute_correlation(min_gap: float) -> list:
    events = load_events()
    return scan_correlation(events, min_gap_pct=min_gap)


tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "⚡ Stat-arb (risk-free)",
    "🎯 Basket arb",
    "⚡ Intra-market",
    "📉 Mean reversion",
    "🧩 Correlation arb",
    "📈 Macro overlay",
    "🌐 All events",
    "🧮 Surebet calc",
])

with tab0:
    st.subheader("Statistical arbitrage — risk-free 2-event triples")
    st.caption(
        "These are the highest-priority signals: genuine **risk-free** arbs derived from "
        "inclusion-exclusion on the same entity across 3 related markets "
        "(specific A, specific B, umbrella A∪B). When the market violates "
        "P(A) + P(B) ≥ P(A∪B) or P(A∪B) ≥ max(P(A),P(B)), buying the right portfolio "
        "pays ≥ $1 in every possible outcome for less than $1 cost. **All legs must fill atomically**."
    )
    stat_min_roi = st.slider(
        "Min net ROI (%, after friction)", 0.1, 20.0, 0.5, 0.1, key="stat_min_roi",
        help="Net of 0.6% (2-leg) / 0.9% (3-leg) round-trip friction.",
    )
    stat_sigs = compute_stat_arb(stat_min_roi)
    if not stat_sigs:
        st.info(
            f"No risk-free arb triples above {stat_min_roi:.1f}% net ROI. "
            "These are rare — the detector enumerates (A, B, A∪B) triples per entity across "
            "all active events. Genuine risk-free mispricings get picked off fast by pros. "
            "Lower the threshold to surface borderline candidates for manual review."
        )
    else:
        type_labels = {
            "Negative_Intersection": "Neg. Intersection",
            "Subset_Mispricing":     "Subset Mispricing",
        }
        df = pd.DataFrame([
            {
                "Type":          type_labels.get(s.arb_type, s.arb_type),
                "Entity":        s.entity,
                "Event":         s.event_title[:50],
                "Cost / $1":     round(s.total_cost, 4),
                "Profit / $1":   round(s.guaranteed_profit, 4),
                "Gross ROI %":   round(s.gross_roi_pct, 2),
                "Net ROI %":     round(s.net_roi_pct, 2),
                "P_A":           round(s.price_a, 3),
                "P_B":           round(s.price_b, 3),
                "P_Any":         round(s.price_any, 3),
                "Link":          f"https://polymarket.com/event/{s.event_slug}",
            }
            for s in stat_sigs
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Link": st.column_config.LinkColumn("Open event")},
            hide_index=True,
        )

        st.subheader("Signal detail")
        picked = st.selectbox(
            "Inspect a stat-arb signal",
            options=list(range(len(stat_sigs))),
            format_func=lambda i: (
                f"[{type_labels.get(stat_sigs[i].arb_type, stat_sigs[i].arb_type)}] "
                f"{stat_sigs[i].entity} — {stat_sigs[i].net_roi_pct:.2f}% ROI"
            ),
            key="stat_pick",
        )
        s = stat_sigs[picked]
        with st.container(border=True):
            st.markdown(f"**Entity:** `{s.entity}`  ·  **Event:** {s.event_title}")
            st.markdown(f"**Type:** {type_labels.get(s.arb_type, s.arb_type)}")
            st.markdown(
                f"**Cost:** ${s.total_cost:.4f}  ·  "
                f"**Guaranteed profit:** ${s.guaranteed_profit:.4f}  ·  "
                f"**Net ROI:** {s.net_roi_pct:.2f}%"
            )
            st.markdown("**Implied probabilities from the three market prices:**")
            ip_df = pd.DataFrame([
                {"State": "both (A ∩ B)",    "Implied P": round(s.implied_probs["both"], 4)},
                {"State": "only A",          "Implied P": round(s.implied_probs["only_a"], 4)},
                {"State": "only B",          "Implied P": round(s.implied_probs["only_b"], 4)},
                {"State": "neither",         "Implied P": round(s.implied_probs["none"], 4)},
            ])
            st.dataframe(ip_df, hide_index=True, use_container_width=True)
            st.caption("Negative values = the arb signal. A valid probability distribution has all entries in [0, 1].")

            st.markdown("**Three markets involved:**")
            st.write(f"  • A: {s.market_a.question}  →  YES = {s.price_a:.3f}")
            st.write(f"  • B: {s.market_b.question}  →  YES = {s.price_b:.3f}")
            st.write(f"  • Any: {s.market_any.question}  →  YES = {s.price_any:.3f}")

            st.markdown("**Rationale:**")
            st.caption(s.rationale)

            st.markdown("---")
            st.markdown("### ⚡ How to approach this")
            for step in stat_arb_playbook(s, bankroll_usd=float(bankroll)):
                st.markdown(step)

with tab1:
    st.subheader("Basket arbitrage opportunities")
    st.caption(
        "Multi-winner basket detection with self-calibrating target inference. "
        "The detector infers T (expected winners) from Σ YES, classifies legs as "
        "locked-winner / locked-eliminated / live, and computes executable ask-side edge."
    )
    if not signals:
        st.info(f"No basket signals above {min_edge:.1f}% net edge. Lower the threshold or wait for volatility.")
    else:
        df = pd.DataFrame([
            {
                "Event": s.event_title[:55],
                "T": s.expected_winners,
                "Locked W": len(s.yes_locked_legs),
                "Remaining": s.remaining_winners,
                "Live / Total": f"{s.live_legs} / {s.n_legs}",
                "Live Σ": round(s.live_sum, 3),
                "Direction": s.direction,
                "Mid edge %": round(s.tradable_edge_pct, 2),
                "Ask edge %": round(s.ask_side_edge_pct, 2),
                "Net edge %": round(s.net_edge_pct, 2),
                "APR %": round(s.annualized_edge_pct, 1),
                "Worst loss %": round(s.worst_case_loss_pct, 1),
                "Days": round(s.days_to_resolution or 0, 1),
                "Link": f"https://polymarket.com/event/{s.event_slug}",
            }
            for s in signals
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Link": st.column_config.LinkColumn("Open on Polymarket")},
            hide_index=True,
        )

        st.subheader("Signal detail")
        picked = st.selectbox(
            "Inspect a signal",
            options=list(range(len(signals))),
            format_func=lambda i: f"{signals[i].event_title}  ({signals[i].net_edge_pct:.2f}%)",
        )
        sig = signals[picked]
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(f"**{sig.event_title}**")

            # --- Structure summary ---
            st.markdown(
                f"**Basket structure:** T = **{sig.expected_winners}** winners · "
                f"{len(sig.yes_locked_legs)} locked-winner · "
                f"{len(sig.no_locked_legs)} locked-eliminated · "
                f"**{sig.live_legs} live** · remaining to resolve: **{sig.remaining_winners}**"
            )
            st.write(
                f"Naive Σ: `{sig.basket_sum:.4f}` · Live Σ: `{sig.live_sum:.4f}` · "
                f"Direction: `{sig.direction}`"
            )

            # --- Edge breakdown ---
            st.markdown("**Edge breakdown:**")
            st.write(
                f"Raw: `{sig.raw_edge_pct:.2f}%` → "
                f"Mid-side tradable: `{sig.tradable_edge_pct:.2f}%` → "
                f"Net (−friction): **`{sig.net_edge_pct:.2f}%`** → "
                f"Ask-side executable: **`{sig.ask_side_edge_pct:.2f}%`**"
            )
            st.write(
                f"Mid-side cost: `${sig.mid_side_cost:.4f}` · "
                f"Ask-side cost: `${sig.ask_side_cost:.4f}` · "
                f"Spread ate: `${sig.ask_side_cost - sig.mid_side_cost:.4f}`"
            )

            # --- Locked legs ---
            if sig.yes_locked_legs:
                st.markdown(f"**Locked winners ({len(sig.yes_locked_legs)})** — already priced in, not traded:")
                for q, p in sig.yes_locked_legs:
                    st.caption(f"  {q[:70]}  @ YES = {p:.3f}")
            if sig.no_locked_legs:
                st.markdown(f"**Locked eliminated ({len(sig.no_locked_legs)})** — dead legs, skipped:")
                for q, p in sig.no_locked_legs[:5]:
                    st.caption(f"  {q[:70]}  @ YES = {p:.3f}")
                if len(sig.no_locked_legs) > 5:
                    st.caption(f"  … and {len(sig.no_locked_legs) - 5} more")

            # --- Live legs table ---
            st.markdown("**Live legs (tradable):**")
            leg_df = pd.DataFrame([
                {
                    "Outcome": snap.market.question[:60],
                    "YES mid": round(snap.yes_price, 4),
                    "NO ask est": round(snap.no_ask_est, 4),
                    "YES ask est": round(snap.yes_ask_est, 4),
                }
                for snap in sig.live_legs_detail
            ])
            st.dataframe(leg_df, use_container_width=True, hide_index=True)

            # --- Limit-price ladder ---
            if sig.limit_ladder:
                st.markdown("**Limit-price ladder** — pick ONE rung and place all limits simultaneously:")
                ladder_df = pd.DataFrame([
                    {
                        "Rung": r.label.upper(),
                        "Undercut": f"{r.undercut_pp:.0f}pp",
                        "Total cost": f"${r.total_cost:.3f}",
                        "Payout": f"${r.expected_payout:.2f}",
                        "Locked profit": f"${r.locked_profit_usd:.3f}",
                        "Edge %": f"{r.locked_edge_pct:.2f}%",
                        "Fill prob": r.fill_confidence,
                    }
                    for r in sig.limit_ladder
                ])
                st.dataframe(ladder_df, use_container_width=True, hide_index=True)

            # --- Worst-case risk ---
            if sig.yes_locked_legs and sig.worst_case_loss_pct != 0:
                st.markdown("**Worst-case scenario** (one locked-winner surprise-flips):")
                st.write(
                    f"Payout drops to `${sig.worst_case_payout:.2f}` → "
                    f"loss `${sig.worst_case_loss_usd:.2f}` "
                    f"(**{sig.worst_case_loss_pct:.1f}%** of stake)"
                )

            # --- Notes ---
            st.markdown("**Analysis notes:**")
            for n in sig.notes:
                st.caption(n)

            with st.container(border=True):
                st.markdown("### How to approach this")
                for step in basket_playbook(sig, bankroll_usd=float(bankroll)):
                    st.markdown(step)
        with c2:
            # --- Bar chart: all live legs YES prices ---
            fig = go.Figure(go.Bar(
                x=[snap.market.question[:30] + "…" if len(snap.market.question) > 30
                   else snap.market.question for snap in sig.live_legs_detail],
                y=[snap.yes_price for snap in sig.live_legs_detail],
                marker_color="steelblue",
                name="YES price",
            ))
            target_line = sig.remaining_winners / max(sig.live_legs, 1)
            fig.add_hline(y=target_line, line_dash="dash", line_color="orange",
                          annotation_text=f"Fair = {target_line:.3f}")
            fig.update_layout(
                title=f"Live legs (target {sig.remaining_winners} of {sig.live_legs})",
                height=360, margin=dict(l=10, r=10, t=40, b=120),
                xaxis_tickangle=-45, showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # --- Edge comparison: mid vs ask ---
            edge_fig = go.Figure()
            edge_fig.add_trace(go.Bar(
                x=["Mid-side", "Ask-side (est.)"],
                y=[sig.tradable_edge_pct, sig.ask_side_edge_pct],
                marker_color=["#4CAF50", "#FF9800"],
                text=[f"{sig.tradable_edge_pct:.2f}%", f"{sig.ask_side_edge_pct:.2f}%"],
                textposition="outside",
            ))
            edge_fig.add_hline(y=0, line_color="red", line_dash="dot")
            edge_fig.update_layout(
                title="Edge: theoretical vs executable",
                height=250, margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(edge_fig, use_container_width=True)

with tab2:
    st.subheader("Intra-market YES + NO ≠ $1.00")
    st.caption(
        "For any binary market, YES + NO must equal $1.00. Deviations = instant edge. "
        "Confirmed by IMDEA paper (arxiv 2508.03474) as one of two dominant Polymarket arb forms."
    )
    intras = compute_intra_market()
    if not intras:
        st.info("No intra-market signals above threshold.")
    else:
        import pandas as _pd
        df = _pd.DataFrame([
            {
                "Question": s.question[:80],
                "YES": round(s.yes_price, 4),
                "NO": round(s.no_price, 4),
                "Sum": round(s.sum_yn, 4),
                "Net edge %": round(s.net_edge_pct, 2),
                "Direction": s.direction,
                "24h vol": f"${s.volume_24h:,.0f}",
                "Link": f"https://polymarket.com/market/{s.slug}",
            }
            for s in intras
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Link": st.column_config.LinkColumn("Open")},
            hide_index=True,
        )

        st.subheader("Signal detail")
        i_pick = st.selectbox(
            "Inspect an intra-market signal",
            options=list(range(len(intras))),
            format_func=lambda i: f"{intras[i].question[:60]}  ({intras[i].net_edge_pct:.2f}%)",
            key="intra_pick",
        )
        i_sig = intras[i_pick]
        with st.container(border=True):
            st.markdown("### ⚡ How to approach this")
            for step in intra_playbook(i_sig, bankroll_usd=float(bankroll)):
                st.markdown(step)

with tab3:
    st.subheader("Mean-reversion candidates")
    st.caption(
        "Academic finding (2024 election paper): 58% of Polymarket national markets show "
        "NEGATIVE serial correlation — sharp moves get reversed. We flag markets moving "
        "≥5pp with z-score ≥ 2 over 24h. Fade the move."
    )
    revs = compute_reversion()
    if not revs:
        st.info(
            "No reversion candidates yet. This detector needs price history — "
            "the scanner must have been running for at least a few hours to build samples."
        )
    else:
        import pandas as _pd
        df = _pd.DataFrame([
            {
                "Question": s.question[:80],
                "Current": round(s.current_price, 3),
                "24h ago": round(s.recent_price, 3),
                "Move pp": round(s.move_pct, 2),
                "Z-score": round(s.z_score, 2),
                "Action": s.direction,
                "Samples": s.n_samples,
                "Link": f"https://polymarket.com/market/{s.slug}",
            }
            for s in revs
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Link": st.column_config.LinkColumn("Open")},
            hide_index=True,
        )

with tab4:
    st.subheader("Cross-market correlation mispricing")
    st.caption(
        "Detects **logical probability violations** across related markets on the same entity. "
        "If 'Team Red wins League' is priced at 0.30 but 'Team Red wins any trophy' is priced at 0.25, "
        "that's an impossible pricing — arbitrage exists regardless of outcome. "
        "Three constraints checked: **subset** (A⊆B ⇒ P(A)≤P(B)), **union lower bound** "
        "(P(A∪B)≥max), **union upper bound / Bonferroni** (P(A∪B)≤ΣP)."
    )
    corr_gap = st.slider("Min violation gap (pp)", 0.5, 10.0, 2.0, 0.5, key="corr_gap")
    corrs = compute_correlation(corr_gap)
    if not corrs:
        st.info(
            "No correlation violations above threshold. This detector is conservative by design — "
            "it only fires on umbrella↔specific pairs with entity extraction confidence ≥ 90%. "
            "Try lowering the gap slider, or wait for a volatile event day."
        )
    else:
        kind_labels = {
            "subset": "Subset",
            "union_lower": "Union ≥ max",
            "union_upper": "Union ≤ Σ",
        }
        import pandas as _pd
        df = _pd.DataFrame([
            {
                "Kind": kind_labels.get(s.kind, s.kind),
                "Entity": s.entity,
                "Primary market": s.primary_market.question[:60],
                "P primary": round(s.p_primary, 3),
                "P support": round(s.p_supporting_agg, 3),
                "Gap pp": round(s.raw_gap_pct, 2),
                "Net edge %": round(s.net_edge_pct, 2),
                "Action": s.direction,
                "Link": f"https://polymarket.com/market/{s.primary_market.slug}",
            }
            for s in corrs
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={"Link": st.column_config.LinkColumn("Open primary")},
            hide_index=True,
        )

        st.subheader("Violation detail")
        picked = st.selectbox(
            "Inspect a correlation signal",
            options=list(range(len(corrs))),
            format_func=lambda i: (
                f"[{kind_labels.get(corrs[i].kind, corrs[i].kind)}] "
                f"{corrs[i].entity} — {corrs[i].raw_gap_pct:.2f}pp gap"
            ),
        )
        sig = corrs[picked]
        with st.container(border=True):
            st.markdown(f"**Entity:** `{sig.entity}`  ·  **Kind:** {kind_labels.get(sig.kind, sig.kind)}")
            st.markdown(f"**Primary market** (YES = {sig.p_primary:.3f}):  {sig.primary_market.question}")
            st.markdown("**Supporting markets:**")
            for m in sig.supporting_markets:
                p = m.yes_price if m.yes_price is not None else float("nan")
                st.write(f"  • {m.question}  → YES = {p:.3f}")
            st.markdown(f"**Rationale:** {sig.rationale}")
            st.markdown(f"**Action:** `{sig.direction}`")
            st.markdown(f"**Net edge** (after 0.6% friction): **{sig.net_edge_pct:.2f}%**")
            if sig.notes:
                st.markdown("**Notes:**")
                for n in sig.notes:
                    st.caption(n)

            st.markdown("---")
            st.markdown("### 🧩 How to approach this")
            for step in corr_playbook(sig, bankroll_usd=float(bankroll)):
                st.markdown(step)

with tab5:
    st.subheader("Prediction markets ↔ FRED macro data")
    pairs = []
    for e in events:
        if not e.markets:
            continue
        # For event-level probability, prefer the top-volume market's YES price.
        top = max(e.markets, key=lambda m: m.volume_24h)
        if top.yes_price is not None:
            pairs.append((e.title, top.yes_price))
    macro_signals = build_macro_signals(pairs)
    if not macro_signals:
        st.info(
            "No macro-tagged markets found right now. The overlay recognizes Fed rate decisions, "
            "recession odds, bond-yield markets, unemployment. Add more keywords in `src/macro.py`."
        )
    else:
        for ms in macro_signals:
            with st.container(border=True):
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.markdown(f"**{ms.market_title}**")
                    st.write(f"Polymarket implied probability: **{ms.implied_probability * 100:.1f}%**")
                    st.caption(ms.interpretation)
                with c2:
                    st.metric(ms.fred_label, f"{ms.fred_latest:.2f}" if ms.fred_latest is not None else "—")
                    st.caption(f"FRED: `{ms.fred_series}`")

with tab6:
    st.subheader("All active events (sorted by 24h volume)")
    rows = [
        {
            "Event": e.title,
            "Markets": len(e.markets),
            "24h volume": f"${e.volume_24h:,.0f}",
            "Is basket": "✅" if e.is_basket else "—",
            "Link": f"https://polymarket.com/event/{e.slug}",
        }
        for e in sorted(events, key=lambda e: e.volume_24h, reverse=True)[:200]
    ]
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        column_config={"Link": st.column_config.LinkColumn()},
        hide_index=True,
    )

with tab7:
    st.subheader("🧮 Surebet Calculator")
    st.caption(
        "Oddspedia-style arbitrage calculator. Enter decimal odds from different bookmakers "
        "for each outcome of the same event. If Σ(1/odds) < 1, a risk-free profit exists — "
        "the calculator splits your stake so payout is identical regardless of outcome."
    )

    col_cfg, col_total = st.columns([1, 1])
    with col_cfg:
        market_type = st.radio(
            "Market type",
            options=["2-way (e.g. Tennis, Moneyline)", "3-way (e.g. Football 1X2)"],
            horizontal=True,
            key="sb_market_type",
        )
        n_outcomes = 2 if market_type.startswith("2") else 3
    with col_total:
        total_stake = st.number_input(
            "Total stake ($)",
            min_value=1.0, max_value=1_000_000.0, value=100.0, step=10.0,
            key="sb_total_stake",
            help="The total amount you want to wager across all outcomes combined.",
        )
        rounding = st.selectbox(
            "Round stakes to",
            options=["Exact (2 decimals)", "Whole dollars"],
            index=0,
            key="sb_rounding",
        )

    # ----- odds input -----
    default_labels_2 = ["Home", "Away"]
    default_labels_3 = ["Home", "Draw", "Away"]
    default_odds_2 = [2.10, 2.05]
    default_odds_3 = [2.80, 3.60, 3.10]
    default_labels = default_labels_2 if n_outcomes == 2 else default_labels_3
    default_odds = default_odds_2 if n_outcomes == 2 else default_odds_3

    st.markdown("**Outcomes & odds**")
    cols = st.columns(n_outcomes)
    outcomes: list[dict] = []
    for i, col in enumerate(cols):
        with col:
            label = st.text_input(
                f"Outcome {i + 1} label",
                value=default_labels[i],
                key=f"sb_label_{n_outcomes}_{i}",
            )
            book = st.text_input(
                "Bookmaker (optional)",
                value="",
                key=f"sb_book_{n_outcomes}_{i}",
                placeholder="e.g. Pinnacle",
            )
            odds = st.number_input(
                "Decimal odds",
                min_value=1.01, max_value=1000.0,
                value=float(default_odds[i]), step=0.01, format="%.2f",
                key=f"sb_odds_{n_outcomes}_{i}",
            )
            outcomes.append({"label": label or f"Outcome {i + 1}", "book": book, "odds": float(odds)})

    # ----- core math -----
    # S = Σ(1/odds). Arb iff S < 1.
    # stake_i = total × (1/odds_i) / S  →  payout_i = stake_i × odds_i = total / S  (identical for all i)
    # profit = total/S − total ;  arb% = (1/S − 1) × 100
    inv_odds = [1.0 / o["odds"] for o in outcomes]
    S = sum(inv_odds)
    is_arb = S < 1.0
    arb_pct = (1.0 / S - 1.0) * 100.0  # negative when no arb

    # per-leg exact stakes (always computed from S, even when no arb — shows the equal-payout split)
    raw_stakes = [total_stake * iv / S for iv in inv_odds]
    if rounding == "Whole dollars":
        display_stakes = [round(s) for s in raw_stakes]
    else:
        display_stakes = [round(s, 2) for s in raw_stakes]

    # per-leg payout and net profit (using raw, unrounded stakes for integrity)
    guaranteed_payout = total_stake / S  # same for every outcome
    guaranteed_profit = guaranteed_payout - total_stake

    # ----- result banner -----
    if is_arb:
        st.success(
            f"✅ **SUREBET** — arbitrage of **{arb_pct:.2f}%**. "
            f"Guaranteed profit **${guaranteed_profit:,.2f}** on ${total_stake:,.2f} staked."
        )
    else:
        deficit_pct = (S - 1.0) * 100.0
        st.error(
            f"❌ No arb — book overround is **+{deficit_pct:.2f}%** (Σ 1/odds = {S:.4f}). "
            f"You would lose **${-guaranteed_profit:,.2f}** in the worst-equal split."
        )

    # ----- KPI strip -----
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Σ (1/odds)", f"{S:.4f}", help="<1.0 means arbitrage exists.")
    m2.metric("Arb %", f"{arb_pct:+.2f}%")
    m3.metric("Guaranteed payout", f"${guaranteed_payout:,.2f}")
    m4.metric("Net profit", f"${guaranteed_profit:+,.2f}")

    # ----- per-leg table -----
    table_rows = []
    for o, iv, stake in zip(outcomes, inv_odds, display_stakes):
        payout = stake * o["odds"]
        table_rows.append({
            "Outcome": o["label"],
            "Bookmaker": o["book"] or "—",
            "Decimal odds": f"{o['odds']:.2f}",
            "Implied prob": f"{iv * 100:.2f}%",
            "Stake ($)": f"{stake:,.2f}",
            "Stake %": f"{(stake / total_stake) * 100:.1f}%",
            "Payout if wins ($)": f"{payout:,.2f}",
            "Profit if wins ($)": f"{payout - total_stake:+,.2f}",
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with st.expander("How the math works"):
        st.markdown(
            """
**Decimal odds → implied probability:** `p_i = 1 / odds_i`

**Arbitrage condition:** `S = Σ p_i  <  1`

**Stake split (equal payout regardless of outcome):**
`stake_i = total × p_i / S`   →   every `stake_i × odds_i = total / S`

**Guaranteed profit:** `total × (1/S − 1)`

**Why it works:** bookmakers price each outcome with a margin (overround), so
`Σ p_i > 1` normally. When two or more books disagree enough that `Σ p_i < 1`,
you can cover every outcome for less than the payout — locking in profit.
            """
        )

    st.caption(
        "⚠ Real-world frictions: commissions/fees, limits on winning accounts, "
        "stale odds, partial fills. Always confirm odds at placement time."
    )

st.divider()
st.caption(
    "⚠ All 'arbitrage' has risks: execution slippage, resolution ambiguity (UMA disputes on Polymarket), "
    "capital lock-up until resolution, platform/regulatory risk. This tool detects structural mispricings — "
    "it does not guarantee profits. Verify every signal manually before risking capital."
)
