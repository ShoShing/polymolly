# 📡 Polymarket Radar

> Real-time arbitrage detection dashboard for [Polymarket](https://polymarket.com). Six independent strategies — from risk-free stat-arb triples to macro overlays against live FRED data — all in one Streamlit dashboard.

---

## What this actually is

This tool **surfaces structural mispricings** in prediction markets. It won't place trades for you and it doesn't guarantee profits. What it does: automates the math that a smart trader would do by hand, every 60 seconds, across all active Polymarket events.

The research behind it: the IMDEA paper (*arxiv 2508.03474*) documented **$40M in arbitrage profits** extracted from Polymarket between April 2024–April 2025. 73% was captured by sub-100ms bots. Your edge is different — patience, niche markets, and slower-resolving signals the HFT crowd ignores.

---

## Six detection strategies

| Tab | Strategy | Core idea |
|-----|----------|-----------|
| ⚡ **Stat-arb** | Risk-free triples | Inclusion-exclusion violations across 3 related markets (A, B, A∪B). Genuine risk-free arb — rarest, highest priority |
| 🎯 **Basket arb** | Multi-winner baskets | `Σ YES ≠ T` (expected winners). Self-calibrating target inference + ask-side executable cost |
| ⚡ **Intra-market** | YES + NO ≠ $1.00 | Binary market identity violation. Fastest to execute, fastest to disappear |
| 📉 **Mean reversion** | Serial correlation | 58% of Polymarket national markets show negative serial correlation. Fades ≥5pp moves with z-score ≥ 2 |
| 🧩 **Correlation arb** | Logical violations | Subset (`A⊆B → P(A)≤P(B)`), union lower-bound, and Bonferroni upper-bound violations across related markets |
| 📈 **Macro overlay** | FRED integration | Maps active prediction markets to live Fed/macro indicators (rates, unemployment, recession odds) |

Plus a standalone **🧮 Surebet calculator** — input decimal odds from any two bookmakers, get the exact risk-free stake split instantly.

---

## Features

- **Half-Kelly position sizing** — calibrated to your bankroll, per signal
- **Limit-price ladder** — aggressive / balanced / patient execution rungs for basket arb
- **Worst-case loss analysis** — models what happens if a locked-winner leg surprise-flips
- **Hurdle-rate filter** — rejects signals that earn less than T-bills on an annualized basis
- **Telegram alerts** via background scanner (`run_scanner.py`)
- **Price history** in SQLite for the mean-reversion detector
- **Auto-refresh every 60s** with manual override

---

## Tech stack

- **Dashboard** — [Streamlit](https://streamlit.io) + [Plotly](https://plotly.com)
- **Data** — Polymarket Gamma API (no API key required), [FRED API](https://fred.stlouisfed.org)
- **Alerts** — [python-telegram-bot](https://python-telegram-bot.org)
- **Core** — pandas, pydantic, httpx, rapidfuzz, APScheduler

---

## Setup

### Prerequisites

- Python **3.10 – 3.13** (3.12 recommended)
- Optional: free [FRED API key](https://fred.stlouisfed.org/docs/api/api_key.html)
- Optional: Telegram bot for alerts

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/arbtrader.git
cd arbtrader
```

### 2. Bootstrap (one command)

Creates the virtualenv, installs all dependencies, and copies `.env.example` → `.env`.

```bash
bash setup.sh
```

### 3. Configure `.env`

```env
# Macro overlay (free key from fred.stlouisfed.org)
FRED_API_KEY=your_key_here

# Telegram alerts
TELEGRAM_BOT_TOKEN=your_bot_token   # from @BotFather
TELEGRAM_CHAT_ID=your_chat_id       # from @userinfobot

# Alert scanner tuning
MIN_SPREAD_PCT=3.0
POLL_INTERVAL_SECONDS=60
MIN_VOLUME_USD=5000

# Optional — CLOB execution (leave blank for read-only mode)
POLYMARKET_CLOB_KEY=
POLYMARKET_CLOB_SECRET=

# Optional — Kalshi (stubbed; fill when you have US KYC)
KALSHI_EMAIL=
KALSHI_PASSWORD=
```

**Getting Telegram credentials:**
1. Message [@BotFather](https://t.me/BotFather) → `/newbot` → copy the token
2. Message [@userinfobot](https://t.me/userinfobot) → copy your numeric chat ID

---

## Running

### Dashboard

```bash
source .venv/bin/activate
streamlit run app.py
```

Opens at `http://localhost:8501`.

### Background alert scanner *(optional, separate terminal)*

```bash
source .venv/bin/activate
python run_scanner.py
```

Polls Polymarket on the interval set in `.env` and sends Telegram messages when spread thresholds are breached.

---

## Project structure

```
arbtrader/
├── app.py                    # Streamlit dashboard (8 tabs)
├── run_scanner.py            # Background alert loop
├── setup.sh                  # One-command bootstrap
├── requirements.txt          # Python dependencies
├── .env.example              # Config template — copy to .env
├── data/
│   └── radar.db              # SQLite — price history for mean reversion
├── tests/
│   └── test_basket_epl.py    # Unit tests for basket arb
└── src/
    ├── config.py             # .env loader
    ├── polymarket_client.py  # Gamma API client + data models
    ├── basket_arb.py         # Multi-winner basket detector
    ├── stat_arb_detector.py  # Risk-free triple scanner
    ├── intra_market_arb.py   # YES + NO ≠ $1.00 detector
    ├── mean_reversion.py     # Z-score reversion scanner + price store
    ├── correlation_arb.py    # Cross-market logical violation detector
    ├── macro.py              # FRED macro overlay
    ├── matcher.py            # Entity extraction + fuzzy matching
    ├── sizing.py             # Half-Kelly position sizing + hurdle filter
    ├── alerter.py            # Telegram alert dispatcher
    └── kalshi_client.py      # Kalshi stub (US KYC required to activate)
```

---

## How the math works

### Stat-arb (risk-free)
For any two events A and B, inclusion-exclusion requires:
```
P(A) + P(B) ≥ P(A∪B)    and    P(A∪B) ≥ max(P(A), P(B))
```
When Polymarket violates these, buying the right portfolio pays ≥ $1 in **every** outcome for < $1 cost. All legs must fill atomically.

### Basket arb
A basket with T expected winners requires `Σ YES = T`. The scanner infers T from prices themselves (`round(Σ YES)`), classifies legs as locked-winner / locked-eliminated / live, then computes executable ask-side edge after spread and friction. A limit-price ladder gives you three execution rungs.

### Hurdle-rate filter
```
annualized_return = net_edge_pct × (365 / days_to_resolution)
hurdle = T-bill rate (~4.5%) + risk premium (3%) = 7.5%
```
Signals below the hurdle are rejected — a 2% edge over 6 months = 4% APR = worse than holding cash.

---

## What this tool does NOT do

- **Place trades** — read-only by design. You execute manually.
- **Guarantee profits** — execution slippage, UMA resolution disputes, and capital lock-up are real.
- **Run an HFT strategy** — the sub-100ms arb windows require co-located infrastructure. This tool targets slower-resolving signals where patience is the edge.

---

## Research citations

- **"Unravelling the Probabilistic Forest"** — IMDEA Networks, [arxiv 2508.03474](https://arxiv.org/abs/2508.03474). Documents $40M in arb from Polymarket Apr 2024–Apr 2025.
- **"Prediction Markets? The Accuracy and Efficiency of $2.4 Billion in the 2024 Presidential Election"** — [SocArXiv d5yx2](https://ideas.repec.org/p/osf/socarx/d5yx2_v1.html). Source of the 58% negative serial correlation finding.
- Polymarket [CLOB API docs](https://docs.polymarket.com/developers/CLOB/introduction).

---

## License

MIT
