# The Terminal — Algo Trading Bot for Indian F&O

Single-operator trend-following bot that backtests, validates, and trades
index options (NIFTY / BANKNIFTY / SENSEX) and MCX commodities through the
Groww Trading API. Ships as a single NiceGUI desktop dashboard plus a
headless live runner.

Built for retail capital (~₹1,00,000) with hard-coded risk gates,
realistic Indian-broker cost accounting, and a confidence gate that
refuses to deploy under-edge strategies.

## Risk envelope (defaults — change in `.env`, don't relax these without thinking)

- Capital: ₹1,00,000
- Max daily loss: ₹5,000 — auto-halts new entries when hit
- Max concurrent positions: 1
- Max trades / day: configurable (0 = off)
- Max consecutive losses: configurable (0 = off; halts after the streak)
- EOD square-off: 15:15 IST — never carry overnight
- Event-day block: skips entries on RBI MPC / Budget / FOMC days

## Quick start

```bash
cd "E:/grow algo"
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt

cp .env.example .env
# Fill in: GROWW_API_KEY + GROWW_TOTP_SECRET (or GROWW_ACCESS_TOKEN),
#          ANTHROPIC_API_KEY (for AI features),
#          TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID (optional alerts)
```

Then pick one entry point:

```bash
# A) Dashboard — recommended for tuning, backtesting, plugin authoring
python terminal.py
# opens http://localhost:8899

# B) Live runner — paper-trades while DRY_RUN=true (default)
python main.py --symbol NIFTY --kind ema_cross
# flip DRY_RUN=false in .env to send real orders

# C) CLI backtest (one shot, prints stats)
python backtest.py --symbol NIFTY --from 2026-01-01 --to 2026-04-30 \
    --interval 5 --kind ema_cross --lot 75
```

## What you get in the dashboard

| Tab | Purpose |
|---|---|
| **Setup** | Pick symbol, date window, strategies, params; run backtest |
| **Backtest** | KPIs, confidence gate, real-cost breakdown, regime / vol / asymmetric-shock conditional P&L, drawdown detective (AI), trades table, trade forensics (AI) |
| **Charts** | Signals on candlesticks, equity curve, drawdown |
| **Builder** | Python plugin editor with AI co-pilot for new strategies |
| **Deploy** | Confidence stability check, walk-forward validation, AI strategy battle |
| **AI Co-Pilot** | Free-form Claude chat with full strategy + market context |

## Project layout

| File | Purpose |
|---|---|
| `terminal.py` | NiceGUI dashboard (single binary, all tabs) |
| `main.py` | Live runner — polls bars, reconciles broker state, EOD exit |
| `executor.py` | Order placement + risk gates (daily cap, streak halt, trade cap) |
| `backtest.py` | Backtest engine (CE/PE option synth via BS pricing, real costs) |
| `strategy.py` | Signal generation across 9 built-in strategies + plugin loader |
| `indicators.py` | EMA, RSI, MACD, Bollinger, Supertrend, ADX, VWAP, Donchian |
| `metrics.py` | Performance stats (Sharpe, Sortino, drawdown, profit factor, ...) |
| `costs.py` | Indian charge schedule — brokerage, STT, stamp, exchange, SEBI, GST |
| `confidence.py` | Composite 0-100 confidence score + 5-component gate |
| `walkforward.py` | Rolling IS/OOS validation against parameter overfitting |
| `strategy_battle.py` | 3 deterministic temperaments (Aggressive / Balanced / Stable) |
| `regime.py` | HMM regime classification (bull_trend / bear_trend / chop / stress) |
| `volatility.py` | Realized vol + percentile bucketing |
| `events.py` | Indian event calendar (RBI MPC, Budget, FOMC) |
| `notify.py` | Telegram bot notifications (entry / exit / halt / errors) |
| `deploy.py` | Kill-switch flag file + deployment helpers |
| `ai_assistant.py` | Claude API wrapper — chat, drawdown diagnosis, strategy gen |
| `auth.py` | Groww auth — cascading fallback (token → TOTP → key+secret) |
| `data.py` | Historical candles, LTP, option chain, ATM picker |
| `config.py` | `.env` loader; exposes `cfg` singleton |
| `custom_strategies/` | User-written strategy plugins (auto-discovered) |

## Caveats

- **Backtest realism** — Groww's historical API exposes underlying OHLC but
  not deep option premium history. The backtest reprices options with a
  fixed IV via Black-Scholes, which underestimates real slippage and IV
  crush. Treat backtest P&L as an *upper bound*.
- **Lot sizes change** — NSE revises NIFTY/BANKNIFTY lot sizes periodically.
  Set the live runner's `--lot-size` to whatever's current.
- **Expiry handling** — `main.py` picks the nearest weekly Thursday. Around
  expiry day you'll want to roll manually; auto-roll isn't built yet.
- **Confidence gate is not a green light** — it filters out clearly-broken
  strategies (low Sharpe, high DD, tiny sample). It does *not* prove edge
  will persist live. Walk-forward + paper-trade for at least a week before
  flipping `DRY_RUN=false`.

## Full reference

See [`DOCS.md`](DOCS.md) for the complete architecture, every module's API,
each dashboard tab in detail, plugin authoring, the live runner state
machine, and troubleshooting.

For writing your own strategies see [`custom_strategies/README.md`](custom_strategies/README.md).
