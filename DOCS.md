# The Terminal — Full Documentation

This is the canonical reference. The [README](README.md) is the quick start.

- [1. Overview & architecture](#1-overview--architecture)
- [2. Setup](#2-setup)
- [3. Dashboard tabs](#3-dashboard-tabs)
- [4. Module reference](#4-module-reference)
- [5. Trading features (live)](#5-trading-features-live)
- [6. Risk gates](#6-risk-gates)
- [7. Cost modeling (Indian F&O)](#7-cost-modeling-indian-fo)
- [8. Confidence gate](#8-confidence-gate)
- [9. Walk-forward validation](#9-walk-forward-validation)
- [10. Strategy battle](#10-strategy-battle)
- [11. AI features](#11-ai-features)
- [12. Notifications (Telegram)](#12-notifications-telegram)
- [13. Plugin authoring (custom strategies)](#13-plugin-authoring-custom-strategies)
- [14. Live runner](#14-live-runner)
- [15. Troubleshooting](#15-troubleshooting)
- [16. Glossary](#16-glossary)

---

## 1. Overview & architecture

### What this is

A single-operator algo trading stack for Indian F&O. It runs three roles:

1. **Research** — backtest a strategy across a date window, see real-cost
   P&L, regime-conditional behavior, walk-forward validity, and a 0-100
   confidence gate.
2. **Authoring** — write strategies as Python plugins; the AI co-pilot
   generates them for you from plain-English briefs.
3. **Execution** — `main.py` polls Groww at the bar interval, reconciles
   broker position to the desired signal, enforces daily-loss caps,
   streak halts, EOD square-off, and event-day blocks. Sends Telegram
   notifications on every entry / exit / error / halt.

All three share the *same* `strategy.generate_signals()` and
`backtest.run_backtest()` code paths so research and live behavior cannot
diverge silently.

### Data flow

```
.env (config.py) ──┐
                   ▼
   ┌── auth.py (Groww client) ──── data.py (OHLCV, LTP, option chain)
   │                                       │
   │                                       ▼
   │            ┌── indicators.py ──> strategy.py ──> signals (+1 / -1 / 0)
   │            │                          │
   │            │                          ▼
   │            │      backtest.py ──> trade ledger + equity curve
   │            │                          │
   │            ▼                          ▼
   │  costs.py (Indian charges)     metrics.py (Sharpe, DD, ...)
   │                                       │
   │                                       ▼
   │                            confidence.py (0-100 gate)
   │                                       │
   │                                       ▼
   │  walkforward.py ── strategy_battle.py ── regime.py ── volatility.py
   │  (validate)        (3 temperaments)     (HMM)         (RV bucket)
   │
   ├──► terminal.py (NiceGUI dashboard, all tabs)
   │
   └──► main.py (live runner) ── executor.py (order + risk) ── notify.py
```

### Process model

- **`terminal.py`** runs a NiceGUI server on port 8899. One process, one
  connected browser tab. State (current backtest df, run results) lives in
  module-level `S` (`AppState`) — *not* per-session, so don't connect from
  two browsers at once.
- **`main.py`** is a polling loop: every bar interval it fetches a rolling
  OHLCV window, computes signals, reconciles position, sleeps until the
  next bar close. Communicates with the dashboard via `cache/live_state.json`
  (the dashboard's "Today" header reads this file).
- **`deploy.py`** owns the kill-switch flag file. `touch state/kill_switch.flag`
  → next iteration of `main.py` closes any open position and exits.

---

## 2. Setup

### Prerequisites

- Python 3.11+ (the codebase uses `X | Y` union syntax)
- Active Groww trading account with API access enabled in Groww Cloud
- (Optional) Anthropic API key for AI features
- (Optional) Telegram bot token for notifications

### Install

```bash
cd "E:/grow algo"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### `.env` keys

Copy `.env.example` → `.env` and fill in:

| Key | What | Required for |
|---|---|---|
| `GROWW_API_KEY` | API key from Groww Cloud | All (live + dashboard data fetch) |
| `GROWW_TOTP_SECRET` | TOTP secret (preferred — no daily logins) | Auth path B |
| `GROWW_API_SECRET` | API secret | Auth path C |
| `GROWW_ACCESS_TOKEN` | Pre-generated access token | Auth path A (expires) |
| `ANTHROPIC_API_KEY` | Claude API key | AI co-pilot, drawdown detective, trade forensics, plugin generator |
| `ANTHROPIC_MODEL` | Default `claude-sonnet-4-6` | AI |
| `TELEGRAM_BOT_TOKEN` | From `@BotFather` | Notifications |
| `TELEGRAM_CHAT_ID` | Your chat ID | Notifications |
| `TRADING_CAPITAL` | Default `100000` | Risk gates |
| `MAX_DAILY_LOSS` | Default `5000` | Daily kill switch |
| `MAX_CONCURRENT_POSITIONS` | Default `1` | Risk gates |
| `MAX_TRADES_PER_DAY` | `0` = unlimited | Risk gates |
| `MAX_CONSECUTIVE_LOSSES` | `0` = off | Streak halt |
| `UNDERLYING` | Default `NIFTY` | Live runner default |
| `EXCHANGE` | Default `NSE` | Live runner default |
| `TIMEFRAME_MIN` | Default `5` | Bar interval |
| `EMA_FAST` / `EMA_SLOW` | Defaults `9` / `21` | EMA crossover |
| `PREMIUM_STOP_LOSS_PCT` | Default `30` | Per-trade SL |
| `TRAIL_TARGET_PCT` | Default `20` | Trail config |
| `DRY_RUN` | Default `true` | Live runner safety |

### Groww auth — the cascading fallback

`auth.py` tries three paths in order, falling through on each failure:

1. **`GROWW_ACCESS_TOKEN`** — if set, use it directly. Probed via
   `get_user_profile()`. Expires every ~24 hours; not great for a bot.
2. **`GROWW_TOTP_SECRET`** — generates a fresh access token from API key +
   TOTP code. Recommended — no daily logins.
3. **`GROWW_API_SECRET`** — falls back to API key + secret if TOTP fails.

The first probe that succeeds wins. Failures log a warning but never raise.

### First run sanity check

```bash
python -c "from auth import get_client; g = get_client(); print(g.get_user_profile())"
```

Should print your Groww account profile dict.

---

## 3. Dashboard tabs

Run with `python terminal.py` and open `http://localhost:8899`.

The shell has a left rail (logo + dashboard list, theme toggle) and a tab
strip with five tabs.

### 3.1 Setup tab

The control panel. Single-column terminal-style layout with bracketed
input values, green italic subheads, a status pill, and a gradient Run
button.

Sections (top to bottom):

- **Preset strip** — load / save snapshots of the full config
- **Symbol + exchange + asset class** (index / commodity)
- **Date window** — start, end, interval (1, 3, 5, 15, 30 minutes)
- **Capital + per-trade risk + max position size + premium SL%**
- **Strategy multi-select** — pick 1+ strategies; each runs a backtest
- **Strategy params** — sliders auto-rendered for the picked strategies
  (works for built-ins + plugins)
- **Universal filters** — ADX gate, vol filter, regime filter
- **Risk discipline** — max trades / day, streak halt count
- **Real costs toggle** + exchange schedule (NSE / BSE / MCX)
- **Three-KPI preview tile** (latest backtest snapshot)
- **Run backtest** — gradient button, ⌘↵ shortcut

Inputs persist to `S` (AppState). Re-running the backtest replaces all
downstream state.

### 3.2 Backtest tab

Read-only results panel. Rendered after a successful backtest run.

- **KPI quad** — Net P&L · Win Rate · Sharpe / Sortino · Max Drawdown.
  Each cell shows the headline number plus a colored sub-pill (CAGR%,
  W/L count, profit factor, DD% of capital).
- **Confidence strip** — `74/100  GATE OPEN  DEPLOYABLE — sound strategy`
  with 5 component dots (Sharpe ratio, Max drawdown, Profit factor, Win
  rate, Sample size). Full breakdown lives in the Deploy tab.
- **Cost reality check** — itemized Indian charges (brokerage, STT/CTT,
  stamp duty, exchange fee, SEBI fee, GST) across all trades. Shows
  gross P&L, net after costs, cost % of gross, avg cost / trade, total
  turnover. Plain-English verdict at the bottom.
- **Equity + Drawdown chart** — two-row Plotly subplot, shared x-axis,
  range selector pills (1W / 1M / 3M / ALL), spike crosshairs, themed
  modebar.
- **Regime-conditional P&L** — table of trades / win% / total / avg /
  share bar per regime (bull_trend, bear_trend, chop, stress). Verdict
  callout calls out concentration: "100% of P&L from one regime → add
  a regime filter or kill outside this regime."
- **Vol-conditional P&L** — same shape, bucketed by realized-vol
  percentile (Low <25, Mid-low 25-50, Mid-high 50-75, High 75+).
- **Asymmetric shock test** — splits trades by previous-bar return sign.
  Imbalance >75% in either direction = hidden long-beta or contrarian
  bias, not real alpha.
- **Drawdown Detective (AI)** — auto-detects the top 3 drawdowns. Each
  row has a [Diagnose] button → calls Claude with the trades inside
  the drawdown window + market context + available signal columns.
  Claude returns a root cause + 2-4 candidate filter rules
  (`pandas.DataFrame.eval` strings). Each filter has a [Test] button
  that re-runs the backtest with `signal_filter` set and shows a
  side-by-side KPI delta.
- **Trades table** — sortable, paginated (25/page), 500-row cap. Stats
  line above shows total / wins · avg / losses · avg / Best R / Worst R.
  PNL and R columns are color-coded (green for positive, red for
  negative) via Quasar `body-cell-pnl` slot.
- **Trade Forensics (AI)** — pick any trade from the dropdown → Claude
  narrates: what the strategy was likely seeing, how the market moved,
  why it exited, and one learning takeaway.

### 3.3 Charts tab

- **Signals on candlestick** — OHLC with strategy overlays (EMA fast/slow,
  Supertrend channel, Bollinger bands, ...) and entry markers. Vrects mark
  trade-hold periods (batched in `update_layout(shapes=...)` to avoid the
  O(n²) `add_vrect` connection-drop bug fixed earlier).
- **Equity & drawdown** — same as the backtest tab's chart.

### 3.4 Builder tab

Strategy plugin editor. Two-pane layout:

- **Left**: file picker (lists `custom_strategies/*.py`) + Monaco-style
  code editor with Python syntax highlighting + run-and-test button.
- **Right**: AI co-pilot chat. Brief Claude in plain English ("write me
  a momentum strategy that gates on ADX > 25") and it generates a full
  plugin file using the registered indicator library + `PARAMS` /
  `register()` / signal function shape.

Plugins are auto-discovered on terminal start via
`custom_strategies/__init__.py:load_all()`. New plugins appear in the
Setup tab's strategy multi-select on the next backtest run.

### 3.5 Deploy tab

Pre-flight checks before flipping `DRY_RUN=false`.

- **Confidence breakdown** — full table of all 5 components (current
  value, threshold, weight, pass/fail).
- **Stability check** — runs `confidence.compute_stability()` which
  perturbs each strategy param ±20% in a small grid and reports the
  Sharpe / win-rate variance. High variance = overfit, will not survive
  live.
- **Walk-forward** — rolling IS/OOS validation. Each window: optimize
  one param on the in-sample slice, test on the out-of-sample slice. The
  aggregate OOS Sharpe and consistency are the deployment signal.
- **Strategy battle** — runs the same data through 3 deterministic
  temperament presets (Aggressive / Balanced / Stable) and ranks them by
  composite score (Sharpe + drawdown penalty + PF bonus). The winner is
  the default deploy candidate.

### 3.6 AI Co-Pilot tab

Free-form Claude chat. Every message is sent with a system prompt that
includes:

- Current backtest snapshot (strategy, trades, win rate, Sharpe, P&L, DD)
- Market snapshot (spot, last 5 bars)
- User profile (capital, daily loss cap, intraday F&O mandate)

So you can ask "why is my Sharpe low?" or "would a vol filter help?" and
it answers in context.

---

## 4. Module reference

### `config.py`

Loads `.env` via `python-dotenv` (with `override=True` so `.env` wins over
shell env). Exposes a frozen `cfg: Config` dataclass singleton.

```python
from config import cfg
cfg.capital              # float — ₹100,000
cfg.dry_run              # bool — true means log-only
cfg.anthropic_api_key    # str  — empty if not set
cfg.cache_dir            # Path — ./data_cache (auto-created)
```

### `auth.py`

```python
from auth import get_client
g = get_client()   # cached groww.Groww instance
profile = g.get_user_profile()
```

Cascading fallback: access token → TOTP → API secret. Each path is probed
with `get_user_profile()`; the first that returns a dict wins.

### `data.py`

Pure I/O wrappers around the Groww SDK.

```python
fetch_candles(g, symbol, start, end, interval_min, exchange) -> DataFrame
get_ltp(g, instrument_keys, segment) -> dict
get_option_chain(g, underlying, expiry, exchange) -> dict
find_atm_contract(chain, side="CE"|"PE") -> dict
```

The DataFrame is timestamp-indexed with columns `open, high, low, close, volume`.

### `indicators.py`

Pure-pandas indicator library. No I/O. Used by `strategy.py`.

| Function | Returns |
|---|---|
| `ema(series, period)` | `Series` |
| `sma(series, period)` | `Series` |
| `rsi(series, period)` | `Series` (0-100) |
| `macd(series, f, s, sig)` | `DataFrame` cols `macd, signal, hist` |
| `bollinger(series, w, std)` | `DataFrame` cols `bb_upper, bb_mid, bb_lower` |
| `atr(df, period)` | `Series` |
| `supertrend(df, period, mult)` | `DataFrame` cols `st, st_dir` |
| `adx(df, period)` | `Series` (0-100) |
| `vwap(df)` | `Series` (resets daily) |
| `donchian(df, period)` | `DataFrame` cols `donch_upper, donch_lower, donch_mid` |

### `strategy.py`

```python
from strategy import StrategyParams, generate_signals, list_strategies

p = StrategyParams(kind="ema_cross", ema_fast=9, ema_slow=21)
sig_df = generate_signals(ohlcv_df, p)
# sig_df has all original cols + indicator cols + 'signal' (-1/0/+1)
```

Built-in `kind` values: `ema_cross`, `supertrend`, `rsi_meanrev`,
`macd_cross`, `bollinger_breakout`, `donchian_breakout`, `vwap_pullback`,
`orb`, `chart_option` (wraps any inner kind with delta-based strike + IV
gate). Custom plugins extend the registry.

The `signal` column is the *intended position on the underlying as of bar
close*: +1 buy CE in live, -1 buy PE, 0 flat.

Universal warm-up zeros signals until the longest indicator window is
filled. ADX gate (`adx_min > 0`) zeros signals when trend strength is too
weak.

### `backtest.py`

```python
from backtest import BacktestConfig, run_backtest

bt = BacktestConfig(capital=100_000, risk_per_trade_pct=2.0,
                     premium_sl_pct=30.0, max_position_pct=20.0,
                     use_real_costs=True, exchange="NSE", intraday=True)
result = run_backtest(ohlcv_df, params, bt)
result.summary       # DataFrame — one row per closed trade
result.equity_curve  # DataFrame — timestamp -> equity, drawdown
result.daily_pnl     # DataFrame — date -> realized PnL
result.signals       # DataFrame — bars + indicators + signal column
```

Engine notes:

- Options are synthesized via Black-Scholes (`pricing.py`) using a fixed
  IV from `bt.iv` (default 0.15). Real-cost scenarios use `costs.py`.
- One position at a time. Position flips on signal change.
- Exits: `signal_flip`, `premium_sl_hit`, `eod_squareoff`, `daily_cap`.
- `signal_filter` (pandas-eval string) zeros signals where the filter
  fails. Used by Drawdown Detective's [Test] button.
- `max_trades_per_day` and `max_consecutive_losses` enforce the same
  discipline gates as `executor.py` (kept consistent with live).

### `metrics.py`

```python
from metrics import compute as compute_stats
stats = compute_stats(result.summary, result.equity_curve, result.daily_pnl, capital=100_000)
```

Returns `PerfStats` with: `trades, wins, losses, win_rate, net_pnl, avg_pnl,
best, worst, profit_factor, expectancy, avg_win, avg_loss, skew, kurtosis,
tail_ratio, max_drawdown, max_drawdown_pct, sharpe, sortino, calmar, omega,
recovery_factor, cagr, return_on_capital_pct, avg_hold_min,
time_in_market_pct, expectancy_per_day_rs, longest_losing_streak,
longest_winning_streak`.

### `costs.py`

Five FY25-26 charge schedules: `NSE_OPTIONS, BSE_OPTIONS, NSE_EQUITY_INTRADAY,
NSE_EQUITY_DELIVERY, MCX_COMMODITY`. Each is a `ChargeSchedule` with
brokerage/STT/stamp/exchange/SEBI/GST percentages.

```python
import costs
tc = costs.compute_trade_cost(entry_price=120.5, exit_price=145.0, qty=75,
                                asset_class="index", exchange="NSE", side="long")
tc.total                 # all-in round-trip cost in rupees
tc.brokerage             # broken out
tc.stt_ctt
tc.breakdown_dict()      # {"Brokerage": 397.0, "STT/CTT": 312.0, ...}
```

`estimate_breakeven_move_pct(entry_price, qty, ...)` returns the % move
needed in the underlying just to cover the round-trip cost.

### `confidence.py`

5-component composite score:

| Component | Pass threshold | Weight |
|---|---|---|
| Sharpe ratio | ≥ 1.0 | 30 |
| Max drawdown | ≤ 15% of capital | 25 |
| Profit factor | ≥ 1.5 | 20 |
| Win rate | ≥ 35% | 15 |
| Sample size | ≥ 30 trades | 10 |

```python
import confidence as conf
score = conf.compute_score(stats, capital=100_000)
score.percent           # 0-100
score.gate_open         # bool — true iff every component passes
score.summary_verdict   # plain English
score.components        # list of ComponentScore (per-component pass/fail)
```

`compute_stability(...)` perturbs each param ±20% in a 5-point grid,
re-runs the backtest, returns Sharpe / win-rate variance. Used by the
Deploy tab's stability check.

### `regime.py`

HMM-based regime classifier. Fits a Gaussian HMM on returns + volatility
features, hand-labels states by their stat profiles into one of:
`bull_trend, bear_trend, chop, stress`.

```python
import regime as regime_mod
rm = regime_mod.fit(df, n_states=4)
regime_series = regime_mod.classify(df, rm)   # Series of regime labels
```

Cached per-DataFrame in `terminal.py`'s `_regime_cache` to avoid refitting
on every panel render.

### `volatility.py`

```python
import volatility as vol_mod
rv = vol_mod.realized_vol(close_series, window=20)
vp = vol_mod.vol_percentile(rv, lookback=200)   # 0-100 percentile rank
```

### `walkforward.py`

```python
from walkforward import run_walk_forward, suggest_default_config

wf_cfg = suggest_default_config(df, base_params)
result = run_walk_forward(df, base_params, base_bt_cfg, wf_cfg)
result.windows              # list[WindowResult]
result.is_avg_sharpe        # average IS Sharpe across windows
result.oos_avg_sharpe       # OOS — the deployment signal
result.verdict              # plain English
```

Default config picks one int param to sweep (whichever has the largest
sensible range — usually `ema_fast`), 2000-bar IS windows, 500-bar OOS
windows.

### `strategy_battle.py`

Three deterministic param-multiplier presets:

| Temperament | risk × | sl × | ema_fast offset | streak halt | trades / day |
|---|---|---|---|---|---|
| Aggressive | 1.6 | 1.4 | -2 (faster) | off | unlimited |
| Balanced | 1.0 | 1.0 | 0 (base) | 4 | 8 |
| Stable | 0.6 | 0.7 | +3 (slower) | 2 | 5 |

```python
from strategy_battle import run_battle
result = run_battle(df, base_params, base_bt_cfg, capital=100_000)
result.entrants    # list[BattleEntrant], ranked
result.winner      # BattleEntrant or None
result.verdict     # plain English
```

Ranking: composite score = `Sharpe × 25 + (-DD%) × 0.3 + max(0, PF - 1) × 5`.
Reward risk-adjusted performance over heroics.

### `executor.py`

```python
from executor import Executor
e = Executor(groww_client)
e.can_open()                                          # bool — risk gate
e.open_position(contract, side, premium, lot_size)    # places BUY
e.close_position(exit_premium, reason)                # places SELL
e.state.realized_pnl                                  # float
e.state.halted                                        # bool
e.state.halt_reason                                   # str
```

Risk invariants:

1. Max 1 concurrent position
2. Daily P&L kill switch (`realized_pnl ≤ -max_daily_loss` → halt)
3. Max trades / day cap
4. Streak halt after N consecutive losses (persists across days)
5. Per-trade premium outlay ≤ available capital
6. DRY_RUN logs intent instead of submitting

Position sizing computes `lots = budget_left // worst_per_lot` where
`worst_per_lot = premium × lot_size × premium_sl_pct/100`. So a single
losing trade can never exceed the remaining daily-loss budget.

### `main.py` (live runner)

The polling loop. See [§14 Live runner](#14-live-runner) for the state
machine.

### `ai_assistant.py`

Claude wrapper. Functions:

- `chat_stream(messages, model, api_key, system, max_tokens)` —
  generator yielding chunks of streaming response.
- `make_system_prompt(symbol, exchange, asset_class, interval, ...)` —
  builds the context-aware system prompt for the AI co-pilot.
- `diagnose_drawdown(model, api_key, peak_ts, trough_ts, depth_pct, ...)` —
  structured JSON prompt; returns `{root_cause, diagnosis, filters: [...]}`
  where each filter has `name, rule, rationale, expected_savings`.
- `generate_strategy_plugin(brief, model, api_key)` — used by Builder tab.

All Claude calls are best-effort: failures return an empty/error dict
with a human-readable error message rather than raising.

### `notify.py`

Telegram bot wrapper using stdlib `urllib` (no extra deps). See
[§12 Notifications](#12-notifications-telegram).

### `events.py`

Hardcoded 2026 calendar of high-impact events:

```python
import events
events.is_event_day(when)              # bool
events.get_event_for(when)             # dict or None
events.upcoming_events(start, days=30) # list[dict]
events.should_block_entry(when)        # (bool, reason_str)
```

Events are RBI MPC, Indian Budget, FOMC. Severity levels: `high` (block
all entries), `medium` (block, configurable), `info` (notify only).

### `deploy.py`

```python
import deploy
deploy.KILL_SWITCH                     # Path to flag file
deploy._kill_switch_exists()           # bool
deploy.arm_kill_switch()               # creates flag
deploy.disarm_kill_switch()            # removes flag
```

`main.py` checks `_kill_switch_exists()` first thing in every loop.

---

## 5. Trading features (live)

### State persistence

`main.py` writes `data_cache/live_state.json` every iteration with:

```jsonc
{
  "ts": "2026-05-04T10:23:45",
  "pid": 12345,
  "started_at": "2026-05-04T09:15:01",
  "status": "running",
  "dry_run": true,
  "symbol": "NIFTY",
  "exchange": "NSE",
  "spot": 24350.7,
  "signal": 1,
  "bar_ts": "2026-05-04T10:20:00",
  "today_pnl": -350.5,
  "halted": false,
  "position": { "side": "CE", "trading_symbol": "...", "qty": 75, "entry_premium": 145.0 },
  "last_error": null
}
```

The dashboard's "Today" header (top of every tab) reads this file and
renders the current spot, signal, P&L, position, and status pill.

### Squareoff at 15:15

Every loop, if `now >= 15:15 IST` and there's an open position, the runner
forces a market exit with reason `eod_squareoff`. Hard-coded — never carry
overnight on intraday options.

---

## 6. Risk gates

All gates are checked in `executor.can_open()` before every entry. The
first failing gate sets `state.halt_reason` and returns False.

| Gate | Default | Override |
|---|---|---|
| Daily loss cap | ₹5,000 | `MAX_DAILY_LOSS` |
| Max concurrent positions | 1 | `MAX_CONCURRENT_POSITIONS` |
| Max trades / day | unlimited | `MAX_TRADES_PER_DAY` |
| Max consecutive losses | off | `MAX_CONSECUTIVE_LOSSES` |
| Capital outlay | full ₹100k | `TRADING_CAPITAL` |
| Worst-case loss per trade | ≤ daily budget | computed per-entry |
| Kill switch flag | `state/kill_switch.flag` | manual touch |
| EOD square-off | 15:15 IST | hard-coded |
| Event-day block | RBI/Budget/FOMC | `events.py` calendar |

Gates that *halt* (no further entries today) vs. gates that *throttle*
(skip this entry, retry next bar):

- **Halt**: daily loss cap, max trades / day, streak count, kill switch
- **Throttle**: 1-position open, capital outlay, event day

---

## 7. Cost modeling (Indian F&O)

Without `use_real_costs=True`, the backtest charges only `cost_per_lot`
(flat ₹60 default) — that wildly mis-estimates real costs.

With `use_real_costs=True`, every closed trade incurs:

| Charge | NSE F&O | BSE F&O | NSE Equity Intra | NSE Equity Deliv | MCX |
|---|---|---|---|---|---|
| Brokerage | ₹20 / executed order or 0.05% | same | 0.03% | 0.5% | 0.05% |
| STT | 0.0625% on sell-side premium | same | 0.025% sell | 0.1% both | n/a |
| CTT | n/a | n/a | n/a | n/a | 0.01% sell |
| Stamp duty | 0.003% on buy | 0.003% | 0.003% | 0.015% | 0.002% |
| Exchange fee | 0.053% | 0.0325% | 0.00325% | 0.00325% | 0.0026% |
| SEBI fee | ₹10 / crore turnover | same | same | same | same |
| GST | 18% on (brokerage + exchange + SEBI) | same | same | same | same |

The Cost Reality Check card on the Backtest tab itemizes these for the
full backtest run.

`estimate_breakeven_move_pct()` answers: "what % move in the underlying
do I need just to cover the round-trip cost?" — useful for sanity-checking
whether a strategy with thin edge can actually pay for itself.

---

## 8. Confidence gate

Why this exists: backtests with 5 trades and a Sharpe of 12 are useless.
The gate forces every result through five independent sanity checks
before declaring it "deployable".

```
Sharpe ratio   ≥ 1.0     weight 30
Max drawdown   ≤ 15%     weight 25
Profit factor  ≥ 1.5     weight 20
Win rate       ≥ 35%     weight 15
Sample size    ≥ 30      weight 10
                         total 100
```

Three states:

- **GATE OPEN** (all 5 pass) — `score.percent ≥ 70`. Verdict:
  "DEPLOYABLE — sound strategy; consider conservative sizing."
- **BORDERLINE** (some pass) — 55-69%. Verdict explains which components
  are weak.
- **GATE CLOSED** (multiple fails) — < 55%. Verdict: "Don't deploy. Fix
  these specific issues first."

The gate is *not* a guarantee of live edge. It just filters out clearly-broken
strategies. Walk-forward + paper-trade are still required.

---

## 9. Walk-forward validation

Counters parameter overfitting: if you tune `ema_fast` on Jan-Mar, then
test on Apr-Jun with the same `ema_fast`, that's data leakage.

Walk-forward fixes this by:

1. Splitting the dataset into rolling IS / OOS windows (default
   2000 bars IS, 500 bars OOS).
2. For each window: sweep one chosen param across a grid on the IS
   slice, pick the winner, then run *that* param on the OOS slice.
3. Stitching all the OOS slices into a continuous "would-have-been-live"
   equity curve.

The aggregate OOS Sharpe is the deployment signal. If `oos_avg_sharpe`
is much lower than `is_avg_sharpe`, the strategy was overfit.

The Deploy tab runs this with sensible defaults. The full breakdown
table shows each window's IS-best param, IS Sharpe, OOS Sharpe, OOS P&L,
OOS trade count.

---

## 10. Strategy battle

Three deterministic temperaments competing on the same data window. The
ranking uses a composite score that explicitly rewards Sharpe and
penalizes drawdown — not raw P&L (one big lucky trade shouldn't win).

| Temperament | Personality |
|---|---|
| Aggressive | Faster crossover (-2 on `ema_fast`), 1.6× risk, 1.4× SL, no streak halt — chases trends hard |
| Balanced | Base config — your current Setup as-is, 4-loss streak halt, 8 trades/day cap |
| Stable | Slower entries (+3 on `ema_fast`), 0.6× risk, 0.7× SL, 2-loss streak halt, 5 trades/day cap |

Honest scoping: this is "Claude with three different param presets", not
multi-vendor LLM contests. Adding GPT/Gemini needs API keys + budget —
out of scope for retail.

If you want truly Claude-generated variants, the Builder tab + AI co-pilot
already covers that workflow.

---

## 11. AI features

All AI features go through `ai_assistant.py` and require `ANTHROPIC_API_KEY`
in `.env`. Default model is `claude-sonnet-4-6` (override with
`ANTHROPIC_MODEL`).

| Feature | Where | What Claude does |
|---|---|---|
| AI Co-Pilot chat | AI Co-Pilot tab | Free-form Q&A with full backtest + market context in the system prompt |
| Drawdown Detective | Backtest tab | Per-drawdown root-cause + 2-4 candidate filter rules (pandas-eval) |
| Trade Forensics | Backtest tab | Pick any trade → narrative explanation in 4 paragraphs |
| Strategy Plugin Generator | Builder tab | Plain-English brief → full plugin file using registered indicators |
| Diagnose suggestions | Drawdown Detective | Each filter has [Test] → re-runs backtest with filter, shows KPI delta |

All Claude calls are best-effort and never raise. Failures show a
plain-English error in the UI ("API key not set", "rate limited", etc.).

---

## 12. Notifications (Telegram)

Free, instant, no extra deps (uses stdlib `urllib`). The trading loop
must never crash because a notification failed — every send is wrapped
in try/except, errors are logged but never raised.

### Setup

1. Talk to `@BotFather` on Telegram → create a bot → get a token.
2. Send your bot any message so it can DM you back.
3. Visit `https://api.telegram.org/bot<TOKEN>/getUpdates` → find
   `"chat":{"id": 987654321}`.
4. Add to `.env`:
   ```
   TELEGRAM_BOT_TOKEN=123456:ABC...
   TELEGRAM_CHAT_ID=987654321
   ```

### Notifications sent

| Event | Format |
|---|---|
| Entry | `🟢 ENTRY  CE 75 × NIFTY24500CE  Premium: ₹145.0  Strike: 24500` |
| Exit | `🟢 EXIT (signal_change)  NIFTY24500CE qty 75 exit ₹178.0  Trade P&L: +₹2,475  Day P&L: -₹350` |
| Halt | `🛑 BOT HALTED  daily loss cap hit (Rs -5,200)  Day P&L: -₹5,200` |
| Error | `⚠️ ERROR in open_position  TimeoutError: read timed out` |
| Event day skip | `📅 Event day — entries blocked  RBI MPC (high)` |

The functions silently no-op if `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID`
aren't set, so the bot keeps running even without notifications configured.

---

## 13. Plugin authoring (custom strategies)

Drop a Python file in `custom_strategies/`. Required exports:

```python
# custom_strategies/my_strategy.py
import pandas as pd
from strategy import StrategyParams
from indicators import ema, rsi

NAME = "my_strategy"        # registry key — must be unique
LABEL = "RSI gates EMA"     # display name in the dashboard
HINT  = "Long-only EMA cross gated by RSI > 50. Skips bear regimes."

# Optional: declare params for auto-rendered sliders.
# Each tuple is (key, default, min, max, step, label, hint)
PARAMS = [
    ("rsi_min", 50, 30, 70, 1, "RSI minimum",
     "Skip entry if RSI is below this — avoids bottom-fishing"),
    ("ema_fast", 9, 3, 30, 1, "EMA fast", "Faster = more signals"),
]

# Optional: declare which params are sweep-friendly (axes for the
# parameter sweep in the dashboard, and the walk-forward optimizer).
SWEEP_AXES = ["rsi_min", "ema_fast"]


def signals(df: pd.DataFrame, params: StrategyParams) -> pd.DataFrame:
    """Required. Returns df + 'signal' column (-1 / 0 / +1)."""
    rsi_min = params.custom_params.get("rsi_min", 50)
    ema_p   = params.custom_params.get("ema_fast", 9)

    f = ema(df["close"], ema_p)
    s = ema(df["close"], 21)
    r = rsi(df["close"], 14)

    out = df.copy()
    out["ema_fast"] = f
    out["ema_slow"] = s
    out["rsi"] = r
    sig = ((f > s) & (r >= rsi_min)).astype(int)  # long-only
    out["signal"] = sig
    return out


def register(strategy_registry, strategy_info, plugin_params, plugin_sweep):
    """Called by custom_strategies/__init__.py:load_all() at import time."""
    strategy_registry[NAME] = signals
    strategy_info[NAME] = (LABEL, HINT)
    plugin_params[NAME] = PARAMS
    plugin_sweep[NAME] = SWEEP_AXES
```

The Builder tab can generate this entire file from a plain-English brief
via the AI co-pilot.

See `custom_strategies/vwap_meanrev_adx.py` and
`custom_strategies/ema_rsi_confluence.py` for fully-worked examples.

---

## 14. Live runner

`python main.py --symbol NIFTY --kind ema_cross --lot-size 75`

CLI args:

- `--symbol` (default from `cfg.underlying`)
- `--exchange` (default from `cfg.exchange`)
- `--kind` — `ema_cross` or `supertrend` (built-in; for plugins use the
  dashboard for now)
- `--lookback-days` — how much history to fetch each loop for signals
  (default 3)
- `--lot-size` — current NIFTY/BANKNIFTY/SENSEX lot size (default 75)

### State machine

Every loop iteration:

```
1. Check kill switch flag → if armed, close any open position, exit.
2. If market closed (weekend OR outside 09:15-15:30 IST), sleep 60s, repeat.
3. If past 15:15 IST and position is open, force EOD square-off.
4. Check event calendar → if event day, skip new entries, log + notify once.
5. Fetch rolling OHLCV window (lookback_days).
6. Compute signals. Log latest bar's spot + signal + position state.
7. Reconcile: if open position's side != desired side, close current.
8. If signal != 0 and can_open(), open ATM CE/PE for the desired side.
9. Sleep until +2s past the next bar close.
```

### Logs

`logs/live_YYYYMMDD.log` — full DEBUG/INFO output. Standard pattern:

```
2026-05-04 10:20:01 INFO main bar=2026-05-04 10:20:00 spot=24350.70 signal=1 open=None
2026-05-04 10:20:01 INFO executor entry CE NIFTY24500CE qty=75 prem=145.30 -> {...}
```

### Stopping safely

- **Ctrl+C** — caught by `KeyboardInterrupt`. Logs "stopped by user" and
  exits. *Does not close an open position.* Use the kill switch for that.
- **Kill switch** (`touch state/kill_switch.flag`) — next iteration forces
  market exit + halt + Telegram alert.

---

## 15. Troubleshooting

### `auth.py: failed to authenticate`

Run the cascading fallback manually:

```bash
python -c "from auth import get_client; print(get_client().get_user_profile())"
```

If all three paths fail:

1. Re-check `.env` (no quotes around values, no trailing spaces).
2. Try a fresh access token from Groww Cloud → paste into
   `GROWW_ACCESS_TOKEN`.
3. If using TOTP, verify the secret with a separate authenticator app.

### Dashboard "Connection lost" on tab switch

We hit this once with O(n²) `fig.add_vrect` calls and per-row `.loc`
lookups blocking the event loop for 13s+. Both fixed by batching shapes
via `update_layout(shapes=[...])` and vectorizing with `df.loc[idx, col]`.
If you write new chart code, do the same.

Also: heavy renders run in `run.io_bound(...)` so they don't block the
WebSocket heartbeat.

### `[Errno 10048] only one usage of each socket address`

Benign — it's the multiprocessing child trying to bind 8899 after the
parent already has it. Standard NiceGUI pattern on Windows. HTTP works.

If it actually breaks (server doesn't respond), there's a stale Python
process still bound to 8899:

```bash
taskkill /F /IM python.exe
```

### Backtest returns 0 trades

Common causes:

1. **Date window too narrow** — extend by a few weeks.
2. **ADX gate too tight** — set `adx_min=0` to disable.
3. **Vol filter too tight** — disable in Setup tab.
4. **Plugin signal function returns all zeros** — print(sig) at the top
   of your `signals()` to debug.

### "Anthropic API key not set"

Add `ANTHROPIC_API_KEY=sk-ant-...` to `.env`. AI features silently
no-op without it; the rest of the dashboard works fine.

### Telegram not sending

`is_configured() = False` means the env vars aren't loaded. Check `.env`
has both `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, restart the
runner. The runner imports the values at module-load time.

### Live runner says "warming up — not enough bars"

Strategy needs `ema_slow + 5` bars before it'll emit signals. With a
5-min interval, that's ~25 minutes after market open. Patience.

### HMM regime warnings spam logs

Already silenced via `logging.getLogger("hmmlearn").setLevel(logging.ERROR)`
in `terminal.py`. If you see them, that line was removed.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| ATM | At-the-money — strike closest to current spot |
| CE / PE | Call (bullish) / Put (bearish) option |
| MIS | Margin Intraday Squareoff — auto-closed at 15:20 by the broker |
| F&O | Futures and Options segment |
| STT | Securities Transaction Tax (India) |
| CTT | Commodity Transaction Tax (MCX) |
| HMM | Hidden Markov Model — used for regime classification |
| RV | Realized volatility |
| IV | Implied volatility |
| Sharpe | (mean return) / (return stdev), annualized |
| Sortino | Sharpe but downside-stdev only |
| Calmar | Annual return / max drawdown |
| Profit factor (PF) | Gross winnings / gross losses |
| R | Trade P&L expressed in multiples of the per-trade risk |
| IS / OOS | In-sample (training) / Out-of-sample (test) |
| Walk-forward | Rolling IS-optimize → OOS-test → stitch OOS curves |
| Kill switch | Flag file that forces the live runner to exit on next loop |
| EOD | End of day — square off intraday positions before close |
| Event day | RBI MPC, Budget, FOMC — block fresh entries |
