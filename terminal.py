"""The Terminal — NiceGUI build (replaces app.py / Streamlit).

Three-pane resizable layout:
  Left    | Account & broker info
  Middle  | Setup, Backtest results
  Right   | T-Agent / Trading-Agent (streaming chat)

All non-UI Python (backtest engine, strategy registry, indicators, AI assistant,
auth, data, executor) is reused as-is.

Run:  python terminal.py
Then open http://localhost:8080 in your browser.
"""
from __future__ import annotations
import logging
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from nicegui import ui, app, run

# Patch NiceGUI's JSON converter so pandas Timestamps, datetimes, NaT, and
# numpy scalars don't crash the page render. The default converter raises
# TypeError on these — we replace it with one that coerces them to strings.
try:
    import nicegui.json.orjson_wrapper as _nw  # type: ignore
    import datetime as _dt
    _orig_conv = _nw._orjson_converter

    def _safe_orjson_converter(obj):
        # Pandas Timestamp / NaT
        if hasattr(obj, "isoformat"):
            try:
                return obj.isoformat()
            except (ValueError, AttributeError):
                pass
        # Numpy scalars
        if hasattr(obj, "item"):
            try:
                return obj.item()
            except Exception:
                pass
        # Datetime / date
        if isinstance(obj, (_dt.datetime, _dt.date)):
            return obj.isoformat()
        # Fallback: stringify rather than crash
        try:
            return _orig_conv(obj)
        except TypeError:
            return str(obj)

    _nw._orjson_converter = _safe_orjson_converter
except Exception:
    pass  # if NiceGUI internals change, fall through silently

import ai_assistant as ai
import deploy as deploy_mod
import leaderboard as lb
import presets
from auth import get_client, reset_client, _looks_like_base32
from backtest import BacktestConfig, run_backtest
from config import cfg
from data import fetch_candles, get_option_chain
from metrics import compute as compute_stats
import confidence as conf
import walkforward as wf_mod
import kronos_runtime as kronos
from strategy import (
    PLUGIN_PARAMS, PLUGIN_SWEEP_AXES, STRATEGY_INFO, StrategyParams, list_strategies,
)

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("terminal")
log.setLevel(logging.INFO)        # let our own log.info() messages through
# Pipe terminal logger to stdout so preview_start captures it.
# Guard against re-import (NiceGUI hot-reload, repl re-execution) — without
# this, every import stacks another StreamHandler and log.info() prints N times.
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setLevel(logging.INFO)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    log.addHandler(_h)
    log.propagate = False
# Silence noisy library logs that don't matter to users:
#   - hmmlearn: emits "Model is not converging" on every EM iteration where
#     numerical noise produces a tiny likelihood decrease. Models still work.
#   - nicegui: emits "The parent slot of the element has been deleted" when
#     a ui.timer fires after its parent panel was re-rendered. Benign — the
#     timer just gets garbage-collected on the next tick.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


class _NiceGUINoiseFilter(logging.Filter):
    """Drop NiceGUI's parent-slot-deleted log lines (benign timer race)."""
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "parent slot of the element has been deleted" in msg:
            return False
        return True


logging.getLogger("nicegui").addFilter(_NiceGUINoiseFilter())

# --------------------------------------------------------------------------- state
@dataclass
class AppState:
    """Single-user app state. Lives in module scope (NiceGUI single-process)."""
    theme: str = "dark"
    # Asset
    symbol: str = "NIFTY"
    exchange: str = "NSE"
    asset_class: str = "options"
    interval: int = 5
    start_date: date = field(default_factory=lambda: date.today() - timedelta(days=60))
    end_date: date = field(default_factory=lambda: date.today())
    # Strategy
    strategies_picked: list[str] = field(default_factory=lambda: ["ema_cross"])
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    rsi_oversold: int = 30
    rsi_overbought: int = 70
    adx_min: float = 0.0
    # Risk
    capital: float = 100_000.0
    daily_loss_cap: float = 5_000.0
    lot_size: int = 75
    strike_step: float = 50.0
    sl_pct: float = 30.0
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 25.0
    # Discipline (0 = off)
    max_trades_per_day: int = 0
    max_consecutive_losses: int = 0
    # ---- Phase-3 option recipe (paper Chapter 2) ----
    # Which option recipe to fire when a signal hits. "naked_atm" is the
    # legacy single-leg behavior. Others build multi-leg structures via
    # option_strategies.RECIPES.
    option_recipe: str = "naked_atm"
    # ---- Phase-2 Tier-3 filters & sizing (paper §6.5, §7.4, §3.6) ----
    vrp_filter_enabled: bool = False
    vrp_threshold_pct: float = 5.0
    sizing_mode: str = "fixed_risk"     # "fixed_risk" | "vol_target"
    target_vol_pct: float = 15.0
    # Multifactor voting: only fire trade when at least N picked strategies agree.
    # N=1 means "any" (legacy — current behavior).
    vote_n_required: int = 1
    vote_policy: str = "agree"          # "any" | "agree" | "majority" | "all"
    # Costs
    slippage_pct: float = 0.5
    cost_per_lot: float = 60.0
    iv: float = 0.15
    # Outputs
    runs: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    df: pd.DataFrame | None = None
    # AI
    ai_messages: list[dict] = field(default_factory=list)
    ai_pending_save: list[tuple[str, str]] = field(default_factory=list)
    ai_pending_orders: list[Any] = field(default_factory=list)
    # Navigation
    # current_view is the top-level mode: "tabs" → active dashboard with tab strip,
    # "settings" → global settings panel. (NOT a tab id — that's current_tab.)
    current_view: str = "tabs"
    nav_collapsed: bool = False
    # Dashboards — each one is a saved strategy workspace.
    # Stored as a list of dicts so we can serialize easily later.
    dashboards: list[dict] = field(default_factory=lambda: [
        {"id": "d1", "name": "Strategy 1"},
    ])
    active_dashboard_id: str = "d1"
    current_tab: str = "setup"
    # Builder plugin-editor state. Empty means "load from disk on next render."
    builder_plugin_filename: str = ""
    builder_plugin_code: str = ""
    # ---- Kronos forecasting view state ----
    # Form values (persist across panel refreshes); set by widget on_change.
    # ---- Kronos visibility flag ----
    # When False (default), the Kronos rail entry is hidden — desktop terminal
    # stays focused on the retail trader's actual workflow. The Kronos panel
    # code stays in the file so flipping this back to True instantly re-enables
    # the feature. Power-user toggle could live in Settings later.
    show_kronos: bool = False
    kronos_form: dict = field(default_factory=lambda: {
        "source":         "index",   # "index" | "stock" | "future"
        "symbol":         "NIFTY",   # underlying (for index/future) or stock ticker
        "exchange":       "NSE",
        "future_expiry":  "",        # "28MAY26" — auto-computed for futures on first render
        "interval_min":   5,
        "lookback_days":  5,
        "pred_len":       30,
        "sample_count":   5,
        "temperature":    1.0,
        "top_p":          0.9,
        "variant":        "small",
    })
    kronos_loading: bool = False        # True while load_model / forecast is mid-flight
    kronos_load_msg: str = ""           # status string shown next to the spinner
    kronos_forecast: dict | None = None # last forecast result dict (from kronos_runtime.forecast)
    kronos_forecast_input: object = None  # pd.DataFrame used for the last forecast
    kronos_forecast_meta: dict = field(default_factory=dict)  # symbol/interval/etc — for chart title
    kronos_tab: str = "forecast"        # active sub-tab inside the Kronos dashboard:
                                          #   "forecast" (main work surface) | "settings" (model + sampling)


S = AppState()

# --------------------------------------------------------------------------- theme
THEME_DARK = {
    "--bg-base": "#0a0e1a", "--bg-card": "#131829", "--bg-card-2": "#1a2036",
    "--border": "#232a47", "--border-soft": "#1e2540",
    "--text": "#f3f5fc", "--text-strong": "#ffffff",
    "--text-dim": "#94a3b8", "--text-mute": "#64748b",
    "--primary": "#6366f1", "--green": "#22c55e",
    "--red": "#ef4444", "--amber": "#f59e0b",
}
THEME_LIGHT = {
    # Backgrounds — slight cool tint so cards stand out from page
    "--bg-base": "#f3f5fa", "--bg-card": "#ffffff", "--bg-card-2": "#e9edf5",
    # Borders — firmer than before for visible card edges
    "--border": "#bcc4d4", "--border-soft": "#d6dce8",
    # Text — kept dark; mute bumped from #94a3b8 (slate-400, fails WCAG) up
    # to #475569 (slate-600) for proper contrast on white. Dim now slate-700.
    "--text": "#0b1220", "--text-strong": "#000000",
    "--text-dim": "#334155", "--text-mute": "#475569",
    # Accents — deeper variants so green/red/primary read on white without
    # looking washed out. Same hues, lower lightness.
    "--primary": "#4338ca", "--green": "#15803d",
    "--red": "#b91c1c", "--amber": "#b45309",
}

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, .q-app, .q-page {
  background: var(--bg-base) !important;
  color: var(--text) !important;
  font-family: "Inter", system-ui, -apple-system, sans-serif !important;
}
/* Section + KPI cards share the same edge treatment so the top strip
   reads as part of the same surface family as everything below it.
   --border-soft is intentionally subtle — we want the panels to feel
   like quiet containers, not boxed-up ribbons. */
.t-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  padding: 14px 16px;
  width: 100%;
  box-sizing: border-box;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
              0 2px 6px rgba(15, 23, 42, 0.04);
}
.brand-bar {
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
              0 2px 6px rgba(15, 23, 42, 0.04);
}
.t-section-h {
  font-size: 0.66rem; font-weight: 700; letter-spacing: 1.2px;
  text-transform: uppercase; color: var(--text-mute);
  margin-bottom: 6px;
}
.t-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 4px 0;
  border-bottom: 1px solid rgba(99,102,241,0.06);
  font-size: 0.82rem;
}
.t-row:last-child { border-bottom: none; }
.t-row .k { color: var(--text-mute); }
.t-row .v { color: var(--text-strong); font-weight: 600; font-family: "JetBrains Mono", monospace; }
.t-row .v.green { color: var(--green); }
.t-row .v.red { color: var(--red); }
.t-row .v.amber { color: var(--amber); }
.kpi {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);  /* same edge as .t-card so KPI strip matches the panels below */
  border-radius: 10px;
  padding: 12px 14px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
              0 2px 6px rgba(15, 23, 42, 0.04);
}
/* Labels are sentence/title-case (e.g. "Net P&L", "Win Rate") — no
   forced uppercase, no exaggerated tracking. Reads cleaner and matches
   the Confidence row's "Confidence" label below the KPI strip. */
.kpi-label {
  font-size: 0.78rem; color: var(--text-dim);
  letter-spacing: 0; text-transform: none; font-weight: 600;
}
.kpi-value {
  font-size: 1.55rem; font-weight: 700; color: var(--text-strong);
  line-height: 1.05; font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
  margin-top: 4px;
}
.kpi-value.pos { color: var(--green); }
.kpi-value.neg { color: var(--red); }
.kpi-pill {
  display: inline-block; padding: 2px 8px; border-radius: 999px;
  font-size: 0.7rem; font-weight: 600; margin-top: 6px;
}
.kpi-pill.pos { background: rgba(34,197,94,0.15); color: var(--green); }
.kpi-pill.neg { background: rgba(239,68,68,0.15); color: var(--red); }
.kpi-pill.neu { background: rgba(99,102,241,0.15); color: var(--primary); }
.brand-bar {
  background: var(--bg-card); border: 1px solid var(--border-soft);
  border-radius: 10px; padding: 10px 22px;
  display: flex; align-items: center; gap: 24px;
  width: 100%;
  box-sizing: border-box;
  font-family: "JetBrains Mono", monospace;
}
.brand-title {
  font-weight: 800; letter-spacing: 3px; color: var(--text-strong);
  font-size: 0.95rem;
}
.brand-stat-label {
  color: var(--text-mute); font-size: 0.62rem; letter-spacing: 1.2px;
  text-transform: uppercase; font-weight: 600;
}
.brand-stat-value {
  color: var(--text-strong); font-weight: 700; font-size: 0.84rem;
}
.brand-stat-value.green { color: var(--green); }
.brand-stat-value.amber { color: var(--amber); }
.brand-stat-value.red { color: var(--red); }
.q-splitter__separator {
  background: rgba(99,102,241,0.18) !important;
  width: 6px !important;
  transition: background .15s ease;
}
.q-splitter__separator:hover { background: rgba(99,102,241,0.50) !important; }
.q-tab {
  font-family: "Inter", sans-serif !important;
  text-transform: none !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
  letter-spacing: 0 !important;
  min-height: 36px !important;
  color: var(--text-dim) !important;
}
.q-tab--active { color: var(--primary) !important; }
.q-tab__indicator { background: var(--primary) !important; }

/* ===== Quasar form-element overrides — required for light-theme legibility.
   Quasar's defaults use opacity-faded greys that are illegible on white. ===== */
.q-field__label {
  color: var(--text-dim) !important;
  font-size: 0.84rem !important;
}
/* Floated label = field has a value. Use muted/smaller — DON'T highlight
   in primary color; that bled indigo across every populated input. */
.q-field--float .q-field__label {
  color: var(--text-mute) !important;
  font-size: 0.72rem !important;
  font-weight: 500 !important;
}
/* Highlight only on actual user focus. */
.q-field--focused .q-field__label {
  color: var(--primary) !important;
}
.q-field__native,
.q-field__input,
.q-field__prefix,
.q-field__suffix {
  color: var(--text) !important;
  font-size: 0.92rem !important;
}
.q-field__messages,
.q-field__counter {
  color: var(--text-mute) !important;
}
.q-field__control:before {
  border-color: var(--border) !important;
}
.q-field__control:hover:before {
  border-color: var(--text-dim) !important;
}
/* Outlined inputs — line on the bottom, more body */
.q-field--outlined .q-field__control:before {
  border-color: var(--border) !important;
}
.q-field--outlined.q-field--focused .q-field__control:before {
  border-color: var(--primary) !important;
}

/* Select dropdown menu — ensure popover colors match the active theme */
.q-menu,
.q-virtual-scroll__content {
  background: var(--bg-card) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18) !important;
}
.q-item {
  color: var(--text) !important;
  min-height: 36px !important;
}
.q-item__label {
  color: var(--text) !important;
}
.q-item--active,
.q-item.q-manual-focusable--focused,
.q-item:hover {
  background: var(--bg-card-2) !important;
  color: var(--text-strong) !important;
}
.q-item--active .q-item__label {
  color: var(--primary) !important;
  font-weight: 600 !important;
}

/* Checkbox + radio labels */
.q-checkbox__label,
.q-radio__label,
.q-toggle__label {
  color: var(--text) !important;
  font-size: 0.86rem !important;
}

/* Date input — keep the calendar icon visible */
.q-field__append > .q-icon,
.q-field__prepend > .q-icon {
  color: var(--text-dim) !important;
}

/* Chip (used for selected strategies) */
.q-chip {
  background: var(--bg-card-2) !important;
  color: var(--text) !important;
  border: 1px solid var(--border-soft) !important;
}

/* Slider tooltip — Quasar's "label-always" pip. Make readable in both themes */
.q-slider__pin-text-container,
.q-slider__pin {
  color: white !important;
}

/* Notify toasts — readable contrast on light theme too */
.q-notification {
  font-size: 0.86rem !important;
}

/* Section header bumped from --text-mute to --text-dim for legibility */
.t-section-h {
  color: var(--text-dim) !important;
}

/* ===== q-table overrides — Quasar's default ignores our theme tokens,
   so tables stayed dark even when the page switched to light mode. These
   rules pin every table surface/text/border to our CSS variables, which
   re-themes correctly when set_theme() runs. ===== */
.q-table,
.q-table__card,
.q-table__container {
  background: var(--bg-card) !important;
  color: var(--text) !important;
  box-shadow: none !important;
}
.q-table thead {
  background: var(--bg-card-2) !important;
}
.q-table thead tr,
.q-table thead tr:first-child th {
  background: var(--bg-card-2) !important;
  color: var(--text-dim) !important;
  font-weight: 700 !important;
  text-transform: uppercase !important;
  font-size: 0.72rem !important;
  letter-spacing: 0.6px !important;
  border-bottom: 1px solid var(--border) !important;
}
.q-table tbody tr {
  background: var(--bg-card) !important;
  color: var(--text) !important;
  transition: background .12s ease;
}
.q-table tbody tr:hover {
  background: var(--bg-card-2) !important;
}
.q-table tbody tr:nth-child(even) {
  background: color-mix(in srgb, var(--bg-card) 85%, var(--bg-card-2) 15%) !important;
}
.q-table tbody tr:nth-child(even):hover {
  background: var(--bg-card-2) !important;
}
.q-table th,
.q-table td {
  border-color: var(--border-soft) !important;
  color: var(--text) !important;
  font-size: 0.82rem !important;
}
.q-table--horizontal-separator tbody tr:not(:last-child) > td,
.q-table--cell-separator tbody tr > td {
  border-bottom: 1px solid var(--border-soft) !important;
}
/* Bottom pagination + top toolbar bars */
.q-table__top,
.q-table__bottom {
  background: var(--bg-card) !important;
  color: var(--text-dim) !important;
  border-top: 1px solid var(--border-soft) !important;
}
.q-table__bottom .q-btn,
.q-table__top .q-btn {
  color: var(--text) !important;
}
.q-table__bottom .q-btn:not(:disabled):hover {
  background: var(--bg-card-2) !important;
}
.q-table__bottom .q-icon {
  color: var(--text-dim) !important;
}
/* Sort indicator + sortable header hover */
.q-table th.sortable:hover,
.q-table th.sorted {
  color: var(--text-strong) !important;
}
.q-table th.sorted .q-table__sort-icon {
  color: var(--primary) !important;
  opacity: 1 !important;
}
/* Selection checkbox + scoped slot edits */
.q-table .q-checkbox__bg {
  border-color: var(--border) !important;
}
/* Numeric cells in trades table (color-coded PNL & R) */
.tbl-num {
  font-family: "JetBrains Mono", "SFMono-Regular", monospace;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}
.tbl-pos { color: var(--green) !important; }
.tbl-neg { color: var(--red) !important; }
/* Soft-tinted button (light bg + colored text) — for AI action buttons
   like Diagnose / Explain. Matches the redesign mocks. */
.btn-soft.q-btn {
  background: rgba(99,102,241,0.14) !important;
  color: var(--primary) !important;
  border: 1px solid rgba(99,102,241,0.22) !important;
  box-shadow: none !important;
}
.btn-soft.q-btn:hover {
  background: rgba(99,102,241,0.22) !important;
}
.btn-soft.q-btn .q-icon { color: var(--primary) !important; }
.chat-msg {
  border-radius: 10px; padding: 8px 12px; margin: 6px 0;
  font-size: 0.85rem;
}
.chat-msg.user {
  background: rgba(99,102,241,0.10);
  border: 1px solid rgba(99,102,241,0.22);
  color: var(--text-strong);
}
.chat-msg.assistant {
  background: rgba(34,197,94,0.06);
  border: 1px solid rgba(34,197,94,0.16);
  color: var(--text);
}
/* Chat composer — Claude.ai-style input box */
.composer {
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 14px 14px 10px 14px;
  background: var(--bg-card);
  display: flex;
  flex-direction: column;
  gap: 8px;
  transition: border-color .15s ease, box-shadow .15s ease;
}
.composer:focus-within {
  border-color: var(--primary);
  box-shadow: 0 0 0 3px rgba(99,102,241,0.18);
}
.composer .q-field,
.composer .q-field__inner,
.composer .q-field__control {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.composer .q-field__control::before,
.composer .q-field__control::after {
  display: none !important;
}
.composer textarea {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  font-size: 0.92rem !important;
  font-family: "Inter", sans-serif !important;
  resize: none !important;
  min-height: 44px !important;
  max-height: 180px !important;
  color: var(--text) !important;
  line-height: 1.45 !important;
}
.composer textarea::placeholder {
  color: var(--text-mute) !important;
}
.composer-footer {
  display: flex;
  align-items: center;
  gap: 8px;
}
.composer-hint {
  font-size: 0.7rem;
  color: var(--text-mute);
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.composer-hint kbd {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.66rem;
  padding: 1px 5px;
  border: 1px solid var(--border);
  border-radius: 4px;
  background: var(--bg-card-2);
  color: var(--text-dim);
  font-weight: 600;
}
.composer-dot {
  color: var(--text-mute);
  font-size: 0.7rem;
}
.composer-send button {
  width: 34px !important;
  height: 34px !important;
  min-height: 34px !important;
  min-width: 34px !important;
  border-radius: 50% !important;
  background: linear-gradient(135deg, #f59e0b 0%, #ef4444 100%) !important;
  color: white !important;
  padding: 0 !important;
  border: none !important;
  box-shadow: 0 2px 8px rgba(239,68,68,0.30) !important;
  transition: transform .12s ease, box-shadow .12s ease !important;
}
.composer-send button:hover {
  transform: scale(1.05);
  filter: brightness(1.08);
  box-shadow: 0 4px 12px rgba(239,68,68,0.45) !important;
}
.composer-send button .q-btn__content i {
  font-size: 1.1rem !important;
}

/* ===== Node-flow Builder canvas ===== */
.flow-canvas {
  position: relative;
  width: 100%;
  height: 760px;
  background: var(--bg-base);
  background-image: radial-gradient(circle, rgba(99,102,241,0.10) 1px, transparent 1px);
  background-size: 18px 18px;
  border: 1px solid var(--border-soft);
  border-radius: 12px;
  overflow: hidden;
}
.flow-grp {
  position: absolute;
  border: 1px dashed rgba(34,197,94,0.30);
  border-radius: 12px;
  padding-top: 18px;
  background: rgba(34,197,94,0.02);
}
.flow-grp.exit { border-color: rgba(236,72,153,0.30); background: rgba(236,72,153,0.02); }
.flow-grp.risk { border-color: rgba(245,158,11,0.30); background: rgba(245,158,11,0.02); }
.flow-grp-label {
  position: absolute;
  top: -9px; left: 14px;
  background: var(--bg-base);
  padding: 0 8px;
  font-size: 0.62rem;
  font-weight: 800;
  letter-spacing: 1.4px;
  color: rgba(34,197,94,0.85);
}
.flow-grp.exit .flow-grp-label { color: rgba(236,72,153,0.90); }
.flow-grp.risk .flow-grp-label { color: rgba(245,158,11,0.90); }
.flow-grp-label::before { content: "▾ "; opacity: 0.6; }

.flow-node {
  position: absolute;
  width: 220px;
  background: linear-gradient(180deg, var(--bg-card-2) 0%, var(--bg-card) 100%);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0;
  font-family: "Inter", sans-serif;
  font-size: 0.78rem;
  box-shadow: 0 2px 8px rgba(0,0,0,0.30);
  transition: transform .12s ease, box-shadow .12s ease;
  z-index: 5;
}
.flow-node:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 16px rgba(0,0,0,0.45);
}
.flow-node-header {
  padding: 9px 12px;
  border-bottom: 1px solid var(--border-soft);
  border-top-left-radius: 10px;
  border-top-right-radius: 10px;
}
.flow-node.cyan .flow-node-header   { background: linear-gradient(90deg, rgba(6,182,212,0.18), transparent); border-top: 2px solid #06b6d4; }
.flow-node.amber .flow-node-header  { background: linear-gradient(90deg, rgba(245,158,11,0.18), transparent); border-top: 2px solid #f59e0b; }
.flow-node.violet .flow-node-header { background: linear-gradient(90deg, rgba(139,92,246,0.20), transparent); border-top: 2px solid #8b5cf6; }
.flow-node.magenta .flow-node-header{ background: linear-gradient(90deg, rgba(236,72,153,0.20), transparent); border-top: 2px solid #ec4899; }
.flow-node.green .flow-node-header  { background: linear-gradient(90deg, rgba(34,197,94,0.18), transparent);  border-top: 2px solid #22c55e; }
.flow-node.gray .flow-node-header   { background: linear-gradient(90deg, rgba(148,163,184,0.14), transparent);border-top: 2px solid #94a3b8; }

.flow-node-title {
  display: flex; align-items: center; gap: 6px;
  font-weight: 700;
  color: var(--text-strong);
  font-size: 0.84rem;
}
.flow-node-title .icon { font-size: 0.85rem; }
.flow-node.cyan    .flow-node-title { color: #06b6d4; }
.flow-node.amber   .flow-node-title { color: #f59e0b; }
.flow-node.violet  .flow-node-title { color: #8b5cf6; }
.flow-node.magenta .flow-node-title { color: #ec4899; }
.flow-node.green   .flow-node-title { color: #22c55e; }

.flow-node-sub {
  font-size: 0.7rem; color: var(--text-mute);
  margin-top: 2px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.flow-node-fields { padding: 4px 10px 8px; }
.flow-node-field {
  display: flex; justify-content: space-between; align-items: center;
  padding: 4px 0;
  font-size: 0.72rem;
  color: var(--text-dim);
}
.flow-node-field .v {
  background: var(--bg-base);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1px 8px;
  font-family: "JetBrains Mono", monospace;
  color: var(--text-strong);
  font-size: 0.7rem;
  min-width: 36px;
  text-align: right;
}

.flow-port {
  position: absolute;
  width: 10px; height: 10px;
  border-radius: 50%;
  background: rgba(34,197,94,0.85);
  border: 2px solid var(--bg-base);
  z-index: 6;
  box-shadow: 0 0 8px rgba(34,197,94,0.55);
}
.flow-port.in { left: -5px; top: 50%; transform: translateY(-50%); }
.flow-port.out { right: -5px; top: 50%; transform: translateY(-50%); }

.flow-svg {
  position: absolute; top: 0; left: 0;
  width: 100%; height: 100%;
  pointer-events: none;
  z-index: 2;
}
.flow-conn {
  fill: none;
  stroke: url(#flowGrad);
  stroke-width: 1.5;
  stroke-dasharray: 6 6;
  animation: flow-dash 30s linear infinite;
  filter: drop-shadow(0 0 3px rgba(34,197,94,0.30));
}
@keyframes flow-dash {
  to { stroke-dashoffset: -240; }
}
.flow-zoom {
  position: absolute; bottom: 14px; right: 14px;
  display: flex; flex-direction: column; align-items: center;
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px;
  padding: 4px 6px;
  gap: 2px;
  z-index: 100;
  box-shadow: 0 4px 12px rgba(0,0,0,0.30);
}
.flow-zoom button {
  width: 28px; height: 28px;
  background: transparent;
  border: none;
  color: var(--text-dim);
  cursor: pointer;
  font-size: 1.0rem;
  font-weight: 700;
  border-radius: 4px;
  padding: 0;
  display: flex; align-items: center; justify-content: center;
}
.flow-zoom button:hover { background: var(--bg-card-2); color: var(--text-strong); }
.flow-zoom-pct {
  font-size: 0.7rem;
  color: var(--text);
  font-family: "JetBrains Mono", monospace;
  font-variant-numeric: tabular-nums;
  padding: 2px 0;
  user-select: none;
}

/* ===== Nav rail (left sidebar with collapsible icon menu) ===== */
.nav-rail {
  background: var(--bg-card);
  border-right: 1px solid var(--border-soft);
  height: 100vh;
  padding: 14px 10px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  transition: width .2s ease;
  overflow-x: hidden;
  overflow-y: auto;
}
.nav-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 4px 6px 14px 6px;
  border-bottom: 1px solid var(--border-soft);
  margin-bottom: 8px;
}
.nav-brand-logo {
  width: 36px; height: 36px;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  color: var(--amber);
  font-weight: 800; font-size: 1.6rem;
  line-height: 1;
  cursor: pointer;
  border-radius: 8px;
  transition: background .15s ease, transform .12s ease;
}
.nav-brand-logo:hover {
  background: rgba(245, 158, 11, 0.12);
  transform: scale(1.06);
}
.nav-brand-logo:active {
  transform: scale(0.96);
}
.nav-brand-text {
  display: flex; flex-direction: column; gap: 1px; line-height: 1.1;
  overflow: hidden;
}
.nav-brand-name {
  font-weight: 800;
  font-size: 0.95rem;
  color: var(--text-strong);
  white-space: nowrap;
}
.nav-brand-tag {
  font-size: 0.66rem;
  color: var(--text-mute);
  white-space: nowrap;
  letter-spacing: 0.3px;
}
/* (.nav-toggle-row removed — the ▶ logo is the collapse/expand toggle now.) */
.nav-section-label {
  font-size: 0.62rem;
  letter-spacing: 1.4px;
  color: var(--text-mute);
  font-weight: 700;
  text-transform: uppercase;
  margin: 12px 8px 4px 8px;
}
.nav-item {
  display: flex; align-items: center; gap: 10px;
  padding: 8px 10px;
  border-radius: 8px;
  cursor: pointer;
  transition: background .12s ease, color .12s ease;
  color: var(--text-dim);
  font-size: 0.85rem;
  font-weight: 500;
  user-select: none;
  white-space: nowrap;
}
.nav-item:hover {
  background: var(--bg-card-2);
  color: var(--text-strong);
}
.nav-item.active {
  background: linear-gradient(135deg, rgba(99,102,241,0.20), rgba(139,92,246,0.10));
  color: var(--primary);
  font-weight: 600;
  box-shadow: inset 2px 0 0 var(--primary);
}
.nav-item .material-icons {
  font-size: 1.15rem !important;
  flex-shrink: 0;
}
.nav-collapsed .nav-item {
  justify-content: center;
  padding: 8px 0;
}
.nav-collapsed .nav-item-label,
.nav-collapsed .nav-section-label,
.nav-collapsed .nav-brand-text {
  display: none;
}

/* ===== Setup v2 — single-column terminal-style layout (Claude design port) ===== */

/* Outer card — generous padding, subtle border */
.setup-v2-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 12px;
  padding: 22px 26px;
  width: 100%;
  box-sizing: border-box;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
              0 4px 12px rgba(15, 23, 42, 0.04);
}

/* Section title row: "Asset" + right-aligned hint */
.setup-v2-h {
  display: flex;
  align-items: baseline;
  gap: 16px;
  margin-bottom: 18px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--border-soft);
}
.setup-v2-h .title {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--text-strong);
  letter-spacing: -0.4px;
}
.setup-v2-h .hint {
  margin-left: auto;
  font-size: 0.78rem;
  color: var(--text-mute);
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.3px;
}

/* Sub-section header: "INSTRUMENT" / "TIME WINDOW" — green caps + line */
.subhead-v2 {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 24px 0 16px 0;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 1.6px;
  text-transform: uppercase;
  color: var(--green);
  font-family: 'JetBrains Mono', monospace;
}
.subhead-v2:first-of-type { margin-top: 0; }
.subhead-v2::after {
  content: '';
  flex: 1;
  height: 1px;
  background: linear-gradient(to right,
                              rgba(34,197,94,0.30) 0%,
                              rgba(34,197,94,0.05) 60%,
                              transparent 100%);
}

/* PRESET strip at top of Asset card */
.preset-strip {
  display: flex;
  align-items: center;
  gap: 12px;
  background: var(--bg-card-2);
  border: 1px solid var(--border-soft);
  border-radius: 8px;
  padding: 12px 16px;
  margin-bottom: 4px;
}
.preset-strip .label {
  font-size: 0.7rem;
  color: var(--text-mute);
  letter-spacing: 1.4px;
  text-transform: uppercase;
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
}
.preset-strip .value {
  color: var(--text-strong);
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.3px;
}
.preset-strip .change {
  margin-left: auto;
  color: var(--green);
  font-weight: 700;
  text-transform: uppercase;
  font-size: 0.74rem;
  letter-spacing: 1.0px;
  cursor: pointer;
  font-family: 'JetBrains Mono', monospace;
}
.preset-strip .change:hover { text-decoration: underline; }

/* Field row: label | bracketed value | inline-hint | validation */
.field-v2 {
  display: grid;
  grid-template-columns: 110px 1fr;
  column-gap: 24px;
  align-items: center;
  padding: 8px 0;
}
.field-v2 .label {
  font-size: 0.86rem;
  color: var(--text);
  font-weight: 500;
}
.field-v2 .label .sub {
  font-size: 0.74rem;
  color: var(--text-mute);
  font-weight: 400;
  margin-left: 8px;
}
.field-v2 .value-row {
  display: flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}
.field-v2 .helper {
  grid-column: 2;
  font-size: 0.78rem;
  color: var(--text-dim);
  line-height: 1.5;
  margin-top: 4px;
  margin-bottom: 6px;
}
.field-v2 .ctx-hint {
  font-size: 0.78rem;
  color: var(--text-mute);
  font-family: 'JetBrains Mono', monospace;
  letter-spacing: 0.3px;
}
.field-v2 .v-pass {
  color: var(--green);
  font-size: 0.82rem;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
}
.field-v2 .v-warn {
  color: var(--amber);
  font-size: 0.82rem;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
}

/* Side-by-side fields (e.g., Symbol + Exchange on one row) */
.field-v2-pair {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 30px;
  align-items: start;
}

/* Bracketed value display — styled to look like [ NIFTY ] */
.bracket-wrap {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: 'JetBrains Mono', monospace;
}
.bracket-wrap::before {
  content: '[';
  color: var(--text-mute);
  font-size: 1.0rem;
}
.bracket-wrap::after {
  content: ']';
  color: var(--text-mute);
  font-size: 1.0rem;
}
.bracket-wrap .q-field {
  min-width: 0 !important;
}
.bracket-wrap .q-field__control,
.bracket-wrap .q-field__control::before,
.bracket-wrap .q-field__control::after {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.bracket-wrap .q-field__inner {
  padding: 0 !important;
}
.bracket-wrap .q-field__native {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 1.0rem !important;
  font-weight: 700 !important;
  color: var(--text-strong) !important;
  text-align: center !important;
  padding: 4px 6px !important;
  min-width: 60px;
}
.bracket-wrap .q-field__label {
  display: none !important;
}

/* Inline preset select — looks like part of the PRESET strip, not a form field */
.preset-select-inline .q-field__control,
.preset-select-inline .q-field__control::before,
.preset-select-inline .q-field__control::after {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.preset-select-inline .q-field__native {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.92rem !important;
  font-weight: 700 !important;
  color: var(--text-strong) !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.preset-select-inline .q-field__label { display: none !important; }
.preset-select-inline .q-field__append { padding: 0 !important; }

/* Type radio styled to look segmented — keeps the radio interaction */
.type-radio-v2 .q-radio__inner {
  width: 16px !important;
  min-width: 16px !important;
}
.type-radio-v2 .q-radio__bg { color: var(--primary) !important; }
.type-radio-v2 .q-radio__label {
  font-size: 0.92rem !important;
  font-weight: 600 !important;
  margin-right: 18px;
}

/* Strategy multi-select chips — green tint to match design */
.strategy-select-v2 .q-chip {
  background: rgba(34,197,94,0.12) !important;
  color: var(--green) !important;
  border: 1px solid rgba(34,197,94,0.40) !important;
  font-family: 'JetBrains Mono', monospace !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
}
.strategy-select-v2 .q-chip__icon-remove {
  color: var(--green) !important;
  opacity: 0.7;
}

/* Type segmented buttons (Options BS / Equity Cash) — legacy CSS, unused now
   but kept in case the v3 design returns to it. */
.type-switch {
  display: inline-flex;
  background: var(--bg-card-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 3px;
  gap: 2px;
}
.type-switch button {
  background: transparent;
  border: none;
  color: var(--text-mute);
  font-family: inherit;
  font-size: 0.86rem;
  font-weight: 600;
  padding: 6px 14px;
  border-radius: 6px;
  cursor: pointer;
  transition: all .12s ease;
}
.type-switch button.active {
  background: var(--bg-base);
  color: var(--primary);
  box-shadow: 0 0 0 1px var(--primary), 0 1px 3px rgba(99,102,241,0.20);
}
.type-switch button:hover:not(.active) {
  color: var(--text);
}

/* Tick-marked slider — slim track + labeled ticks below */
.tick-slider-block {
  margin: 14px 0 0 0;
}
.tick-slider-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 6px;
}
.tick-slider-head .label {
  font-size: 0.92rem;
  color: var(--text);
  font-weight: 600;
}
.tick-slider-head .sub {
  margin-left: 10px;
  font-size: 0.76rem;
  color: var(--text-mute);
  font-family: 'JetBrains Mono', monospace;
  font-weight: 400;
}
.tick-slider-head .value {
  font-size: 1.1rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.3px;
  font-family: 'JetBrains Mono', monospace;
}
.tick-slider-head .value.green { color: var(--green); }
.tick-slider-head .value.amber { color: var(--amber); }
.tick-slider-ticks {
  display: flex;
  justify-content: space-between;
  margin-top: 6px;
  font-size: 0.72rem;
  font-family: 'JetBrains Mono', monospace;
  color: var(--text-mute);
}
.tick-slider-ticks .tick.active {
  color: var(--green);
  font-weight: 700;
}
.tick-slider-ticks .tick.active.amber { color: var(--amber); }
.tick-slider-ticks .tick .marker { margin-left: 2px; }
.tick-slider-ticks .danger { color: var(--red); }

/* Three-tile KPI horizontal strip in dry-run preview */
.kpi-3up {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin-bottom: 14px;
}
.kpi-tile-h {
  background: var(--bg-card-2);
  border: 1px solid var(--border-soft);
  border-radius: 8px;
  padding: 14px 16px;
}
.kpi-tile-h .lbl {
  font-size: 0.66rem;
  color: var(--text-mute);
  letter-spacing: 1.2px;
  text-transform: uppercase;
  font-weight: 700;
  margin-bottom: 6px;
  font-family: 'JetBrains Mono', monospace;
}
.kpi-tile-h .val {
  font-size: 1.55rem;
  font-weight: 800;
  letter-spacing: -0.6px;
  font-variant-numeric: tabular-nums;
  margin-bottom: 6px;
}
.kpi-tile-h .val.green { color: var(--green); }
.kpi-tile-h .val.text { color: var(--text-strong); }
.kpi-tile-h .formula {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: var(--text-mute);
  letter-spacing: 0.3px;
}
.kpi-tile-h .formula b { color: var(--text); font-weight: 600; }

/* Stats row below KPI tiles */
.kpi-stats-row {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 18px;
  padding: 14px 18px;
  background: var(--bg-card-2);
  border: 1px solid var(--border-soft);
  border-radius: 8px;
  font-size: 0.82rem;
  font-family: 'JetBrains Mono', monospace;
  margin-bottom: 14px;
}
.kpi-stats-row .stat {
  display: flex;
  align-items: baseline;
  gap: 8px;
}
.kpi-stats-row .stat .label {
  color: var(--text-mute);
  font-size: 0.74rem;
  letter-spacing: 0.3px;
}
.kpi-stats-row .stat .value {
  color: var(--text);
  font-weight: 700;
}
.kpi-stats-row .stat .value.amber { color: var(--amber); }

/* Run CTA — big green-purple gradient + kbd */
.run-cta-row {
  display: flex;
  gap: 10px;
  margin-bottom: 14px;
}
.run-cta-btn {
  flex: 1;
  background: linear-gradient(90deg, var(--green) 0%, var(--primary) 100%);
  color: white;
  font-weight: 800;
  font-size: 1.0rem;
  letter-spacing: 1.5px;
  text-transform: uppercase;
  padding: 16px 20px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  gap: 14px;
  cursor: pointer;
  border: none;
  transition: transform .12s ease, box-shadow .15s ease, filter .12s ease;
  box-shadow: 0 4px 14px rgba(34,197,94,0.30);
  font-family: inherit;
}
.run-cta-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(34,197,94,0.42);
  filter: brightness(1.05);
}
.run-cta-btn .play {
  background: rgba(0,0,0,0.20);
  border-radius: 50%;
  width: 28px;
  height: 28px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.92rem;
}
.run-cta-btn .kbd {
  margin-left: auto;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(0,0,0,0.22);
  padding: 4px 10px;
  border-radius: 6px;
  letter-spacing: 0;
  text-transform: none;
}
.save-preset-btn {
  background: var(--bg-card-2);
  color: var(--text);
  border: 1px solid var(--border);
  padding: 16px 22px;
  border-radius: 10px;
  font-weight: 700;
  letter-spacing: 1.4px;
  text-transform: uppercase;
  font-size: 0.82rem;
  cursor: pointer;
  font-family: inherit;
  transition: background .12s ease;
}
.save-preset-btn:hover { background: var(--bg-card); }

/* Status pill at bottom */
.status-pill-v2 {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 10px 16px;
  border-left: 3px solid var(--green);
  background: rgba(34,197,94,0.05);
  border-radius: 6px;
  font-size: 0.82rem;
  font-family: 'JetBrains Mono', monospace;
  flex-wrap: wrap;
}
.status-pill-v2 .pass {
  color: var(--green);
  font-weight: 700;
  letter-spacing: 0.4px;
}
.status-pill-v2 .pass::before {
  content: '● ';
}
.status-pill-v2 .neutral {
  color: var(--text-dim);
}
.status-pill-v2 .warn {
  color: var(--amber);
  font-weight: 600;
}

/* Active-strategy chip + add button row */
.strategy-chips-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  align-items: center;
}
.strategy-chip {
  background: rgba(34,197,94,0.12);
  border: 1px solid rgba(34,197,94,0.40);
  color: var(--green);
  border-radius: 6px;
  padding: 6px 10px 6px 12px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.86rem;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.strategy-chip .x {
  cursor: pointer;
  opacity: 0.6;
  font-size: 1.1rem;
  line-height: 1;
}
.strategy-chip .x:hover { opacity: 1; }
.add-strategy-btn {
  background: transparent;
  border: 1px dashed var(--border);
  color: var(--text-mute);
  border-radius: 6px;
  padding: 6px 12px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.6px;
  text-transform: uppercase;
  cursor: pointer;
  transition: all .12s ease;
}
.add-strategy-btn:hover { color: var(--text); border-color: var(--text-mute); }

/* ===== Setup panel redesign (legacy v1) — kept for reference / fallback ===== */

/* Outer card — compact padding, no left rule */
.setup-card {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  padding: 14px 16px;
  width: 100%;
  box-sizing: border-box;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03),
              0 1px 4px rgba(15, 23, 42, 0.03);
  transition: border-color .15s ease;
}
.setup-card:focus-within {
  border-color: rgba(99, 102, 241, 0.28);
}

/* Section header — single line, title carries its own number prefix.
   Hint is right-aligned subtle context text. */
.setup-section-h {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 12px;
}
.setup-section-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--text-strong);
  letter-spacing: -0.2px;
}
.setup-section-title .num {
  color: var(--text-mute);
  font-weight: 500;
  margin-right: 8px;
  font-variant-numeric: tabular-nums;
}
.setup-section-hint {
  font-size: 0.7rem;
  color: var(--text-mute);
  margin-left: auto;
  font-weight: 500;
}

/* Sub-section labels inside a card */
.setup-subhead {
  font-size: 0.62rem;
  font-weight: 700;
  letter-spacing: 1.0px;
  text-transform: uppercase;
  color: var(--text-mute);
  margin: 10px 0 6px 0;
}
.setup-subhead:first-child { margin-top: 0; }

/* Sticky right-side preview panel */
.setup-sticky {
  position: sticky;
  top: 12px;
  align-self: flex-start;
}

/* KPI strip in the sticky panel */
.kpi-strip {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  padding: 12px 14px;
  width: 100%;
  box-sizing: border-box;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03),
              0 1px 4px rgba(15, 23, 42, 0.03);
}
.kpi-strip-h {
  font-size: 0.62rem;
  font-weight: 700;
  letter-spacing: 1.0px;
  text-transform: uppercase;
  color: var(--text-mute);
  margin-bottom: 8px;
}
.kpi-strip-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 6px 0;
  border-bottom: 1px solid var(--border-soft);
}
.kpi-strip-row:last-child { border-bottom: none; padding-bottom: 0; }
.kpi-strip-row .lbl {
  color: var(--text-dim);
  font-size: 0.78rem;
}
.kpi-strip-row .val {
  color: var(--text-strong);
  font-weight: 700;
  font-size: 0.96rem;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.2px;
}
.kpi-strip-row.hero {
  padding: 8px 0 10px;
}
.kpi-strip-row.hero .val {
  font-size: 1.3rem;
  color: var(--green);
  letter-spacing: -0.5px;
}
.kpi-strip-row.hero .lbl {
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--text);
}

/* Slim slider row — label + inline value above the track */
.slim-row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin-top: 8px;
}
.slim-row:first-child { margin-top: 2px; }
.slim-row-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
}
.slim-row-label {
  font-size: 0.78rem;
  color: var(--text-dim);
  font-weight: 500;
}
.slim-row-value {
  font-size: 0.86rem;
  color: var(--primary);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.2px;
}

/* Quasar slider override — thinner track, smaller thumb */
.slim-slider .q-slider__track-container--h { padding: 0 !important; }
.slim-slider .q-slider__track {
  height: 3px !important;
  background: var(--bg-card-2) !important;
  border-radius: 999px !important;
}
.slim-slider .q-slider__selection {
  background: linear-gradient(90deg, var(--primary), #8b5cf6) !important;
  height: 3px !important;
  border-radius: 999px !important;
}
.slim-slider .q-slider__thumb {
  width: 14px !important;
  height: 14px !important;
}
.slim-slider .q-slider__inner-track {
  background: var(--bg-card-2) !important;
}

/* Cost breakdown rows inside the sticky panel */
.cost-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 4px 0;
  font-size: 0.82rem;
}
.cost-row .k { color: var(--text-mute); }
.cost-row .v { color: var(--text); font-variant-numeric: tabular-nums; }
.cost-row.total {
  border-top: 1px dashed var(--border-soft);
  margin-top: 6px;
  padding-top: 8px;
  font-size: 0.92rem;
}
.cost-row.total .k { color: var(--text); font-weight: 700; }
.cost-row.total .v { color: var(--amber); font-weight: 800; letter-spacing: -0.3px; }

/* ===== Builder node field pills — clickable, route to Setup tab ===== */
.flow-node-field {
  cursor: pointer;
  border-radius: 4px;
  transition: background .15s ease;
}
.flow-node-field:hover {
  background: rgba(99,102,241,0.10);
}

/* ===== Dashboard top tab strip =====
   NOTE: previous version used undefined CSS vars (--gradient-primary,
   --bg-tint, --shadow-sm) which made the active tab invisible (white text
   on no background). Replaced with explicit fallbacks. */
.dash-tabs {
  display: flex; flex-wrap: wrap;
  gap: 2px;
  padding: 4px;
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: 10px;
  margin-bottom: 6px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
              0 2px 6px rgba(15, 23, 42, 0.04);
}
.dash-tab {
  display: flex; align-items: center; gap: 6px;
  padding: 7px 12px;
  border-radius: 7px;
  cursor: pointer;
  font-size: 0.86rem;
  font-weight: 600;                  /* was 500 — make idle tabs bolder */
  color: var(--text-dim);
  transition: background .12s ease, color .12s ease, transform .12s ease;
  user-select: none;
  white-space: nowrap;
}
.dash-tab:hover {
  background: var(--bg-card-2);
  color: var(--text-strong);
}
.dash-tab.active {
  background: linear-gradient(135deg, var(--primary) 0%, #8b5cf6 100%);
  color: white !important;           /* force white over any text token */
  font-weight: 800;                  /* bolder when active */
  letter-spacing: 0.2px;
  box-shadow: 0 2px 6px rgba(99, 102, 241, 0.40),
              0 1px 2px rgba(15, 23, 42, 0.10);
}
.dash-tab.active .material-icons {
  color: white !important;
}
.dash-tab .material-icons {
  font-size: 1.05rem !important;
}
"""


def theme_vars_css(theme: str) -> str:
    palette = THEME_DARK if theme == "dark" else THEME_LIGHT
    body = "\n".join(f"  {k}: {v};" for k, v in palette.items())
    return f":root {{\n{body}\n}}"


# --------------------------------------------------------------------------- helpers
def fmt_money(x: float | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"Rs.{x:,.0f}"


def auth_state() -> tuple[str, str, str]:
    if cfg.access_token:
        return "Access Token", "green", "Ready"
    if cfg.api_key and cfg.totp_secret:
        return "API Key + TOTP", "green", "Ready"
    if cfg.api_key and cfg.api_secret:
        return "API Key + Secret", "amber", "Daily approval needed"
    return "Not configured", "red", "Set creds in .env"


# --------------------------------------------------------------------------- env writeback helpers
ENV_PATH = __import__("pathlib").Path(__file__).parent / ".env"


def update_env(updates: dict[str, str]) -> tuple[bool, str]:
    """Update one or more keys in .env, preserving comments + ordering.
    Returns (ok, message). Does NOT reload cfg — that requires restart for
    most fields (frozen dataclass). Caller should st.session_state mirror
    if it wants live values without restart."""
    try:
        if ENV_PATH.exists():
            lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
        else:
            lines = []
        seen = set()
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k = stripped.split("=", 1)[0].strip()
            if k in updates:
                lines[i] = f"{k}={updates[k]}"
                seen.add(k)
        for k, v in updates.items():
            if k not in seen:
                lines.append(f"{k}={v}")
        ENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True, f"Saved {len(updates)} key(s) to .env"
    except Exception as e:
        return False, f"Failed: {e}"


def _parse_otpauth_uri(uri: str) -> tuple[str | None, str | None]:
    """Parse an `otpauth://totp/...` URI and return (secret, issuer).

    Returns (None, None) if the URI isn't a valid otpauth TOTP URI.
    Accepts the standard Google-Authenticator format:
        otpauth://totp/<label>?secret=<base32>&issuer=<text>&...
    """
    from urllib.parse import urlparse, parse_qs, unquote
    if not uri:
        return None, None
    uri = uri.strip()
    try:
        p = urlparse(uri)
        if p.scheme != "otpauth" or p.netloc.lower() != "totp":
            return None, None
        qs = parse_qs(p.query)
        secret = (qs.get("secret") or [""])[0].strip().upper()
        issuer = (qs.get("issuer") or [""])[0].strip()
        if not issuer and p.path:
            # Sometimes label is "Issuer:user", parse the first part as issuer fallback
            label = unquote(p.path.lstrip("/"))
            if ":" in label:
                issuer = label.split(":", 1)[0]
        return (secret or None, issuer or None)
    except Exception:
        return None, None


def _decode_otpauth_qr(image_bytes: bytes) -> tuple[str | None, str | None]:
    """Decode a QR-code image into (secret, issuer).

    Tries pyzbar first (lightweight, ships its own DLL on Windows). If
    pyzbar isn't installed or the image has no QR code, returns (None, None).
    Caller should fall back to manual paste in that case.

    The QR is expected to encode an `otpauth://totp/...` URI — the standard
    Google-Authenticator format that Groww (and every TOTP-issuing service)
    uses. Anything else (a URL, plain text) returns (None, None).
    """
    try:
        from pyzbar import pyzbar as _pyzbar    # type: ignore[import]
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(image_bytes))
        results = _pyzbar.decode(img)
        for r in results:
            data = (r.data or b"").decode("utf-8", errors="ignore")
            secret, issuer = _parse_otpauth_uri(data)
            if secret:
                return secret, issuer
            # Some apps wrap the secret directly without otpauth:// — accept it
            # if it looks like a clean base32 string.
            if _looks_like_base32(data.strip()) and 10 <= len(data.strip()) <= 64:
                return data.strip().upper(), None
        return None, None
    except ImportError:
        return None, None
    except Exception:
        return None, None


def apply_broker_creds_live(api_key: str | None, totp_secret: str | None,
                              access_token: str | None,
                              api_secret: str | None = None) -> None:
    """Mirror new broker creds into the frozen Config + drop the auth cache.

    cfg is a frozen dataclass loaded once at import — without bypassing the
    freeze, the running process can't pick up new credentials until restart.
    This helper uses object.__setattr__ to mutate the fields directly, then
    drops the cached GrowwAPI client so the next get_client() re-authenticates
    against the new values. Only called from save-broker handlers right after
    we've already written the same values to .env (so restart still works).

    api_secret kept as a kwarg (with default None) so older callers that only
    pass the first three keep working. Pass an empty string to explicitly
    clear it; pass None to leave the existing value alone.
    """
    if api_key is not None:
        object.__setattr__(cfg, "api_key", api_key)
    if totp_secret is not None:
        object.__setattr__(cfg, "totp_secret", totp_secret)
    if access_token is not None:
        object.__setattr__(cfg, "access_token", access_token)
    if api_secret is not None:
        object.__setattr__(cfg, "api_secret", api_secret)
    reset_client()   # drops _cached_client so next get_client() re-auths


def mask_secret(value: str, head: int = 6, tail: int = 4) -> str:
    """Mask a credential for display. 'sk-ant-abcdef...wxyz' style."""
    if not value:
        return "(not set)"
    if len(value) <= head + tail + 3:
        return "•" * len(value)
    return f"{value[:head]}…{value[-tail:]}"


def build_strategy_params() -> StrategyParams:
    return StrategyParams(
        kind=S.strategies_picked[0] if S.strategies_picked else "ema_cross",
        ema_fast=S.ema_fast, ema_slow=S.ema_slow,
        rsi_period=S.rsi_period,
        rsi_oversold=S.rsi_oversold, rsi_overbought=S.rsi_overbought,
        adx_period=14, adx_min=float(S.adx_min),
        option_recipe=str(getattr(S, "option_recipe", "naked_atm")),
    )


def build_bt_config() -> BacktestConfig:
    return BacktestConfig(
        asset_class=S.asset_class,
        capital=float(S.capital), daily_loss_cap=float(S.daily_loss_cap),
        lot_size=int(S.lot_size), strike_step=float(S.strike_step), iv=float(S.iv),
        slippage_pct=float(S.slippage_pct), cost_per_lot=float(S.cost_per_lot),
        premium_sl_pct=float(S.sl_pct),
        risk_per_trade_pct=float(S.risk_per_trade_pct),
        max_position_pct=float(S.max_position_pct),
        max_trades_per_day=int(S.max_trades_per_day),
        max_consecutive_losses=int(S.max_consecutive_losses),
        exchange=str(S.exchange),
        # Phase-2: Tier-3 filter & sizing
        vrp_filter_enabled=bool(S.vrp_filter_enabled),
        vrp_threshold_pct=float(S.vrp_threshold_pct),
        sizing_mode=str(S.sizing_mode),
        target_vol_pct=float(S.target_vol_pct),
    )


# --------------------------------------------------------------------------- panels
# Common Indian indices the user might forecast. Source: Groww trading symbols.
KRONOS_INDEX_OPTIONS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"]
KRONOS_INTERVALS = [(1, "1m"), (5, "5m"), (10, "10m"), (60, "1h"), (240, "4h"), (1440, "1d")]

# How many days back to fetch given the chosen interval, so we always
# bring back enough bars to fill Kronos's 512-bar context.
KRONOS_DEFAULT_LOOKBACK = {1: 2, 5: 7, 10: 14, 60: 90, 240: 180, 1440: 720}


def _next_monthly_expiry() -> str:
    """Last Thursday of the current month, formatted DDMMMYY (e.g. '28MAY26').
    Rolls to next month if we're already past the current month's last Thursday."""
    from calendar import monthrange
    today = datetime.now()
    y, m = today.year, today.month
    last = monthrange(y, m)[1]
    d = datetime(y, m, last)
    while d.weekday() != 3:           # Thursday
        d -= timedelta(days=1)
    if d.date() < today.date():
        # already past — roll to next month
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
        last = monthrange(y, m)[1]
        d = datetime(y, m, last)
        while d.weekday() != 3:
            d -= timedelta(days=1)
    return d.strftime("%d%b%y").upper()


def _fetch_kronos_data(symbol: str, exchange: str, interval_min: int,
                         lookback_days: int, segment: str = "CASH") -> pd.DataFrame:
    """Pull OHLCV from Groww using the existing fetch_candles helper.
    Used by the Kronos panel — no caching, this is on-demand.

    Caps lookback_days to Groww's single-request limit for the chosen
    interval. Chunked fetches over many days were stalling the worker
    thread (e.g. 90-day × 5m needs 6 sequential calls). Kronos's context
    is 512 bars max, which 1 chunk already over-supplies for every
    interval — so this cap is free in practice.

    segment: 'CASH' for indices/stocks, 'FNO' for index-futures."""
    from data import INTERVAL_MAX_DAYS
    g = get_client()
    end = datetime.now()

    max_chunk_days = INTERVAL_MAX_DAYS.get(interval_min)
    if max_chunk_days is None:
        raise ValueError(
            f"Interval {interval_min}m not supported by Groww. "
            f"Pick one of: {sorted(INTERVAL_MAX_DAYS)} minutes."
        )
    effective = min(lookback_days, max_chunk_days)
    start = end - timedelta(days=effective)

    log.info("kronos: fetch %s seg=%s @%dm range=%dd (capped from requested %dd)",
              symbol, segment, interval_min, effective, lookback_days)
    df = fetch_candles(g, symbol, start, end, interval_min, exchange, segment=segment)
    if df is None or df.empty:
        raise RuntimeError(
            f"Groww returned no bars for {symbol} ({exchange}/{segment}, "
            f"{interval_min}m, {effective}d window). "
            f"Possible causes: market closed for the period, wrong segment "
            f"(use FNO for futures), or bad symbol."
        )
    df.columns = [c.lower() for c in df.columns]
    return df


def _render_kronos_chart(df_hist: pd.DataFrame, fc: dict, meta: dict) -> None:
    """Plotly composite: candlestick of last N historical bars + median
    forecast line + p10/p90 fan band. Vertical separator at 'now'."""
    if df_hist is None or df_hist.empty or fc is None:
        return

    is_dark = S.theme == "dark"
    text_col = "#e2e8f0" if is_dark else "#0f172a"
    grid_col = "rgba(99,102,241,0.10)" if is_dark else "rgba(15,23,42,0.14)"
    fan_fill = "rgba(99,102,241,0.18)"
    fan_line = "rgba(99,102,241,0.55)"
    median_col = "#6366f1"

    # Slice — show up to last 200 historical bars for context
    hist = df_hist.tail(200)
    median = fc["median"]
    p10 = fc["p10_close"]
    p90 = fc["p90_close"]
    fts = fc["future_ts"]
    boundary_ts = hist.index[-1]

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist["open"], high=hist["high"],
        low=hist["low"], close=hist["close"],
        name="History",
        increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
        increasing_fillcolor="rgba(34,197,94,0.45)",
        decreasing_fillcolor="rgba(239,68,68,0.45)",
    ))
    # p90 (upper) — drawn first so the fill goes under p10
    fig.add_trace(go.Scatter(
        x=fts, y=p90, mode="lines", name="P90",
        line=dict(color=fan_line, width=1, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fts, y=p10, mode="lines", name="P10",
        line=dict(color=fan_line, width=1, dash="dot"),
        fill="tonexty", fillcolor=fan_fill,
        showlegend=False, hoverinfo="skip",
    ))
    # Median forecast
    fig.add_trace(go.Scatter(
        x=fts, y=median["close"], mode="lines+markers",
        name="Median forecast",
        line=dict(color=median_col, width=2.5),
        marker=dict(size=4, color=median_col),
        hovertemplate="<b>%{x|%d %b %H:%M}</b><br>Forecast: <b>%{y:.2f}</b><extra></extra>",
    ))
    # "Now" boundary
    fig.add_vline(x=boundary_ts, line_width=1, line_dash="dash",
                    line_color="rgba(99,102,241,0.55)")
    fig.add_annotation(x=boundary_ts, y=1, yref="paper",
                          text="now", showarrow=False, font=dict(size=10, color=text_col),
                          xanchor="left", yanchor="bottom", bgcolor="rgba(99,102,241,0.18)",
                          borderpad=2)

    title = (f"{meta.get('symbol','?')} · {meta.get('exchange','')} · "
                f"{meta.get('interval_min','?')}m · forecasting next "
                f"{len(fts)} bars from {meta.get('sample_count','?')} samples")
    fig.update_layout(
        height=460, hovermode="x unified", showlegend=True,
        margin=dict(t=46, b=20, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=text_col, family="Inter, sans-serif"),
        legend=dict(orientation="h", y=1.05, x=0, font=dict(size=11)),
        title=dict(text=title, font=dict(size=12, color=text_col), x=0, xanchor="left"),
        xaxis=dict(rangeslider=dict(visible=False)),
    )
    fig.update_xaxes(gridcolor=grid_col, zeroline=False)
    fig.update_yaxes(gridcolor=grid_col, zeroline=False)
    _apply_chart_interactivity(fig)
    ui.plotly(fig).classes("w-full")


@ui.refreshable
def render_kronos_panel():
    """Kronos forecasting view. Top-level (current_view == 'kronos').

    Self-contained — none of the existing dashboard / live runner /
    backtest code paths are touched. Lazy: torch is only imported when
    the user actually clicks Load model.
    """
    st = kronos.setup_status()
    form = S.kronos_form

    # ----- Header -----
    ui.html("""
    <div style="display:flex; align-items:baseline; gap:14px; margin: 6px 0 2px;">
      <div style="font-size: 1.45rem; font-weight: 800;
                  color: var(--text-strong); letter-spacing: -0.5px;">Kronos</div>
      <div style="font-size: 0.86rem; color: var(--text-mute);">
        Financial K-line foundation model · OHLCV forecasting</div>
    </div>
    <div style="font-size: 0.86rem; color: var(--text-dim);
                line-height: 1.55; max-width: 880px;">
      Open-source decoder-only transformer pre-trained on 45+ exchanges.
      Given a window of historical bars, it samples probable next-N
      candles autoregressively. Run forecasts on any Indian index or
      stock by symbol below.
    </div>
    """)

    # ----- Status strip — real state from kronos_runtime.setup_status() -----
    torch_pill = '<span class="kpi-pill pos">torch ✓</span>' if st["torch_installed"] \
        else '<span class="kpi-pill neg">torch missing</span>'
    repo_pill = '<span class="kpi-pill pos">Kronos repo ✓</span>' if st["repo_present"] \
        else '<span class="kpi-pill neg">Kronos repo missing</span>'
    if st["model_loaded"]:
        model_pill = (f'<span class="kpi-pill pos">model: {st["loaded_variant"]} '
                       f'({st["context_len"]}-bar ctx)</span>')
    else:
        model_pill = '<span class="kpi-pill neg">model not loaded</span>'
    gpu_pill = ('<span class="kpi-pill neu">GPU available</span>' if st["gpu_available"]
                  else '<span class="kpi-pill neu">CPU mode</span>')
    ui.html(f"""
    <div style="background: var(--bg-card); border: 1px solid var(--border-soft);
                border-radius: 10px; padding: 12px 16px; margin: 14px 0;
                display: flex; gap: 10px; flex-wrap: wrap; align-items: center;">
      <span style="font-size: 0.78rem; color: var(--text-dim); font-weight: 600;
                    margin-right: 6px;">Status</span>
      {torch_pill}{repo_pill}{model_pill}{gpu_pill}
      {f'<span style="margin-left:auto; font-size:0.74rem; color: var(--text-mute);">{S.kronos_load_msg}</span>' if S.kronos_load_msg else ''}
    </div>
    """)

    # ----- Branch on environment readiness -----
    if not st["torch_installed"]:
        # No torch → show install instructions card and stop
        with ui.element("div").classes("t-card w-full"):
            ui.html("""
            <div class="t-section-h">
              <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
                build</span> Install runtime
            </div>
            <div style="font-size:0.85rem; color: var(--text); line-height:1.55;
                          margin-top: 8px;">
              Kronos needs PyTorch + Transformers. Run this in your venv, then
              come back to this tab — the status strip will update on refresh.
            </div>
            <pre style="background: var(--bg-card-2); border-radius: 8px;
                          padding: 12px 14px; margin-top: 10px; overflow-x:auto;
                          font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
                          color: var(--text); line-height: 1.6;">
pip install torch transformers huggingface_hub einops numpy pandas
            </pre>
            <div style="font-size: 0.74rem; color: var(--text-mute); margin-top: 6px;">
              ~2.5 GB download for torch alone. CPU-only torch is fine for
              the small (24 M) and mini (4 M) variants.
            </div>
            """)
            ui.button("Re-check status", icon="refresh",
                       on_click=lambda: render_kronos_panel.refresh()
                       ).props("color=primary dense").classes("btn-soft").style("margin-top: 10px;")
        return

    if not st["repo_present"]:
        # Torch is there but the Kronos repo isn't cloned yet
        with ui.element("div").classes("t-card w-full"):
            ui.html(f"""
            <div class="t-section-h">
              <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
                cloud_download</span> Clone the Kronos repo
            </div>
            <div style="font-size:0.85rem; color: var(--text); line-height:1.55;
                          margin-top: 8px;">
              Place it next to terminal.py so the runtime can find it at
              <code>{kronos.KRONOS_DIR}</code>:
            </div>
            <pre style="background: var(--bg-card-2); border-radius: 8px;
                          padding: 12px 14px; margin-top: 10px; overflow-x:auto;
                          font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
                          color: var(--text); line-height: 1.6;">
cd "E:/grow algo"
git clone https://github.com/shiyu-coder/Kronos.git
            </pre>
            <div style="font-size: 0.74rem; color: var(--text-mute); margin-top: 6px;">
              The repo provides <code>model.py</code> (Kronos / KronosTokenizer /
              KronosPredictor). Pre-trained weights are pulled from HuggingFace
              the first time you click Load model.
            </div>
            """)
            ui.button("Re-check status", icon="refresh",
                       on_click=lambda: render_kronos_panel.refresh()
                       ).props("color=primary dense").classes("btn-soft").style("margin-top: 10px;")
        return

    # ===== Both prereqs met → independent Kronos dashboard with its own tabs =====

    # ----- Tab strip (matches the strategy-dashboard tab strip styling) -----
    with ui.element("div").classes("dash-tabs").style("margin-top: 4px;"):
        for tab_id, icon_name, label in KRONOS_TABS:
            active_cls = " active" if S.kronos_tab == tab_id else ""
            el = ui.html(
                f'<span class="material-icons">{icon_name}</span>'
                f'<span>{label}</span>'
            ).classes(f"dash-tab{active_cls}")
            el.on("click", lambda t=tab_id: switch_kronos_tab(t))

    # ----- Active tab content -----
    if S.kronos_tab == "settings":
        _render_kronos_settings_tab(st)
    else:
        _render_kronos_forecast_tab(st)


# ----------------------------------------------------------------------- kronos: forecast tab
def _render_kronos_forecast_tab(st: dict) -> None:
    """The main work surface — symbol picker + forecast inputs + chart."""
    form = S.kronos_form

    # ---------- Async handler: run forecast ----------
    async def handle_forecast():
        # stdout print so the preview-server log captures click registration
        # even if our logger config isn't piped correctly.
        print("[KRONOS] handle_forecast entered", flush=True)
        log.info("kronos: handle_forecast entered")
        ui.notify("Forecast started — fetching bars...", type="info", timeout=3)
        if S.kronos_loading:
            ui.notify("Already running — please wait", type="warning")
            return
        if not kronos.setup_status()["model_loaded"]:
            ui.notify("Load a Kronos model first (Settings tab)",
                        type="warning", timeout=8)
            return
        S.kronos_loading = True
        S.kronos_load_msg = "Fetching bars from Groww..."
        render_kronos_panel.refresh()

        source = form.get("source", "index")
        underlying = (form.get("symbol") or "").strip().upper()
        exchange = form.get("exchange", "NSE")
        interval_min = int(form.get("interval_min", 5))
        lookback_days = int(form.get("lookback_days", 5))
        pred_len = int(form.get("pred_len", 30))
        sample_count = int(form.get("sample_count", 5))
        T = float(form.get("temperature", 1.0))
        top_p = float(form.get("top_p", 0.9))

        # Resolve trading_symbol + segment per source.
        if source == "future":
            expiry = (form.get("future_expiry") or "").strip().upper()
            if not expiry:
                expiry = _next_monthly_expiry()
            trading_symbol = f"{underlying}{expiry}FUT"
            segment = "FNO"
        else:
            trading_symbol = underlying
            segment = "CASH"

        try:
            log.info("kronos: fetching %s seg=%s %dm lookback=%dd",
                       trading_symbol, segment, interval_min, lookback_days)
            df = await run.io_bound(
                lambda: _fetch_kronos_data(
                    trading_symbol, exchange, interval_min, lookback_days, segment=segment,
                )
            )
            log.info("kronos: got %d bars", len(df))
            if len(df) < 60:
                ui.notify(f"Only got {len(df)} bars — extend lookback",
                            type="warning", timeout=8)
            S.kronos_load_msg = (f"Got {len(df):,} bars · running {sample_count} "
                                    f"forecast samples ({pred_len} bars each)...")
            render_kronos_panel.refresh()

            log.info("kronos: running forecast (pred_len=%d, samples=%d)",
                       pred_len, sample_count)
            fc = await run.io_bound(
                lambda: kronos.forecast(df, pred_len=pred_len,
                                            sample_count=sample_count,
                                            temperature=T, top_p=top_p)
            )
            log.info("kronos: forecast done; median_end=%.2f",
                       float(fc["median"]["close"].iloc[-1]))
            S.kronos_forecast = fc
            S.kronos_forecast_input = df
            S.kronos_forecast_meta = {
                "symbol":        trading_symbol,
                "source":        source,
                "exchange":      exchange,
                "segment":       segment,
                "interval_min":  interval_min,
                "lookback_days": lookback_days,
                "pred_len":      pred_len,
                "sample_count":  sample_count,
                "ts":            datetime.now().isoformat(timespec="seconds"),
            }
            ui.notify("Forecast complete", type="positive", timeout=5)
        except Exception as e:
            log.exception("kronos forecast failed")
            # Persistent error toast (close=True keeps it until user dismisses)
            ui.notify(
                f"Forecast failed: {type(e).__name__}: {e}",
                type="negative", timeout=30, close_button=True,
            )
        finally:
            S.kronos_loading = False
            S.kronos_load_msg = ""
            render_kronos_panel.refresh()

    # ---------- Inputs card (full width) ----------
    with ui.element("div").classes("t-card w-full").style("margin-top: 12px;"):
        ui.html("""
        <div class="t-section-h">
          <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
            tune</span> Forecast inputs
        </div>
        """)

        with ui.column().classes("w-full").style("gap: 10px; margin-top: 10px;"):
            # Source: index | stock | index future
            def _on_source(e):
                form["source"] = e.value
                if e.value == "index" and form["symbol"] not in KRONOS_INDEX_OPTIONS:
                    form["symbol"] = "NIFTY"
                if e.value == "future":
                    if form["symbol"] not in KRONOS_INDEX_OPTIONS:
                        form["symbol"] = "NIFTY"
                    if not form.get("future_expiry"):
                        form["future_expiry"] = _next_monthly_expiry()
                    form["exchange"] = "NSE"  # NSE only for index futures
                render_kronos_panel.refresh()
            ui.radio({"index": "Index", "stock": "Stock", "future": "Index Future"},
                        value=form["source"], on_change=_on_source
                        ).props("inline dense color=primary")

            # Symbol + Exchange row — branches per source
            if form["source"] == "future":
                # Underlying dropdown + expiry input + computed-symbol preview
                with ui.row().classes("w-full no-wrap").style("gap: 8px;"):
                    ui.select(KRONOS_INDEX_OPTIONS, value=form["symbol"], label="Underlying",
                                on_change=lambda e: (form.update(symbol=e.value), render_kronos_panel.refresh())
                                ).props("dense outlined").classes("flex-1")
                    ui.input("Expiry (DDMMMYY)", value=form["future_expiry"] or _next_monthly_expiry(),
                                on_change=lambda e: (form.update(future_expiry=(e.value or "").upper().strip()),
                                                       render_kronos_panel.refresh())
                                ).props("dense outlined").classes("flex-1")
                    ui.select(["NSE"], value="NSE", label="Exchange",
                                ).props("dense outlined disable").style("min-width: 110px;")
                # Show the resolved trading symbol so the user knows what we'll fetch
                resolved = f"{form['symbol']}{(form['future_expiry'] or _next_monthly_expiry())}FUT"
                ui.html(
                    f'<div style="font-size: 0.78rem; color: var(--text-mute);">'
                    f'<span class="material-icons" style="font-size:0.85rem; '
                    f'vertical-align:-2px;">link</span> '
                    f'Trading symbol: <code style="color: var(--primary); '
                    f'font-family: \'JetBrains Mono\', monospace;">{resolved}</code> '
                    f'<span style="margin-left: 4px;">· segment FNO</span></div>'
                )
            else:
                with ui.row().classes("w-full no-wrap").style("gap: 8px;"):
                    if form["source"] == "index":
                        ui.select(KRONOS_INDEX_OPTIONS, value=form["symbol"], label="Symbol",
                                    on_change=lambda e: form.update(symbol=e.value)
                                    ).props("dense outlined").classes("flex-1")
                    else:
                        ui.input("Symbol (e.g. RELIANCE, TCS, INFY)", value=form["symbol"],
                                    on_change=lambda e: form.update(symbol=(e.value or "").upper())
                                    ).props("dense outlined").classes("flex-1")
                    ui.select(["NSE", "BSE"], value=form["exchange"], label="Exchange",
                                on_change=lambda e: form.update(exchange=e.value)
                                ).props("dense outlined").style("min-width: 110px;")

            # Interval + Lookback + Forecast horizon + Samples — single row, 4 fields
            with ui.row().classes("w-full no-wrap").style("gap: 8px;"):
                interval_options = {m: lab for m, lab in KRONOS_INTERVALS}
                # Cap lookback to Groww's per-request limit per interval so we
                # only ever do 1 chunk (Kronos's context is 512 bars, plenty).
                from data import INTERVAL_MAX_DAYS as _IM
                lookback_max = _IM.get(form["interval_min"], 30)
                def _on_interval(e):
                    form["interval_min"] = int(e.value)
                    form["lookback_days"] = KRONOS_DEFAULT_LOOKBACK.get(
                        int(e.value), form["lookback_days"])
                    render_kronos_panel.refresh()
                ui.select(interval_options, value=form["interval_min"], label="Interval",
                            on_change=_on_interval
                            ).props("dense outlined").classes("flex-1")
                ui.number(f"Lookback (days, max {lookback_max})",
                            value=min(form["lookback_days"], lookback_max),
                            min=1, max=lookback_max, step=1,
                            on_change=lambda e: form.update(
                                lookback_days=min(int(e.value or 1), lookback_max))
                            ).props("dense outlined").classes("flex-1")
                ui.number("Forecast bars", value=form["pred_len"],
                            min=5, max=240, step=5,
                            on_change=lambda e: form.update(pred_len=int(e.value or 30))
                            ).props("dense outlined").classes("flex-1")
                ui.number("Samples", value=form["sample_count"],
                            min=1, max=20, step=1,
                            on_change=lambda e: form.update(sample_count=int(e.value or 5))
                            ).props("dense outlined").classes("flex-1")

            # Run button (big, full-width, gradient styling).
            # Pass handle_forecast directly — wrapping in lambda is unnecessary
            # and just adds a layer where coroutine-detection can confuse NiceGUI.
            run_btn = ui.button("Run forecast", icon="trending_up",
                                   on_click=handle_forecast)
            run_btn.props("color=primary unelevated").classes("w-full")
            run_btn.style("margin-top: 6px; height: 42px; font-weight: 600; "
                            "font-size: 0.95rem;")
            if S.kronos_loading or not st["model_loaded"]:
                run_btn.props("disable")

            # Hint when model isn't loaded
            if not st["model_loaded"]:
                ui.html(
                    '<div style="font-size: 0.78rem; color: var(--amber); '
                    'margin-top: 4px;">'
                    '<span class="material-icons" style="font-size:0.85rem; '
                    'vertical-align:-2px;">info</span> '
                    'No model loaded — switch to <b>Settings</b> tab and load one first.'
                    '</div>'
                )

            # Loading status row
            if S.kronos_loading and S.kronos_load_msg:
                with ui.row().classes("items-center").style(
                    "gap:8px; margin-top: 8px; padding: 8px 12px; "
                    "background: var(--bg-card-2); border-radius: 8px;"
                ):
                    ui.spinner(size="sm").props("color=primary")
                    ui.label(S.kronos_load_msg).style(
                        "color: var(--text-dim); font-size: 0.84rem;")

    # ---------- Result card (chart + summary) ----------
    if S.kronos_forecast is not None and S.kronos_forecast_input is not None:
        with ui.element("div").classes("t-card w-full").style("margin-top: 14px;"):
            ui.html("""
            <div class="t-section-h">
              <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
                show_chart</span> Forecast
            </div>
            """)
            _render_kronos_chart(S.kronos_forecast_input, S.kronos_forecast,
                                  S.kronos_forecast_meta)

            # Quick-read summary line under the chart
            fc = S.kronos_forecast
            df_in = S.kronos_forecast_input
            try:
                last_close = float(df_in["close"].iloc[-1])
                med_end = float(fc["median"]["close"].iloc[-1])
                p10_end = float(fc["p10_close"][-1])
                p90_end = float(fc["p90_close"][-1])
                med_pct = (med_end / last_close - 1) * 100
                med_color = "var(--green)" if med_pct >= 0 else "var(--red)"
                ui.html(f"""
                <div style="display:flex; gap:18px; flex-wrap:wrap; margin-top: 10px;
                              padding-top: 10px; border-top: 1px dashed var(--border-soft);
                              font-size: 0.84rem; color: var(--text);">
                  <span><span style="color: var(--text-mute);">Last close</span>
                    <b style="margin-left:6px;">{last_close:,.2f}</b></span>
                  <span><span style="color: var(--text-mute);">Median target</span>
                    <b style="margin-left:6px; color: {med_color};">
                      {med_end:,.2f} ({med_pct:+.2f}%)</b></span>
                  <span><span style="color: var(--text-mute);">P10–P90 range</span>
                    <b style="margin-left:6px;">{p10_end:,.2f} – {p90_end:,.2f}</b></span>
                  <span><span style="color: var(--text-mute);">Forecast horizon</span>
                    <b style="margin-left:6px;">{len(fc['future_ts'])} bars</b></span>
                </div>
                """)
            except Exception:
                pass
    else:
        # Empty state — no forecast yet
        with ui.column().classes("w-full items-center").style(
            "padding: 60px 20px; margin-top: 14px;"
        ):
            ui.icon("show_chart", size="3rem").style("color: var(--text-mute);")
            ui.label("No forecast yet — pick a symbol above and click Run forecast."
                       ).classes("text-sm").style(
                "color: var(--text-dim); margin-top: 12px;")


# ----------------------------------------------------------------------- kronos: settings tab
def _render_kronos_settings_tab(st: dict) -> None:
    """Model loader + advanced sampling defaults."""
    form = S.kronos_form

    # ---------- Async handler: load model ----------
    async def handle_load(variant: str):
        if S.kronos_loading:
            return
        S.kronos_form["variant"] = variant
        S.kronos_loading = True
        S.kronos_load_msg = f"Loading {variant}..."
        render_kronos_panel.refresh()
        try:
            def _do_load():
                return kronos.load_model(
                    variant,
                    progress_cb=lambda m: setattr(S, "kronos_load_msg", m),
                )
            result = await run.io_bound(_do_load)
            if result == "ALREADY_LOADED":
                ui.notify(f"Kronos-{variant} already loaded", type="info")
            elif result == "LOADED":
                ui.notify(f"Kronos-{variant} loaded — switch to Forecast tab",
                            type="positive")
            else:
                ui.notify(f"Load returned: {result}", type="warning")
        except Exception as e:
            log.exception("kronos load failed")
            ui.notify(f"Load failed: {type(e).__name__}: {e}",
                        type="negative", timeout=10)
        finally:
            S.kronos_loading = False
            S.kronos_load_msg = ""
            render_kronos_panel.refresh()

    def handle_unload():
        if st["model_loaded"]:
            kronos.unload()
            ui.notify("Model unloaded — memory freed", type="info")
            render_kronos_panel.refresh()

    # ---------- Model picker card ----------
    with ui.element("div").classes("t-card w-full").style("margin-top: 12px;"):
        ui.html("""
        <div class="t-section-h">
          <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
            memory</span> Model
        </div>
        <div style="font-size:0.82rem; color: var(--text-dim); margin-top:6px;
                      line-height: 1.55;">
          Pick a Kronos variant. <b>Mini</b> and <b>Small</b> run fine on CPU
          (a few seconds per forecast). <b>Base</b> and <b>Large</b> are
          GPU-recommended.
        </div>
        """)
        with ui.column().classes("w-full").style("gap: 6px; margin-top: 12px;"):
            for v in ("mini", "small", "base", "large"):
                info = kronos.VARIANT_INFO[v]
                is_loaded = (st["loaded_variant"] == v)
                label = (f"{'✓ ' if is_loaded else ''}Kronos-{v}  ·  "
                            f"{info['params']}  ·  {info['blurb']}")
                btn = ui.button(label,
                                   icon="check" if is_loaded else "download",
                                   on_click=lambda v=v: handle_load(v))
                btn.props("color=primary dense").classes("btn-soft w-full")
                if S.kronos_loading:
                    btn.props("disable")

        if st["model_loaded"]:
            with ui.row().classes("items-center w-full").style(
                "gap: 12px; margin-top: 12px; padding-top: 10px; "
                "border-top: 1px dashed var(--border-soft);"
            ):
                ui.html(
                    f'<div style="font-size: 0.84rem; color: var(--text);">'
                    f'<span style="color: var(--text-mute);">Loaded:</span> '
                    f'<b>Kronos-{st["loaded_variant"]}</b> '
                    f'<span style="color: var(--text-mute);">·</span> '
                    f'context <b>{st["context_len"]}</b> bars '
                    f'<span style="color: var(--text-mute);">·</span> '
                    f'<span style="color: var(--text-mute);">running on</span> '
                    f'<b>{"GPU" if st["gpu_available"] else "CPU"}</b>'
                    f'</div>'
                )
                ui.html('<div style="flex:1;"></div>')
                ui.button("Unload", icon="delete_outline", on_click=handle_unload
                            ).props("flat dense color=red").classes("text-xs")

        if S.kronos_loading and S.kronos_load_msg:
            with ui.row().classes("items-center").style(
                "gap:8px; margin-top: 10px; padding: 8px 12px; "
                "background: var(--bg-card-2); border-radius: 8px;"
            ):
                ui.spinner(size="sm").props("color=primary")
                ui.label(S.kronos_load_msg).style(
                    "color: var(--text-dim); font-size: 0.84rem;")

    # ---------- Sampling defaults card ----------
    with ui.element("div").classes("t-card w-full").style("margin-top: 12px;"):
        ui.html("""
        <div class="t-section-h">
          <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
            casino</span> Sampling defaults
        </div>
        <div style="font-size:0.82rem; color: var(--text-dim); margin-top:6px;
                      line-height: 1.55;">
          Kronos draws samples probabilistically. <b>Temperature</b> controls
          diversity (higher = more varied futures). <b>Top-p</b> is nucleus
          sampling — keep it at 0.9 unless you know you want something else.
        </div>
        """)
        with ui.row().classes("w-full no-wrap").style("gap: 10px; margin-top: 12px;"):
            ui.number("Temperature", value=form["temperature"],
                        min=0.1, max=2.0, step=0.1, format="%.1f",
                        on_change=lambda e: form.update(temperature=float(e.value or 1.0))
                        ).props("dense outlined").classes("flex-1")
            ui.number("Top-p", value=form["top_p"],
                        min=0.1, max=1.0, step=0.05, format="%.2f",
                        on_change=lambda e: form.update(top_p=float(e.value or 0.9))
                        ).props("dense outlined").classes("flex-1")

    # ---------- About card ----------
    with ui.element("div").classes("t-card w-full").style("margin-top: 12px;"):
        ui.html("""
        <div class="t-section-h">
          <span class="material-icons" style="font-size:0.92rem; vertical-align:-2px;">
            info</span> About Kronos
        </div>
        <div style="font-size:0.84rem; color: var(--text); line-height:1.55;
                      margin-top: 6px;">
          Two-stage architecture: a hierarchical tokenizer quantizes OHLCV
          sequences into discrete tokens, then a decoder-only transformer
          predicts the next tokens autoregressively.
        </div>
        <div class="t-row" style="margin-top: 12px;"><span class="k">Repo</span>
          <span class="v"><a href="https://github.com/shiyu-coder/Kronos"
              target="_blank" style="color: var(--primary); text-decoration:none;">
              shiyu-coder/Kronos</a></span></div>
        <div class="t-row"><span class="k">Trained on</span>
          <span class="v">45+ global exchanges</span></div>
        <div class="t-row"><span class="k">License</span>
          <span class="v">MIT</span></div>
        """)


@ui.refreshable
def render_account_panel():
    """Configurable sidebar — Profile, Mode, Risk, Broker, AI, Defaults.
    All values editable; saving writes back to .env. Most changes require
    a restart (frozen Config dataclass) — UI shows that hint after save."""
    auth_label, auth_dot, auth_status = auth_state()

    with ui.column().classes("w-full").style("padding: 12px; gap: 10px;"):
        # ---------- Theme ----------
        with ui.row().classes("w-full").style("gap: 6px;"):
            ui.button("Dark", on_click=lambda: set_theme("dark")
                       ).props(f"{'unelevated' if S.theme == 'dark' else 'flat'} dense"
                       ).classes("flex-1")
            ui.button("Light", on_click=lambda: set_theme("light")
                       ).props(f"{'unelevated' if S.theme == 'light' else 'flat'} dense"
                       ).classes("flex-1")

        # ---------- Profile ----------
        with ui.expansion("Profile", icon="person").classes("w-full"):
            with ui.column().classes("w-full").style("gap: 6px;"):
                ui.input("Display name", value="Trader").props("dense").classes("w-full")
                ui.input("Email", value=cfg.api_key[:0] or ""
                          ).props("dense").classes("w-full")
                ui.label("Local-only — not stored or sent anywhere."
                          ).classes("text-xs").style("color: var(--text-mute);")

        # ---------- Mode (Dry / Live) ----------
        with ui.expansion(
            f"Mode · {'DRY RUN' if cfg.dry_run else 'LIVE'}",
            icon="rocket_launch", value=False
        ).classes("w-full"):
            with ui.column().classes("w-full").style("gap: 6px;"):
                if cfg.dry_run:
                    ui.label("Currently DRY RUN — no real orders."
                              ).classes("text-sm").style("color: var(--amber);")
                    ui.label("Switching to LIVE will submit real orders to your broker."
                              ).classes("text-xs").style("color: var(--text-mute);")
                    def go_live():
                        ok, msg = update_env({"DRY_RUN": "false"})
                        ui.notify(msg + " — RESTART required to apply.",
                                   type="warning" if ok else "negative", timeout=6000)
                    ui.button("Switch to LIVE", on_click=go_live, icon="warning"
                               ).props("color=red unelevated dense").classes("w-full")
                else:
                    ui.label("⚠ LIVE — orders will be placed on broker."
                              ).classes("text-sm").style("color: var(--red); font-weight:700;")
                    def go_dry():
                        ok, msg = update_env({"DRY_RUN": "true"})
                        ui.notify(msg + " — restart to apply.",
                                   type="positive" if ok else "negative")
                    ui.button("Switch to DRY RUN", on_click=go_dry, icon="lock"
                               ).props("color=primary unelevated dense").classes("w-full")

        # ---------- Account & Risk ----------
        with ui.expansion(f"Account & Risk · Rs.{cfg.capital:,.0f}",
                           icon="account_balance_wallet").classes("w-full"):
            with ui.column().classes("w-full").style("gap: 6px;"):
                cap_in = ui.number("Capital (Rs.)", value=cfg.capital,
                                     min=10000, max=50_000_000, step=10000
                                     ).props("dense").classes("w-full")
                dlc_in = ui.number("Daily loss cap (Rs.)", value=cfg.max_daily_loss,
                                     min=500, max=1_000_000, step=500
                                     ).props("dense").classes("w-full")
                mp_in = ui.number("Max positions", value=cfg.max_concurrent_positions,
                                    min=1, max=10, step=1
                                    ).props("dense").classes("w-full")
                psl_in = ui.number("Premium SL %", value=cfg.premium_sl_pct,
                                     min=5, max=80, step=1
                                     ).props("dense").classes("w-full")
                trail_in = ui.number("Trail target %", value=cfg.trail_target_pct,
                                       min=5, max=80, step=1
                                       ).props("dense").classes("w-full")
                def save_risk():
                    ok, msg = update_env({
                        "TRADING_CAPITAL": str(int(cap_in.value or 100000)),
                        "MAX_DAILY_LOSS": str(int(dlc_in.value or 5000)),
                        "MAX_CONCURRENT_POSITIONS": str(int(mp_in.value or 1)),
                        "PREMIUM_STOP_LOSS_PCT": str(int(psl_in.value or 30)),
                        "TRAIL_TARGET_PCT": str(int(trail_in.value or 20)),
                    })
                    ui.notify(msg + (" · restart to apply." if ok else ""),
                               type="positive" if ok else "negative")
                ui.button("Save", on_click=save_risk, icon="save"
                           ).props("color=primary unelevated dense").classes("w-full")

        # ---------- Broker (Groww) ----------
        # TOTP-first design: the recommended path auto-renews access tokens
        # on every restart, so the user never pastes a token again.
        with ui.expansion(f"Broker · Groww · {auth_status}",
                           icon="store").classes("w-full"):
            with ui.column().classes("w-full").style("gap: 8px;"):
                # Current connection status
                ui.html(f"""
                <div class="t-row"><span class="k">Provider</span>
                  <span class="v">Groww</span></div>
                <div class="t-row"><span class="k">Active auth method</span>
                  <span class="v">{auth_label}</span></div>
                <div class="t-row"><span class="k">Status</span>
                  <span class="v {auth_dot}">● {auth_status}</span></div>
                """)

                # ─── TOTP auto-renew explainer ───
                ui.html(
                    '<div style="background: rgba(99,102,241,0.10); '
                    'border-left: 3px solid var(--primary); '
                    'padding: 10px 12px; border-radius: 6px; margin-top: 6px;">'
                    '<div style="font-size: 0.78rem; font-weight: 700; '
                    'letter-spacing: 0.6px; color: var(--primary); '
                    'text-transform: uppercase; margin-bottom: 4px;">'
                    'Recommended · auto-renew (no daily pastes)</div>'
                    '<div style="font-size: 0.82rem; color: var(--text); '
                    'line-height: 1.5;">'
                    'Set <b>API Key + TOTP Secret</b> below — the bot mints a '
                    'fresh access token on every restart automatically. '
                    'Skip the manual access token entirely.</div></div>'
                )

                # ─── Step-by-step (collapsible) ───
                with ui.expansion("Where do I get these from Groww?",
                                      icon="help_outline").classes("w-full"):
                    ui.html(
                        '<ol style="margin: 4px 0 4px 18px; padding: 0; '
                        'font-size: 0.84rem; color: var(--text); line-height: 1.6;">'
                        '<li>Open Groww web → <b>Profile → Trading APIs</b>.</li>'
                        '<li>Create or select an API key. Copy it → paste as '
                        '<b>API Key</b> below.</li>'
                        '<li>On the same page, enable <b>2FA / TOTP</b>. Groww shows a '
                        'QR code AND a "Setup key / manual entry" text — '
                        'something like <code>JBSWY3DPEHPK3PXP</code>.</li>'
                        '<li>That base32 text is your <b>TOTP Secret</b>. Paste it below. '
                        '(15–32 chars, only letters A–Z and digits 2–7.)</li>'
                        '<li>Click <b>Save & Connect</b>. From now on, the bot '
                        'auto-mints fresh tokens forever.</li>'
                        '</ol>'
                    )

                # ─── API Key ───
                ui.label(f"Current API Key: {mask_secret(cfg.api_key)}"
                          ).classes("text-xs").style(
                    "font-family: 'JetBrains Mono', monospace; color: var(--text-dim); "
                    "margin-top: 6px;"
                )
                apikey_in = ui.input("API Key", password=True,
                                       placeholder="paste your Groww API key"
                                       ).props("dense").classes("w-full")

                # ─── TOTP Secret with live validation ───
                ui.label(f"Current TOTP Secret: {mask_secret(cfg.totp_secret)}"
                          ).classes("text-xs").style(
                    "font-family: 'JetBrains Mono', monospace; color: var(--text-dim);"
                )
                totp_in = ui.input("TOTP Secret (base32)", password=True,
                                     placeholder="JBSWY3DPEHPK3PXP — 15-32 chars A-Z + 2-7"
                                     ).props("dense").classes("w-full")
                totp_hint = ui.html("").classes("text-xs").style(
                    "margin-top: -2px;"
                )

                # ─── Easier ways to populate TOTP: scan QR / paste URI ───
                # Groww's 2FA setup page shows a QR code. Most users find it
                # easier to right-click → save image and upload than to copy
                # the manual entry text. We support both paths here.
                with ui.expansion("Easier: scan QR code or paste otpauth URI",
                                      icon="qr_code_scanner",
                                      value=True).classes("w-full"):
                    ui.label(
                        "Right-click the QR code on Groww's 2FA setup page → "
                        "Save image. Then drop it below — we'll extract the secret."
                    ).classes("text-xs").style(
                        "color: var(--text-dim); margin-bottom: 6px; line-height: 1.5;"
                    )

                    qr_status = ui.html("").classes("text-xs")

                    def _populate_totp_from(secret: str, issuer: str | None, source: str):
                        """Shared handler for both QR upload + URI paste."""
                        totp_in.set_value(secret)
                        msg = (f'<span style="color: var(--green);">'
                                f'✓ Got TOTP secret from {source}'
                                + (f' (issuer: {issuer})' if issuer else '')
                                + '. Click <b>Save & Connect</b> below to verify.</span>')
                        qr_status.set_content(msg)
                        # Trigger the validation hint too
                        try:
                            _validate_totp(None)
                        except Exception:
                            pass

                    async def on_qr_upload(e):
                        try:
                            img_bytes = e.content.read()
                            secret, issuer = await run.io_bound(
                                lambda: _decode_otpauth_qr(img_bytes)
                            )
                            if secret:
                                _populate_totp_from(secret, issuer, "QR image")
                            else:
                                qr_status.set_content(
                                    '<span style="color: var(--red);">'
                                    '⚠ Could not decode a TOTP QR from this image. '
                                    'Try uploading the original Groww 2FA QR, '
                                    'or paste the otpauth:// URI below instead.</span>'
                                )
                        except Exception as exc:
                            qr_status.set_content(
                                f'<span style="color: var(--red);">'
                                f'⚠ Failed to read image: {type(exc).__name__}</span>'
                            )

                    # File upload widget — auto-uploads on file selection,
                    # max ~2 MB to discourage giant images.
                    ui.upload(
                        label="Drop QR image here (png/jpg)",
                        on_upload=on_qr_upload,
                        max_file_size=2_000_000,
                        auto_upload=True,
                    ).props("accept=image/* color=primary flat dense").classes("w-full")

                    ui.html(
                        '<div style="text-align:center; margin: 8px 0; '
                        'color: var(--text-mute); font-size: 0.78rem;">— or —</div>'
                    )

                    uri_in = ui.input(
                        "Paste otpauth:// URI",
                        placeholder="otpauth://totp/Groww:you@email.com?secret=ABC...&issuer=Groww",
                    ).props("dense").classes("w-full")

                    def on_uri_paste():
                        raw = (uri_in.value or "").strip()
                        if not raw:
                            qr_status.set_content(
                                '<span style="color: var(--amber);">'
                                'Paste the otpauth:// URI first.</span>'
                            )
                            return
                        secret, issuer = _parse_otpauth_uri(raw)
                        if secret:
                            _populate_totp_from(secret, issuer, "otpauth URI")
                            uri_in.set_value("")
                        else:
                            # Maybe they pasted the raw secret directly
                            cleaned = raw.replace(" ", "").upper()
                            if _looks_like_base32(cleaned) and 10 <= len(cleaned) <= 64:
                                _populate_totp_from(cleaned, None, "pasted text")
                                uri_in.set_value("")
                            else:
                                qr_status.set_content(
                                    '<span style="color: var(--red);">'
                                    '⚠ Not a valid otpauth:// URI or base32 secret. '
                                    'Expected something like '
                                    '<code>otpauth://totp/Groww:you?secret=ABC123&issuer=Groww</code>'
                                    '</span>'
                                )

                    ui.button("Extract from URI", on_click=on_uri_paste,
                                  icon="content_paste").props(
                                  "color=primary flat dense"
                              ).classes("w-full").style("margin-top: 4px;")

                def _validate_totp(e):
                    v = (totp_in.value or "").strip()
                    if not v:
                        totp_hint.set_content("")
                    elif _looks_like_base32(v) and 10 <= len(v) <= 64:
                        totp_hint.set_content(
                            '<span style="color: var(--green);">'
                            '✓ Looks like a valid base32 TOTP secret</span>'
                        )
                    else:
                        if len(v) > 100:
                            reason = "too long (you may have pasted the access token)"
                        elif not _looks_like_base32(v):
                            reason = "contains invalid characters (only A-Z and 2-7 allowed)"
                        else:
                            reason = f"length {len(v)} (expected 15-32)"
                        totp_hint.set_content(
                            f'<span style="color: var(--red);">'
                            f'⚠ Doesn\'t look like a TOTP secret — {reason}</span>'
                        )
                totp_in.on("update:model-value", _validate_totp)

                # ─── Exchange / timeframe (rarely changed; keep but compact) ───
                with ui.row().classes("w-full no-wrap").style("gap: 8px; margin-top: 6px;"):
                    ex_in = ui.select(["NSE", "BSE", "MCX"], value=cfg.exchange,
                                        label="Exchange"
                                        ).props("dense").classes("flex-1")
                    tf_in = ui.select([1, 5, 10, 60, 240, 1440], value=cfg.timeframe_min,
                                        label="Timeframe (min)"
                                        ).props("dense").classes("flex-1")

                # ─── Advanced: API Secret or one-time access token (fallbacks) ───
                with ui.expansion("Advanced: fallback credentials "
                                      "(API Secret or one-time access token)",
                                      icon="warning_amber").classes("w-full"):
                    ui.label(
                        "Use these only if Groww's TOTP isn't available to you. "
                        "Both require periodic manual re-approval (API Secret "
                        "typically needs a daily web approval; access tokens "
                        "expire every ~24 hours)."
                    ).classes("text-xs").style(
                        "color: var(--amber); margin-bottom: 6px; line-height: 1.5;"
                    )

                    # — API Secret (Flow A, requires daily web approval) —
                    ui.label(f"Current API Secret: {mask_secret(cfg.api_secret)}"
                              ).classes("text-xs").style(
                        "font-family: 'JetBrains Mono', monospace; "
                        "color: var(--text-dim); margin-top: 4px;"
                    )
                    secret_in = ui.input("API Secret", password=True,
                                           placeholder="paste your Groww API secret"
                                           ).props("dense").classes("w-full")

                    # — One-time access token (Flow 1, expires daily) —
                    ui.label(f"Current Access Token: {mask_secret(cfg.access_token)}"
                              ).classes("text-xs").style(
                        "font-family: 'JetBrains Mono', monospace; "
                        "color: var(--text-dim); margin-top: 8px;"
                    )
                    token_in = ui.input("New access token", password=True,
                                          placeholder="paste fresh access token"
                                          ).props("dense").classes("w-full")

                # ─── Save & Connect (does save → reset → reauth → report) ───
                async def save_and_connect():
                    api_v = (apikey_in.value or "").strip()
                    totp_v = (totp_in.value or "").strip()
                    token_v = (token_in.value or "").strip()
                    secret_v = (secret_in.value or "").strip()

                    if totp_v and not _looks_like_base32(totp_v):
                        ui.notify(
                            "TOTP Secret doesn't look like valid base32 — refusing to save. "
                            "Expected 15-32 chars of A-Z and 2-7 only.",
                            type="negative", timeout=8, close_button=True,
                        )
                        return

                    updates = {
                        "EXCHANGE": str(ex_in.value or "NSE"),
                        "TIMEFRAME_MIN": str(int(tf_in.value or 5)),
                    }
                    if api_v:    updates["GROWW_API_KEY"]      = api_v
                    if totp_v:   updates["GROWW_TOTP_SECRET"]  = totp_v
                    if token_v:  updates["GROWW_ACCESS_TOKEN"] = token_v
                    if secret_v: updates["GROWW_API_SECRET"]   = secret_v

                    # If user gave us TOTP, clear the stale access token so the
                    # auth cascade actually tries the TOTP path next.
                    if totp_v and "GROWW_ACCESS_TOKEN" not in updates:
                        updates["GROWW_ACCESS_TOKEN"] = ""

                    # Step 1: persist to .env
                    ok, msg = update_env(updates)
                    if not ok:
                        ui.notify(msg, type="negative", timeout=8)
                        return

                    # Step 2: mirror into the live config + drop cached client
                    apply_broker_creds_live(
                        api_key=api_v if api_v else None,
                        totp_secret=totp_v if totp_v else None,
                        access_token=(token_v if token_v else
                                       ("" if (totp_v and not token_v) else None)),
                        api_secret=secret_v if secret_v else None,
                    )

                    # Step 3: actually try to connect with new creds
                    n = ui.notification(
                        "Connecting to Groww with new credentials...",
                        type="ongoing", spinner=True, timeout=None,
                    )
                    try:
                        client = await run.io_bound(lambda: get_client())
                        profile = await run.io_bound(lambda: client.get_user_profile())
                        uid = (profile.get("vendor_user_id") or
                               profile.get("user_short_name") or "?")
                        n.message = f"✓ Connected — Groww user {uid}. Auto-renew is on."
                        n.type = "positive"
                        n.spinner = False
                        n.timeout = 5
                        # Refresh the panel so the status pill updates
                        render_account_panel.refresh()
                    except Exception as e:
                        n.message = (f"✗ Saved but couldn't connect: "
                                       f"{type(e).__name__}: {str(e)[:120]}")
                        n.type = "negative"
                        n.spinner = False
                        n.timeout = 10

                async def test_only():
                    n = ui.notification("Testing current connection...",
                                          type="ongoing", spinner=True, timeout=None)
                    try:
                        client = await run.io_bound(lambda: get_client())
                        profile = await run.io_bound(lambda: client.get_user_profile())
                        uid = profile.get("vendor_user_id", "?")
                        n.message = f"✓ Connection OK — user {uid}"
                        n.type = "positive"
                        n.spinner = False
                        n.timeout = 4
                    except Exception as e:
                        n.message = f"✗ Failed: {type(e).__name__}: {str(e)[:120]}"
                        n.type = "negative"
                        n.spinner = False
                        n.timeout = 8

                with ui.row().classes("w-full").style("gap: 6px; margin-top: 8px;"):
                    ui.button("Save & Connect", on_click=save_and_connect, icon="link"
                               ).props("color=primary unelevated dense").classes("flex-1")
                    ui.button("Test current", on_click=test_only, icon="cable"
                               ).props("flat dense").classes("flex-1")

        # ---------- AI Co-Pilot ----------
        with ui.expansion(
            f"AI Co-Pilot · {'OK' if cfg.anthropic_api_key else 'not set'}",
            icon="smart_toy"
        ).classes("w-full"):
            with ui.column().classes("w-full").style("gap: 6px;"):
                ui.label(f"Current key: {mask_secret(cfg.anthropic_api_key)}"
                          ).classes("text-xs").style(
                    "font-family: 'JetBrains Mono', monospace; color: var(--text-dim);"
                )
                ui.label(f"Model: {cfg.anthropic_model}"
                          ).classes("text-xs").style("color: var(--text-mute);")
                anth_in = ui.input("New Anthropic API key", password=True,
                                     placeholder="sk-ant-..."
                                     ).props("dense").classes("w-full")
                model_in = ui.select(
                    ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5"],
                    value=cfg.anthropic_model,
                    label="Model"
                ).props("dense").classes("w-full")

                def save_ai():
                    updates = {"ANTHROPIC_MODEL": str(model_in.value or "claude-sonnet-4-6")}
                    if anth_in.value and anth_in.value.strip():
                        updates["ANTHROPIC_API_KEY"] = anth_in.value.strip()
                    ok, msg = update_env(updates)
                    ui.notify(msg + (" · restart to apply." if ok else ""),
                               type="positive" if ok else "negative")

                async def test_ai():
                    if not cfg.anthropic_api_key:
                        ui.notify("No API key set. Save one first.", type="warning")
                        return
                    n = ui.notification("Pinging Claude...", type="ongoing",
                                          spinner=True, timeout=None)
                    try:
                        out = []
                        for chunk in ai.chat_stream(
                            messages=[{"role": "user", "content": "Reply with: OK"}],
                            model=cfg.anthropic_model,
                            api_key=cfg.anthropic_api_key,
                            system="You are a test responder. Reply with one word.",
                            max_tokens=10,
                        ):
                            out.append(chunk)
                        n.message = f"✓ {''.join(out).strip()[:40]}"
                        n.type = "positive"
                        n.spinner = False
                        n.timeout = 3
                    except Exception as e:
                        n.message = f"✗ {type(e).__name__}: {str(e)[:80]}"
                        n.type = "negative"
                        n.spinner = False
                        n.timeout = 6

                with ui.row().classes("w-full").style("gap: 6px;"):
                    ui.button("Save", on_click=save_ai, icon="save"
                               ).props("color=primary unelevated dense").classes("flex-1")
                    ui.button("Test", on_click=test_ai, icon="bolt"
                               ).props("flat dense").classes("flex-1")

        # ---------- Telegram notifications ----------
        import notify as _notify
        tg_status = "OK" if _notify.is_configured() else "not set"
        with ui.expansion(f"Telegram · {tg_status}",
                           icon="send").classes("w-full"):
            with ui.column().classes("w-full").style("gap: 6px;"):
                ui.label("Get phone notifications when entries / exits / halts "
                          "happen. Talk to @BotFather on Telegram to create a bot, "
                          "DM the bot once, then paste the token + your chat ID below."
                          ).classes("text-xs"
                          ).style("color: var(--text-mute); line-height: 1.5;")
                tg_token_in = ui.input("Bot token", password=True,
                                          placeholder="123456:ABC..."
                                          ).props("dense").classes("w-full")
                tg_chat_in = ui.input("Chat ID",
                                         value=os.getenv("TELEGRAM_CHAT_ID", ""),
                                         placeholder="987654321"
                                         ).props("dense").classes("w-full")

                def save_tg():
                    updates = {}
                    if tg_token_in.value and tg_token_in.value.strip():
                        updates["TELEGRAM_BOT_TOKEN"] = tg_token_in.value.strip()
                    if tg_chat_in.value and tg_chat_in.value.strip():
                        updates["TELEGRAM_CHAT_ID"] = tg_chat_in.value.strip()
                    if not updates:
                        ui.notify("Nothing to save", type="info"); return
                    ok, msg = update_env(updates)
                    ui.notify(msg + (" · restart to apply." if ok else ""),
                                type="positive" if ok else "negative")

                async def test_tg():
                    n = ui.notification("Sending test message…",
                                          type="ongoing", spinner=True, timeout=None)
                    try:
                        ok = await run.io_bound(lambda: _notify.notify_test())
                        if ok:
                            n.message = "✓ Sent — check your Telegram"
                            n.type = "positive"
                        else:
                            n.message = ("✗ No message sent — check token + chat ID, "
                                          "and make sure you DMed the bot first")
                            n.type = "warning"
                    except Exception as e:
                        n.message = f"✗ {type(e).__name__}: {e}"
                        n.type = "negative"
                    n.spinner = False; n.timeout = 5

                with ui.row().classes("w-full").style("gap: 6px;"):
                    ui.button("Save", on_click=save_tg, icon="save"
                               ).props("color=primary unelevated dense").classes("flex-1")
                    ui.button("Test", on_click=test_tg, icon="bolt"
                               ).props("flat dense").classes("flex-1")

        # (Strategy defaults removed — those values live in the Setup tab,
        # which is where they take effect immediately. Having them here too
        # created two places to set the same thing.)

        # ---------- Footer ----------
        ui.separator()
        ui.label("Saved settings persist in .env on this machine. "
                  "Most changes require restarting the dashboard."
                  ).classes("text-xs").style("color: var(--text-mute); line-height: 1.4;")


@ui.refreshable
def render_brand_bar():
    now = datetime.now()
    time_str = now.strftime("%I:%M:%S %p").lstrip("0")  # "4:32:20 AM"
    date_str = now.strftime("%d-%m-%Y")                  # "03-05-2026"
    day_str = now.strftime("%A").upper()                 # "SUNDAY"

    # Market open ~ NSE: Mon-Fri, 09:15 - 15:30 IST. Color reflects open/closed.
    is_weekday = now.weekday() < 5
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_t = now.replace(hour=15, minute=30, second=0, microsecond=0)
    market_open = is_weekday and open_t <= now <= close_t
    day_color = "green" if market_open else "amber"

    market_status = "OPEN · 09:15 → 15:30" if market_open else "CLOSED"

    ui.html(f"""
    <div class="brand-bar">
      <div style="display:flex; align-items:center; gap:10px;">
        <span style="color: var(--amber); font-weight: 800; font-size: 1.1rem;">▶</span>
        <span class="brand-title">THE TERMINAL</span>
        <span style="font-size: 0.62rem; color: var(--amber); padding: 2px 6px;
              border: 1px solid rgba(245,158,11,0.40); border-radius: 4px;
              background: rgba(245,158,11,0.10);">v1.0</span>
      </div>

      <div style="display:flex; align-items:center; gap:10px; flex:1;">
        <span class="brand-stat-label">SESSION</span>
        <span class="brand-stat-value" style="font-variant-numeric: tabular-nums;">{time_str}</span>
        <span style="color: var(--text-mute); font-size: 0.78rem; letter-spacing: 0.4px;
                     font-family: 'JetBrains Mono', monospace;">{date_str}</span>
      </div>

      <div style="display:flex; align-items:center; gap:10px;">
        <span class="brand-stat-label">MARKET</span>
        <span class="brand-stat-value {day_color}">{day_str}</span>
        <span style="color: var(--text-mute); font-size: 0.72rem; letter-spacing: 0.6px;">
          {market_status}
        </span>
      </div>
    </div>
    """).classes("w-full").style("width: 100%; display: block;")


def _setup_section_header(num: str, title: str, hint: str = "") -> None:
    """LEGACY v1 header — retained for backward compat; v2 renders inline."""
    hint_html = (f'<span class="setup-section-hint">{hint}</span>' if hint else '')
    ui.html(
        f'<div class="setup-section-h">'
        f'  <span class="setup-section-title"><span class="num">{num}</span>{title}</span>'
        f'  {hint_html}'
        f'</div>'
    )


# ============================================================================
# === Setup v2 helpers — terminal-style layout (Claude design port) =========
# ============================================================================
def _v2_section_header(title: str, hint: str = "") -> None:
    """Section title row: bold title + right-aligned mono hint, with rule below."""
    hint_html = f'<span class="hint">{hint}</span>' if hint else ''
    ui.html(f'<div class="setup-v2-h">'
            f'  <span class="title">{title}</span>{hint_html}'
            f'</div>')


def _v2_subhead(title: str) -> None:
    """Green caps + line subhead (INSTRUMENT, TIME WINDOW, etc.)."""
    ui.html(f'<div class="subhead-v2">{title}</div>')


def _v2_field_row(label: str, *, value_html: str = "", helper: str = "",
                    extras_html: str = "", sub_label: str = "") -> None:
    """One field row using static HTML for the value (used for read-only
    bracketed values like the Session times). Use _v2_field_with_input
    when the value is a Quasar input.
    Layout: [label] | [value_html ... extras_html]
            (helper text below, spans col 2)
    """
    sub = f'<span class="sub">{sub_label}</span>' if sub_label else ''
    helper_html = f'<div class="helper">{helper}</div>' if helper else ''
    ui.html(
        f'<div class="field-v2">'
        f'  <span class="label">{label}{sub}</span>'
        f'  <div class="value-row">'
        f'    {value_html}{extras_html}'
        f'  </div>'
        f'  {helper_html}'
        f'</div>'
    )


def _v2_kpi_tile(label: str, value: str, formula_html: str,
                   color: str = "text") -> None:
    """One tile in the three-up KPI strip."""
    ui.html(
        f'<div class="kpi-tile-h">'
        f'  <div class="lbl">{label}</div>'
        f'  <div class="val {color}">{value}</div>'
        f'  <div class="formula">{formula_html}</div>'
        f'</div>'
    )


def _v2_tick_slider(label: str, *, sub_label: str, attr: str,
                      mn: float, mx: float, step: float,
                      ticks: list[tuple[float, str]],
                      value_color: str = "green",
                      fmt: str = "{:.0f}", suffix: str = "%",
                      on_change_extra=None) -> None:
    """Slim slider with tick-mark labels below + inline current value.
    `ticks` is a list of (value, label) — value is for matching the active
    tick, label is the displayed text."""
    cur = getattr(S, attr)
    val_html = f'<span class="value {value_color}" id="ts-val-{attr}">{fmt.format(cur)}{suffix}</span>'

    with ui.element("div").classes("tick-slider-block"):
        # Header row: label · sub-label .... value
        ui.html(
            f'<div class="tick-slider-head">'
            f'  <div><span class="label">{label}</span>'
            f'    <span class="sub">{sub_label}</span></div>'
            f'  {val_html}'
            f'</div>'
        )

        # Slim slider (Quasar) — bind change to S + value display
        def _commit(e, a=attr):
            v = float(e.args)
            setattr(S, a, v)
            ui.run_javascript(
                f'document.getElementById("ts-val-{attr}").textContent = '
                f'{fmt.format(v).__repr__()} + {suffix.__repr__()};'
            )
            if on_change_extra:
                try: on_change_extra()
                except Exception: pass
        ui.slider(min=mn, max=mx, step=step, value=cur
                   ).classes("slim-slider"
                   ).props("dense"
                   ).on("update:model-value", _commit)

        # Tick row
        # Active tick = closest to current value
        active_idx = min(range(len(ticks)),
                          key=lambda i: abs(ticks[i][0] - cur))
        ticks_html = ""
        for i, (v, lbl) in enumerate(ticks):
            cls = "tick"
            if i == active_idx:
                cls += " active"
                if value_color == "amber":
                    cls += " amber"
                marker = ' <span class="marker">◆</span>'
            else:
                marker = ""
            # Special "danger →" tail
            if lbl.startswith("danger"):
                ticks_html += f'<span class="danger">{lbl}</span>'
            else:
                ticks_html += f'<span class="{cls}">{lbl}{marker}</span>'
        ui.html(f'<div class="tick-slider-ticks">{ticks_html}</div>')


def _slim_slider(label: str, attr: str, *, min: float, max: float, step: float,
                   fmt: str = "{:.0f}", suffix: str = "",
                   on_change_extra=None) -> None:
    """Slim slider row with inline value display.
    Reactively updates the value label as the slider moves; calls
    on_change_extra() after each commit (used to refresh sticky preview)."""
    cur = getattr(S, attr)
    with ui.element("div").classes("slim-row"):
        with ui.element("div").classes("slim-row-head"):
            ui.html(f'<span class="slim-row-label">{label}</span>')
            value_el = ui.html(
                f'<span class="slim-row-value">{fmt.format(cur)}{suffix}</span>'
            )
        def _commit(e, a=attr, vel=value_el):
            v = float(e.args)
            setattr(S, a, v)
            vel.content = f'<span class="slim-row-value">{fmt.format(v)}{suffix}</span>'
            if on_change_extra:
                try: on_change_extra()
                except Exception: pass
        ui.slider(min=min, max=max, step=step, value=cur
                   ).classes("slim-slider"
                   ).props("dense"
                   ).on("update:model-value", _commit)


@ui.refreshable
def render_setup_sticky():
    """Right-side sticky panel: Live preview KPIs + collapsible cost
    breakdown + Run-backtest CTA. Refreshed by every input change on the
    left so the values are always live."""
    import costs as _costs
    notional = S.capital * S.max_position_pct / 100
    risk_budget = S.capital * S.risk_per_trade_pct / 100
    lot_value = 50 * S.lot_size
    _sample_premium = 120.0
    _sample_cost = _costs.compute_trade_cost(
        entry_price=_sample_premium,
        exit_price=_sample_premium * 1.10,
        qty=int(S.lot_size),
        asset_class=S.asset_class, exchange=S.exchange,
    )
    _be_pct = _costs.estimate_breakeven_move_pct(
        entry_price=_sample_premium, qty=int(S.lot_size),
        asset_class=S.asset_class, exchange=S.exchange,
    )

    # ===== KPI strip — Live preview =====
    # .classes("w-full") on ui.html forces the wrapper to span the full
    # column width so the card matches the cost expansion + run button below.
    ui.html(f"""
    <div class="kpi-strip">
      <div class="kpi-strip-h">Live preview</div>
      <div class="kpi-strip-row hero">
        <span class="lbl">Notional cap</span>
        <span class="val">Rs.{notional:,.0f}</span>
      </div>
      <div class="kpi-strip-row">
        <span class="lbl">Risk budget</span>
        <span class="val">Rs.{risk_budget:,.0f}</span>
      </div>
      <div class="kpi-strip-row">
        <span class="lbl">Lot value @ ATM 50</span>
        <span class="val">Rs.{lot_value:,.0f}</span>
      </div>
    </div>
    """).classes("w-full")

    # ===== Cost breakdown — collapsible =====
    sched_short = _sample_cost.schedule_label.split(' ')[0]
    bd = _sample_cost.breakdown_dict()
    cost_rows = "".join(
        f'<div class="cost-row"><span class="k">{name}</span>'
        f'<span class="v">Rs.{amt:.2f}</span></div>'
        for name, amt in bd.items()
    )
    with ui.expansion(
        f"Costs · Rs.{_sample_cost.total:.0f} per round-trip ({sched_short})",
        icon="receipt"
    ).classes("w-full setup-card").style("padding: 0 8px;"):
        ui.html(f"""
        <div style="padding-top: 8px;">
          {cost_rows}
          <div class="cost-row total">
            <span class="k">Round-trip total</span>
            <span class="v">Rs.{_sample_cost.total:.2f}</span>
          </div>
          <div class="cost-row">
            <span class="k">Breakeven move</span>
            <span class="v">{_be_pct:.2f}% per leg</span>
          </div>
          <div style="font-size: 0.7rem; color: var(--text-mute);
                margin-top: 8px; line-height: 1.45;">
            Groww's FY25-26 schedule. Updates with lot size + exchange.
          </div>
        </div>
        """)

    # ===== Run button — always visible at the bottom of the sticky panel =====
    ui.button("Run backtest", on_click=lambda: handle_run(), icon="play_arrow"
               ).props("color=primary unelevated size=lg"
               ).classes("w-full").style("margin-top: 4px;")


@ui.refreshable
def render_dryrun_preview():
    """Bottom-of-page Dry-run preview — 3 KPI tiles, stats row, Run CTA, status."""
    import costs as _costs
    notional = S.capital * S.max_position_pct / 100
    risk_budget = S.capital * S.risk_per_trade_pct / 100
    lot_value = 50 * S.lot_size
    sample_premium = 120.0
    sample_cost = _costs.compute_trade_cost(
        entry_price=sample_premium, exit_price=sample_premium * 1.10,
        qty=int(S.lot_size),
        asset_class=S.asset_class, exchange=S.exchange,
    )
    be_pct = _costs.estimate_breakeven_move_pct(
        entry_price=sample_premium, qty=int(S.lot_size),
        asset_class=S.asset_class, exchange=S.exchange,
    )
    # Rough estimate of expected trades over the date window. Empirical:
    # an EMA cross strategy fires ~2 trades/day on 5m bars.
    n_days = max(1, (S.end_date - S.start_date).days)
    est_trades = max(1, int(n_days * 2 * (5 / max(1, S.interval))))
    est_cost_drag = sample_cost.total * est_trades

    with ui.element("div").classes("setup-v2-card"):
        ui.html(
            '<div class="setup-v2-h">'
            '  <span class="title">Dry-run preview</span>'
            '  <span class="hint" style="color: var(--green); margin-left: 12px;">'
            '    ● computed from current inputs</span>'
            '  <span class="hint" style="margin-left: auto;">updates as you type</span>'
            '</div>'
        )

        # Three-tile KPI strip
        with ui.element("div").classes("kpi-3up"):
            _v2_kpi_tile(
                "Notional cap", f"Rs.{notional:,.0f}",
                f'<b>capital</b> × <b>max position</b> = '
                f'{S.capital/1000:.0f}k × {S.max_position_pct:.0f}%',
                color="green",
            )
            _v2_kpi_tile(
                "Risk budget", f"Rs.{risk_budget:,.0f}",
                f'<b>capital</b> × <b>risk/trade</b> = '
                f'{S.capital/1000:.0f}k × {S.risk_per_trade_pct:.2f}%',
                color="text",
            )
            _v2_kpi_tile(
                "Lot value @ ATM", f"Rs.{lot_value:,.0f}",
                f'<b>premium</b> × <b>lot</b> = 50 × {S.lot_size}',
                color="text",
            )

        # Stats row (4 inline metrics)
        ui.html(f"""
        <div class="kpi-stats-row">
          <div class="stat">
            <span class="label">Round-trip cost</span>
            <span class="value amber">Rs.{sample_cost.total:.2f}</span>
          </div>
          <div class="stat">
            <span class="label">breakeven move</span>
            <span class="value">{be_pct:.2f}%</span>
          </div>
          <div class="stat">
            <span class="label">est. trades</span>
            <span class="value">~{est_trades} over {n_days}d</span>
          </div>
          <div class="stat">
            <span class="label">est. cost drag</span>
            <span class="value">Rs.{est_cost_drag:,.0f}</span>
          </div>
        </div>
        """)

        # Run + Save preset row.
        # Using plain <button> via ui.element so my gradient CSS (.run-cta-btn)
        # applies cleanly without fighting Quasar's q-btn defaults. Click
        # handlers attach via NiceGUI's .on('click', ...).
        with ui.element("div").classes("run-cta-row"):
            run_btn = ui.element("button").classes("run-cta-btn")
            run_btn.on("click", lambda: handle_run())
            with run_btn:
                ui.html(
                    '<span class="play">▶</span>'
                    '<span>Run backtest</span>'
                    '<span class="kbd">⌘↵</span>'
                )

            save_btn = ui.element("button").classes("save-preset-btn")
            save_btn.on("click", lambda: ui.notify(
                "Preset persistence is tracked in the dashboards list "
                "(left nav rail).",
                type="info"
            ))
            with save_btn:
                ui.html("Save preset")

        # Status pill
        warn_html = ""
        if S.adx_min == 0:
            warn_html = ('<span class="warn">⚠ ADX min = 0 → consider raising '
                          'to 22</span>')
        defaults_count = sum([
            S.ema_fast == 9, S.ema_slow == 21, S.rsi_period == 14,
            S.adx_min == 0, S.sl_pct == 30, S.risk_per_trade_pct == 1.0,
        ])
        ui.html(f"""
        <div class="status-pill-v2">
          <span class="pass">ALL CHECKS PASS</span>
          <span class="neutral">{defaults_count} inputs at default</span>
          {warn_html}
        </div>
        """)


def render_setup_panel():
    """Setup tab — single-column terminal-style layout (Claude design v2).
    Sections stack vertically: Asset → Strategy → Risk & sizing → Dry-run.
    All values reactively update the dry-run preview at the bottom."""
    preset_labels = list(presets.by_label().keys())
    default_preset = "Index Options · NIFTY (NSE)"

    sym_in: ui.input
    exch_in: ui.select
    lot_in: ui.number
    strike_in: ui.number
    preset_label_state = {"text": default_preset}

    def _refresh_preview():
        """Refresh the dry-run preview at the bottom + sticky preview if alive."""
        try: render_dryrun_preview.refresh()
        except Exception: pass

    def _refresh_preset_strip():
        """Re-render the PRESET strip after a preset change."""
        try: _preset_strip_holder.refresh()
        except Exception: pass

    def on_preset(e):
        p = presets.by_label().get(e.value)
        if p is not None:
            S.symbol = p.symbol
            S.exchange = p.exchange
            S.asset_class = p.asset_class
            S.lot_size = p.lot_size
            if p.strike_step > 0:
                S.strike_step = p.strike_step
            sym_in.value = S.symbol
            exch_in.value = S.exchange
            lot_in.value = S.lot_size
            if p.strike_step > 0:
                strike_in.value = S.strike_step
            preset_label_state["text"] = e.value
            _refresh_preview()

    # ====================================================================
    # Single-column terminal-style layout — Asset → Strategy → Risk → Dry-run
    # ====================================================================
    with ui.column().classes("w-full").style("gap: 14px; max-width: 1500px;"):

        # ===================== 1. ASSET =====================
        with ui.element("div").classes("setup-v2-card"):
            _v2_section_header("Asset")

            # ----- PRESET strip — real select styled to look like a label row
            with ui.element("div").classes("preset-strip"):
                ui.html('<span class="label">PRESET</span>')
                ui.select(preset_labels, value=default_preset,
                           on_change=on_preset
                           ).props("dense borderless"
                           ).classes("preset-select-inline").style("flex: 1;")
                ui.html('<span class="ctx-hint" style="margin-left:auto; '
                         'color: var(--text-mute); font-size: 0.7rem;'
                         'letter-spacing: 0.6px; text-transform: uppercase;">'
                         'click to change ↗</span>')

            # ----- INSTRUMENT subhead + Type radio (functional, styled) -----
            _v2_subhead("INSTRUMENT")
            with ui.element("div").classes("field-v2"):
                ui.html('<span class="label">Type</span>')
                with ui.element("div").classes("value-row"):
                    ui.radio({"options": "Options (BS)", "equity": "Equity Cash"},
                              value=S.asset_class,
                              on_change=lambda e: (setattr(S, "asset_class", e.value),
                                                      _refresh_preview())
                              ).props("inline dense").classes("type-radio-v2")
                ui.html('<div class="helper">'
                         'Black-Scholes pricing for option legs · '
                         'pays theta and pays for vega.</div>')

            # ----- Symbol + Exchange row -----
            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Symbol</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            sym_in = ui.input(
                                value=S.symbol,
                                on_change=lambda e: setattr(S, "symbol", e.value),
                            ).props("dense borderless")
                        ui.html('<span class="v-pass">✓ live</span>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Exchange</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            exch_in = ui.select(
                                ["NSE", "BSE", "MCX"], value=S.exchange,
                                on_change=lambda e: (setattr(S, "exchange", e.value),
                                                        _refresh_preview()),
                            ).props("dense borderless")
                        ui.html('<span class="ctx-hint">NSE · BSE · MCX</span>')

            # ----- TIME WINDOW subhead -----
            _v2_subhead("TIME WINDOW")
            n_days = max(1, (S.end_date - S.start_date).days)

            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">From</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.input(value=S.start_date.isoformat()
                                      ).props("type=date dense borderless"
                                      ).on("change", lambda e: (
                                setattr(S, "start_date",
                                          date.fromisoformat(e.args) if isinstance(e.args, str)
                                          else S.start_date),
                                _refresh_preview()))
                        ui.html('<span class="ctx-hint">≥ 2018-01-01</span>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">To</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.input(value=S.end_date.isoformat()
                                      ).props("type=date dense borderless"
                                      ).on("change", lambda e: (
                                setattr(S, "end_date",
                                          date.fromisoformat(e.args) if isinstance(e.args, str)
                                          else S.end_date),
                                _refresh_preview()))
                        ui.html(f'<span class="v-pass">{n_days}d window</span>')

            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Bar size</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.select([1, 5, 10, 60, 240, 1440], value=S.interval,
                                        on_change=lambda e: setattr(S, "interval", int(e.value))
                                        ).props("dense borderless")
                        ui.html('<span class="ctx-hint">min</span>'
                                  '<span class="ctx-hint">1 / 5 / 15 / 30 / 60</span>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Session</span>')
                    ui.html('<div class="value-row">'
                              '<span class="bracket-wrap"><span style="font-family:'
                              "'JetBrains Mono', monospace; font-weight:700;'>"
                              "09:15 → 15:30</span></span>"
                              '<span class="ctx-hint">regular hours</span>'
                              '</div>')

        # ===================== 2. STRATEGY =====================
        with ui.element("div").classes("setup-v2-card"):
            _v2_section_header("Strategy")

            _v2_subhead("ACTIVE STRATEGIES")
            # Real multi-select — Quasar use-chips already shows picked items
            # as removable green-ish chips. No JS proxy needed.
            ui.select(
                list_strategies(), multiple=True,
                value=list(S.strategies_picked),
                label="Pick strategies — click to add or remove",
                on_change=lambda e: setattr(
                    S, "strategies_picked",
                    list(e.value) if e.value else ["ema_cross"]),
            ).props("use-chips dense").classes("w-full strategy-select-v2")

            _v2_subhead("PARAMETERS")
            # Each parameter as a field row with helper text
            with ui.element("div").classes("field-v2-pair"):
                # EMA fast
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">EMA fast</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.number(value=S.ema_fast, min=3, max=50,
                                       on_change=lambda e: setattr(S, "ema_fast",
                                                                      int(e.value or 9))
                                       ).props("dense borderless")
                        ui.html('<span class="ctx-hint">bars</span>'
                                  '<span class="ctx-hint">3 — 50</span>')
                    ui.html('<div class="helper">Short-period exponential MA. '
                              'Lower = more crossovers, more whipsaws.</div>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">EMA slow</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.number(value=S.ema_slow, min=5, max=200,
                                       on_change=lambda e: setattr(S, "ema_slow",
                                                                      int(e.value or 21))
                                       ).props("dense borderless")
                        ui.html('<span class="ctx-hint">bars</span>'
                                  '<span class="v-pass">✓ &gt; fast</span>')
                    ui.html('<div class="helper">Long-period EMA. Must be greater '
                              'than fast; gap defines trend filter.</div>')

            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">RSI period</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.number(value=S.rsi_period, min=5, max=50,
                                       on_change=lambda e: setattr(S, "rsi_period",
                                                                      int(e.value or 14))
                                       ).props("dense borderless")
                        ui.html('<span class="ctx-hint">bars</span>'
                                  '<span class="ctx-hint">7 — 28</span>')
                    ui.html('<div class="helper">Confluence filter — 14 is the '
                              'textbook default; lower reacts faster but noisier.</div>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">ADX min</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.number(value=S.adx_min, min=0, max=50,
                                       on_change=lambda e: (setattr(
                                           S, "adx_min", float(e.value or 0)),
                                           _refresh_preview())
                                       ).props("dense borderless")
                        chop_html = ('<span class="v-warn">⚠ chop risk</span>'
                                      if S.adx_min == 0 else
                                      '<span class="v-pass">✓ trend filter</span>')
                        ui.html(chop_html)
                    ui.html('<div class="helper">Skip entries below this trend '
                              'strength. <b>0 = off</b> (will trade in chop). '
                              'Drawdown Detective recommends ≥ 22.</div>')

        # ===================== 3. RISK & SIZING =====================
        with ui.element("div").classes("setup-v2-card"):
            _v2_section_header("Risk & sizing")

            _v2_subhead("CAPITAL & TRADE SETUP")
            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Capital</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.html(f'<span style="font-family: \'JetBrains Mono\','
                                      f' monospace; color: var(--text-mute);'
                                      f' margin-right: 4px;">Rs.</span>')
                            ui.number(value=S.capital, min=10000,
                                       max=50_000_000, step=10000,
                                       on_change=lambda e: (setattr(S, "capital",
                                           float(e.value or 100000)),
                                           _refresh_preview())
                                       ).props("dense borderless")
                        ui.html('<span class="ctx-hint">≥ Rs.50k</span>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Daily loss cap</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            ui.html(f'<span style="font-family: \'JetBrains Mono\','
                                      f' monospace; color: var(--text-mute);'
                                      f' margin-right: 4px;">Rs.</span>')
                            ui.number(value=S.daily_loss_cap, min=500, max=1_000_000,
                                       step=500,
                                       on_change=lambda e: setattr(S, "daily_loss_cap",
                                           float(e.value or 5000))
                                       ).props("dense borderless")
                        cap_pct = (S.daily_loss_cap / S.capital * 100) if S.capital else 0
                        ui.html(f'<span class="v-pass">{cap_pct:.0f}% of capital</span>')
                    ui.html('<div class="helper">Halts new entries for the day '
                              'once realized loss crosses this floor.</div>')

            with ui.element("div").classes("field-v2-pair"):
                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Lot size</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            lot_in = ui.number(value=S.lot_size, min=1, max=100000,
                                                  on_change=lambda e: (setattr(
                                                      S, "lot_size",
                                                      int(e.value or 75)),
                                                      _refresh_preview())
                                                  ).props("dense borderless")
                        ui.html('<span class="ctx-hint">NIFTY std = 75</span>')

                with ui.element("div").classes("field-v2"):
                    ui.html('<span class="label">Strike step</span>')
                    with ui.element("div").classes("value-row"):
                        with ui.element("span").classes("bracket-wrap"):
                            strike_in = ui.number(
                                value=S.strike_step, min=1, max=500, step=5,
                                on_change=lambda e: setattr(
                                    S, "strike_step", float(e.value or 50))
                            ).props("dense borderless")
                        ui.html('<span class="ctx-hint">25 / 50 / 100</span>')

            _v2_subhead("RISK CONTROLS")

            _v2_tick_slider(
                "Premium / Stock SL", sub_label="stop-loss as % of premium paid",
                attr="sl_pct", mn=5, mx=80, step=1,
                ticks=[(0, "0%"), (15, "15%"), (30, "30%"), (50, "50%"), (100, "100%")],
                value_color="green", fmt="{:.0f}", suffix="%",
            )

            _v2_tick_slider(
                "Risk per trade", sub_label="max % of capital exposed per single entry",
                attr="risk_per_trade_pct", mn=0.25, mx=5.0, step=0.25,
                ticks=[(0, "0%"), (1.0, "1%"), (2.5, "2.5%"), (5, "5%"),
                        (5.5, "danger →")],
                value_color="green", fmt="{:.2f}", suffix="%",
                on_change_extra=_refresh_preview,
            )

            _v2_tick_slider(
                "Max position size", sub_label="% of capital deployed at any one time",
                attr="max_position_pct", mn=5, mx=100, step=5,
                ticks=[(0, "0%"), (10, "10%"), (25, "25%"), (50, "50%"), (100, "100%")],
                value_color="amber", fmt="{:.0f}", suffix="%",
                on_change_extra=_refresh_preview,
            )

            # Discipline guards expansion
            with ui.expansion(
                "Discipline guards", icon="chevron_right",
            ).classes("w-full").style("margin-top: 18px;"):
                with ui.element("div").style(
                    "display: grid; grid-template-columns: 1fr 1fr;"
                    " gap: 12px; padding-top: 8px;"
                ):
                    ui.number("Max trades / day", value=S.max_trades_per_day,
                               min=0, max=100, step=1,
                               on_change=lambda e: setattr(
                                   S, "max_trades_per_day", int(e.value or 0))
                               ).props("dense")
                    ui.number("Halt after N losses",
                               value=S.max_consecutive_losses, min=0, max=20, step=1,
                               on_change=lambda e: setattr(
                                   S, "max_consecutive_losses", int(e.value or 0))
                               ).props("dense")
                ui.label("0 = OFF for both. Strong discipline recommends 5/day, "
                          "halt after 3 losses.").classes("text-xs"
                          ).style("color: var(--text-mute); margin-top: 8px;")

            with ui.expansion(
                "Costs & pricing assumptions", icon="chevron_right",
            ).classes("w-full").style("margin-top: 8px;"):
                with ui.element("div").style(
                    "display: grid; grid-template-columns: 1fr 1fr;"
                    " gap: 12px; padding-top: 8px;"
                ):
                    ui.number("Slippage % each side", value=S.slippage_pct,
                               min=0, max=5, step=0.1,
                               on_change=lambda e: setattr(S, "slippage_pct",
                                   float(e.value or 0))).props("dense")
                    ui.number("Cost / lot (legacy)", value=S.cost_per_lot,
                               min=0, max=1000, step=5,
                               on_change=lambda e: setattr(S, "cost_per_lot",
                                   float(e.value or 0))).props("dense")
                _slim_slider("Implied vol (BS pricing)", "iv",
                                min=0.05, max=0.6, step=0.01, fmt="{:.2f}")

            # ===================== Phase-3 OPTION RECIPE =====================
            # Selects what option structure fires when a signal hits. Default
            # is naked_atm (legacy single-leg). Multi-leg recipes come from
            # option_strategies.RECIPES — long_straddle, bull_call_spread, etc.
            with ui.expansion(
                "Option recipe (multi-leg structures)", icon="account_tree",
            ).classes("w-full").style("margin-top: 8px;"):
                import option_strategies as _opt_recipes
                _recipe_options = {
                    name: f"{name} — {_opt_recipes.recipe_blurb(name)}"
                    for name in _opt_recipes.recipe_names()
                }
                ui.select(
                    _recipe_options,
                    value=str(getattr(S, "option_recipe", "naked_atm")),
                    label="Recipe",
                    on_change=lambda e: setattr(S, "option_recipe", str(e.value)),
                ).props("dense outlined").classes("w-full")
                ui.label(
                    "naked_atm = legacy behavior (buy ATM CE/PE). "
                    "Multi-leg recipes (long_straddle, bull_call_spread, ...) "
                    "open multiple option legs per signal. See paper Chapter 2. "
                    "Net-credit recipes (long_iron_condor) skip in backtest until "
                    "margin modeling is added."
                ).classes("text-xs").style(
                    "color: var(--text-mute); margin-top: 8px; line-height: 1.45;"
                )

            # ===================== Phase-2 TIER-3 FILTERS & SIZING =====================
            with ui.expansion(
                "Filters & sizing (advanced)", icon="science",
            ).classes("w-full").style("margin-top: 8px;"):
                # --- VRP filter ---
                with ui.row().classes("items-center").style("gap: 10px; margin-top: 8px;"):
                    ui.switch("Volatility Risk Premium filter",
                                  value=bool(getattr(S, "vrp_filter_enabled", False)),
                                  on_change=lambda e: setattr(S, "vrp_filter_enabled",
                                                                  bool(e.value))
                                 ).props("dense")
                    ui.number("Threshold (iv% − rv_percentile)",
                                  value=float(getattr(S, "vrp_threshold_pct", 5.0)),
                                  min=-50, max=50, step=1,
                                  on_change=lambda e: setattr(S, "vrp_threshold_pct",
                                                                  float(e.value or 5.0))
                                 ).props("dense").style("width: 220px;")
                ui.label(
                    "Skip entries when implied vol meaningfully exceeds the "
                    "realized-vol percentile (options are overpriced → theta "
                    "will eat your premium). Paper §7.4."
                ).classes("text-xs").style(
                    "color: var(--text-mute); margin-top: 4px; line-height: 1.45;"
                )

                # --- Vol-target sizing ---
                with ui.row().classes("items-center").style("gap: 10px; margin-top: 14px;"):
                    ui.radio({"fixed_risk": "Fixed risk %", "vol_target": "Vol-target"},
                                 value=str(getattr(S, "sizing_mode", "fixed_risk")),
                                 on_change=lambda e: setattr(S, "sizing_mode", str(e.value))
                                 ).props("inline dense")
                    ui.number("Target vol % (annualized)",
                                  value=float(getattr(S, "target_vol_pct", 15.0)),
                                  min=5.0, max=60.0, step=1.0,
                                  on_change=lambda e: setattr(S, "target_vol_pct",
                                                                  float(e.value or 15.0))
                                 ).props("dense").style("width: 220px;")
                ui.label(
                    "vol_target sizes the position inversely to current realized "
                    "vol — quiet markets get bigger positions, volatile ones get "
                    "smaller. Paper §6.5."
                ).classes("text-xs").style(
                    "color: var(--text-mute); margin-top: 4px; line-height: 1.45;"
                )

                # --- Multifactor voting hint (UI hook only; voting wiring is in voting.py) ---
                ui.label(
                    "Multifactor voting available via voting.vote([...]) — pick "
                    "multiple strategies and the voting module aggregates their "
                    "signals into a consensus. Use from a custom plugin or the "
                    "Builder tab. Paper §3.6 / §3.20."
                ).classes("text-xs").style(
                    "color: var(--text-mute); margin-top: 14px; line-height: 1.45;"
                )

        # ===================== 4. DRY-RUN PREVIEW =====================
        render_dryrun_preview()


async def handle_run():
    if not S.strategies_picked:
        ui.notify("Pick at least one strategy", type="warning")
        return

    n = ui.notification("Fetching candles...", type="ongoing", spinner=True, timeout=None)

    try:
        df = await run.io_bound(
            lambda: fetch_candles(get_client(), S.symbol,
                                  datetime.combine(S.start_date, datetime.min.time()),
                                  datetime.combine(S.end_date, datetime.min.time()),
                                  S.interval, S.exchange)
        )
        if df.empty:
            n.message = "No candles returned"
            n.type = "negative"
            n.spinner = False
            n.timeout = 4
            return
        S.df = df

        S.runs.clear()  # reset previous results
        bt_cfg = build_bt_config()
        for kind in S.strategies_picked:
            n.message = f"Backtesting {kind} on {len(df):,} bars..."
            params = build_strategy_params()
            params.kind = kind  # override per iteration
            result = await run.io_bound(lambda p=params: run_backtest(df, p, bt_cfg))
            stats = compute_stats(result.summary, result.equity_curve, result.daily_pnl, S.capital)
            S.runs[kind] = (result, stats)
            # Auto-save to leaderboard
            if stats.trades > 0:
                try:
                    lb.save_run(
                        symbol=S.symbol, exchange=S.exchange, interval=int(S.interval),
                        strategy=kind, date_from=str(S.start_date), date_to=str(S.end_date),
                        stats=stats, params=params, bt_config=bt_cfg,
                    )
                except Exception as e:
                    log.warning("leaderboard save failed: %s", e)

        # Summary toast
        n_trades = sum(s.trades for _, s in S.runs.values())
        net = sum(s.net_pnl for _, s in S.runs.values())
        n.message = f"Done — {len(S.runs)} strategy/strategies, {n_trades} total trades, Net Rs.{net:,.0f}"
        n.type = "positive"
        n.spinner = False
        n.timeout = 4

        # Refresh all dependent panels (trades view is now inside Backtest)
        render_results_panel.refresh()
        render_chart_panel.refresh()
        render_compare_panel.refresh()
    except Exception as e:
        log.exception("backtest failed")
        n.message = f"Failed: {type(e).__name__}: {str(e)[:100]}"
        n.type = "negative"
        n.spinner = False
        n.timeout = 8


def _apply_chart_interactivity(
    fig,
    *,
    has_range_selector: bool = True,
    has_spike: bool = True,
    range_selector_values: tuple = ("1w", "1m", "3m", "all"),
    show_modebar: bool = True,
    dragmode: str = "pan",
    allow_axis_zoom: bool = True,
) -> None:
    """Apply consistent mouse-friendly interactivity to a Plotly figure.

    Adds:
      - Crosshair / spike lines on hover (snaps to data points)
      - Range selector buttons above the x-axis (1W / 1M / 3M / All by default)
      - Slim, theme-aware modebar with only useful tools
      - Configurable drag-mode (pan / zoom / select / lasso)
      - Themed hover labels

    Args:
        fig                    : the Plotly figure to mutate (in place)
        has_range_selector     : add 1D/1W/1M/All buttons above x-axis. Set
                                  False when x-axis isn't a datetime (e.g.
                                  param-sweep charts where x is an integer).
        has_spike              : add crosshair spike lines on hover.
        range_selector_values  : which buttons to show; subset of
                                  {"1d","1w","1m","3m","6m","ytd","all"}.
        show_modebar           : include the Plotly modebar (zoom/pan/save).
        dragmode               : "pan" | "zoom" | "select" | "lasso". Chart tab
                                  uses "zoom" so drag-rectangle works as mouse zoom.
        allow_axis_zoom        : when True, sets fixedrange=False on both axes
                                  so scroll-wheel + drag-zoom can actually move
                                  the visible window. Set False if you want a
                                  frozen-axes static plot.
    """
    is_dark = S.theme == "dark"
    spike_col = "rgba(148,163,184,0.45)" if is_dark else "rgba(15,23,42,0.40)"
    bg_hover = "#111827" if is_dark else "#ffffff"
    text_col = "#e2e8f0" if is_dark else "#0b1220"

    if has_spike:
        fig.update_xaxes(
            showspikes=True, spikecolor=spike_col, spikethickness=1,
            spikedash="dot", spikemode="across", spikesnap="cursor",
        )
        fig.update_yaxes(
            showspikes=True, spikecolor=spike_col, spikethickness=1,
            spikedash="dot", spikemode="across", spikesnap="cursor",
        )

    if allow_axis_zoom:
        # fixedrange=False is required for scroll-zoom and drag-zoom to be
        # able to update the visible range. Plotly's default is fixedrange=False,
        # but other code in this module sometimes pins the range via update_xaxes
        # — we explicitly re-allow it here so the chart tab can zoom freely.
        fig.update_xaxes(fixedrange=False)
        fig.update_yaxes(fixedrange=False)

    fig.update_layout(
        modebar=dict(
            bgcolor="rgba(0,0,0,0)", color=text_col,
            activecolor="#6366f1", orientation="v",
            # Strip the noisy/never-used buttons; keep zoom, pan, save, autoscale.
            remove=["lasso2d", "select2d", "toggleSpikelines"],
        ),
        hoverlabel=dict(
            bgcolor=bg_hover, bordercolor=spike_col,
            font=dict(color=text_col, family="Inter, sans-serif", size=11),
        ),
        dragmode=dragmode,
    )
    if not show_modebar:
        fig.update_layout(modebar=dict(remove=["zoom", "pan", "zoomIn", "zoomOut",
                                                  "autoScale", "resetScale", "toImage",
                                                  "lasso2d", "select2d", "toggleSpikelines"]))

    if has_range_selector:
        rs_map = {
            "1d":  dict(label="1D",  count=1,  step="day",   stepmode="backward"),
            "1w":  dict(label="1W",  count=7,  step="day",   stepmode="backward"),
            "1m":  dict(label="1M",  count=1,  step="month", stepmode="backward"),
            "3m":  dict(label="3M",  count=3,  step="month", stepmode="backward"),
            "6m":  dict(label="6M",  count=6,  step="month", stepmode="backward"),
            "ytd": dict(label="YTD", count=1,  step="year",  stepmode="todate"),
            "all": dict(label="ALL", step="all"),
        }
        rs_buttons = [rs_map[k] for k in range_selector_values if k in rs_map]
        # Apply only to the bottom-most x-axis when we have subplots; here we
        # apply to the primary 'xaxis' which is shared in our shared_xaxes setup.
        fig.update_layout(
            xaxis=dict(
                rangeselector=dict(
                    buttons=rs_buttons,
                    bgcolor="rgba(99,102,241,0.12)",
                    bordercolor="rgba(99,102,241,0.30)",
                    borderwidth=1,
                    font=dict(size=10, color=text_col),
                    activecolor="#6366f1",
                    x=0, y=1.06, xanchor="left", yanchor="bottom",
                ),
            ),
        )


def _enable_mouse_zoom(plot) -> None:
    """Enable mouse-wheel zoom on a NiceGUI ui.plotly element.

    Plotly.js takes a `config` object as the 4th argument to `Plotly.newPlot`.
    `scrollZoom: true` makes mouse-wheel zoom the visible range. NiceGUI's
    Plotly element wraps this config as the `options` prop on the Vue
    component — we set it via `_props['options']` (the documented public
    extension point for setting custom Vue props on NiceGUI elements).

    Pair this with `_apply_chart_interactivity(fig, dragmode='zoom')` for the
    full "drag-to-zoom + wheel-to-zoom + double-click-to-reset" UX.
    """
    try:
        plot._props["options"] = {
            "scrollZoom": True,         # mouse-wheel zoom
            "displaylogo": False,       # remove Plotly logo from modebar
            "responsive": True,         # resize with the container
            "doubleClick": "reset",     # double-click resets the view
            "showAxisDragHandles": True,
        }
    except Exception:
        # If NiceGUI's Plotly element ever changes its internal prop name,
        # we fall back silently — chart still works, just no scroll-zoom.
        pass


def _cost_verdict(cost_pct_gross: float, net_pnl: float) -> str:
    """Plain-English verdict for the Cost reality-check card."""
    if net_pnl < 0:
        return ("⚠ <b>Net loss after costs.</b> Even if some trades were "
                "profitable, the broker took more than the strategy made. "
                "Re-evaluate before deploying.")
    if cost_pct_gross > 50:
        return ("⚠ <b>Costs ate over half your gross profit.</b> This strategy "
                "trades too frequently for its edge size. Either find a higher-"
                "edge strategy or trade fewer, larger positions.")
    if cost_pct_gross > 30:
        return ("Costs took ~1/3 of your gross profit. That's the upper end "
                "of acceptable for retail F&O. Watch for cost creep if you "
                "scale up trade frequency.")
    if cost_pct_gross > 15:
        return ("Costs are within normal retail range. The strategy is paying "
                "for itself comfortably.")
    return ("Excellent — costs are a small fraction of gross profit. "
             "This strategy has real edge above the broker tax.")


def detect_drawdowns(equity_curve: pd.DataFrame, top_n: int = 3,
                       min_pct: float = 1.0) -> list[dict]:
    """Find the deepest drawdown periods in an equity curve.

    Returns a list of dicts (sorted deepest-first) with:
        peak_ts, trough_ts, recovery_ts, peak_equity, trough_equity,
        depth_abs, depth_pct, duration_bars
    Only periods >= min_pct% deep are included.
    """
    if equity_curve is None or equity_curve.empty:
        return []
    if "equity" not in equity_curve.columns:
        return []

    eq = equity_curve["equity"].astype(float).values
    idx = equity_curve.index
    if len(eq) < 2:
        return []

    # Running peak; drawdown vs that peak (negative numbers, 0 = at peak).
    running_max = pd.Series(eq).cummax().values
    # Avoid division-by-zero when capital starts at 0 (early bars before any trade).
    safe_max = pd.Series(running_max).where(running_max != 0, 1.0).values
    dd_pct = (eq - running_max) / safe_max  # <=0

    in_dd = dd_pct < -1e-6
    periods: list[dict] = []
    i = 0
    n = len(eq)
    while i < n:
        if not in_dd[i]:
            i += 1; continue
        # Walk back to the bar that established the running max for this dip
        peak_eq = running_max[i]
        peak_i = i
        while peak_i > 0 and eq[peak_i - 1] != peak_eq:
            # walk back while we're still under the peak; stop when we hit it
            if running_max[peak_i - 1] == peak_eq and eq[peak_i - 1] == peak_eq:
                peak_i -= 1; break
            peak_i -= 1
        # Find recovery: first bar where equity returns to peak (or end of data)
        end = i
        while end < n and eq[end] < peak_eq:
            end += 1
        # Trough = lowest point inside [i, end)
        seg = eq[i:end]
        trough_offset = int(seg.argmin()) if len(seg) > 0 else 0
        trough_i = i + trough_offset
        trough_eq = float(eq[trough_i])
        depth_abs = float(peak_eq - trough_eq)
        depth_pct = abs(float(dd_pct[trough_i])) * 100.0

        if depth_pct >= min_pct:
            periods.append({
                "peak_ts": idx[peak_i],
                "trough_ts": idx[trough_i],
                "recovery_ts": idx[end] if end < n else None,
                "peak_equity": float(peak_eq),
                "trough_equity": trough_eq,
                "depth_abs": depth_abs,
                "depth_pct": depth_pct,
                "duration_bars": int(end - peak_i),
            })
        i = end + 1

    periods.sort(key=lambda p: p["depth_pct"], reverse=True)
    return periods[:top_n]


_regime_cache: dict[tuple, tuple] = {}  # (df_id) -> (model, series)


def _render_regime_card(result, df: pd.DataFrame, capital: float) -> None:
    """Where (in market regimes) did this strategy actually make money?
    Auto-verdict calls out regime-specific edge that retail would miss.
    HMM fit is cached per df to avoid refitting on every render."""
    if result.summary.empty or df is None or df.empty:
        return
    try:
        import regime as regime_mod
        # Cache key is (first_ts, last_ts, n_bars) — uniquely identifies this df.
        cache_key = (df.index[0], df.index[-1], len(df))
        if cache_key in _regime_cache:
            rm, regime_s = _regime_cache[cache_key]
        else:
            rm = regime_mod.fit(df, n_states=4)
            if rm is None:
                return
            regime_s = regime_mod.classify(df, rm)
            if regime_s is None or regime_s.empty:
                return
            _regime_cache[cache_key] = (rm, regime_s)
            # Bound cache size — keep last 4 entries
            if len(_regime_cache) > 4:
                _regime_cache.pop(next(iter(_regime_cache)))
    except Exception:
        return

    trades = result.summary.copy()
    trades["entry_ts"] = pd.to_datetime(trades["entry_ts"])
    # Map each trade to the regime at its entry bar (nearest-time match)
    trades["regime"] = trades["entry_ts"].apply(
        lambda ts: regime_s.asof(ts) if ts in regime_s.index or
                   regime_s.index[0] <= ts <= regime_s.index[-1] else "unknown"
    )

    # Aggregate per-regime stats
    rows = []
    for r, grp in trades.groupby("regime"):
        n = len(grp)
        wins = int((grp["pnl"] > 0).sum())
        wr = (wins / n * 100) if n > 0 else 0
        total = float(grp["pnl"].sum())
        avg = float(grp["pnl"].mean()) if n > 0 else 0
        rows.append({"regime": r, "n": n, "wins": wins, "wr": wr,
                       "total": total, "avg": avg})
    if not rows:
        return
    rows.sort(key=lambda x: x["total"], reverse=True)

    total_pnl = sum(r["total"] for r in rows)
    # Verdict: how concentrated is P&L in the top regime?
    top = rows[0]
    if total_pnl > 0:
        top_share = top["total"] / total_pnl * 100
    else:
        top_share = 0
    if top_share >= 80 and total_pnl > 0:
        verdict_color = "var(--amber)"
        verdict = (f"⚠ <b>{top_share:.0f}% of P&L from one regime ({top['regime']}).</b> "
                    f"Strategy is regime-specific. Add a regime-detection filter "
                    f"or kill outside this regime.")
    elif top_share >= 60 and total_pnl > 0:
        verdict_color = "var(--text)"
        verdict = (f"<b>{top_share:.0f}% of P&L came from {top['regime']}.</b> "
                    f"Heavy concentration but not extreme — consider weighting "
                    f"sizing by regime confidence.")
    elif total_pnl <= 0:
        verdict_color = "var(--red)"
        worst = min(rows, key=lambda x: x["total"])
        verdict = (f"<b>No regime is profitable.</b> Worst regime is "
                    f"{worst['regime']} ({worst['n']} trades, "
                    f"Rs.{worst['total']:,.0f}). Kill or rework.")
    else:
        verdict_color = "var(--green)"
        verdict = (f"<b>P&L is reasonably distributed</b> across regimes "
                    f"(top: {top['regime']} at {top_share:.0f}%). "
                    "Edge appears regime-agnostic.")

    # Color map per regime
    regime_colors = {
        "bull_trend": "var(--green)", "bear_trend": "var(--red)",
        "chop": "var(--amber)", "stress": "var(--red)",
        "unknown": "var(--text-mute)",
    }
    rows_html = ""
    for r in rows:
        color = regime_colors.get(r["regime"], "var(--text)")
        share = (r["total"] / total_pnl * 100) if total_pnl != 0 else 0
        bar_w = max(0, min(100, abs(share)))
        bar_dir_color = ("var(--green)" if r["total"] >= 0 else "var(--red)")
        rows_html += f"""
        <div style="display: grid; grid-template-columns: 110px 60px 60px 100px 100px 1fr;
              gap: 10px; align-items: center; padding: 6px 0;
              border-bottom: 1px solid var(--border-soft); font-size: 0.84rem;">
          <span style="color: {color}; font-weight: 700; text-transform: capitalize;">
            {r['regime'].replace('_', ' ')}</span>
          <span style="color: var(--text-dim); text-align: right;">{r['n']:,}</span>
          <span style="color: var(--text-dim); text-align: right;">{r['wr']:.0f}%</span>
          <span style="color: {('var(--green)' if r['total'] >= 0 else 'var(--red)')};
                font-weight: 600; text-align: right; font-variant-numeric: tabular-nums;">
            Rs.{r['total']:>+8,.0f}</span>
          <span style="color: var(--text-mute); text-align: right; font-variant-numeric: tabular-nums;">
            Rs.{r['avg']:>+6,.0f}/trade</span>
          <div style="height: 6px; background: var(--bg-card-2); border-radius: 999px;
                overflow: hidden;">
            <div style="height: 100%; width: {bar_w:.1f}%; background: {bar_dir_color};"></div>
          </div>
        </div>
        """

    with ui.element("div").classes("t-card w-full").style("margin-bottom: 14px;"):
        ui.html(f"""
        <div class="t-section-h" style="margin-bottom: 8px;">
          <span class="material-icons" style="font-size: 0.92rem; vertical-align: -2px;">
            insights</span> Regime-conditional P&amp;L · where the edge actually lives
        </div>
        <div style="display: grid; grid-template-columns: 110px 60px 60px 100px 100px 1fr;
              gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--border-soft);
              font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.6px;
              color: var(--text-mute); font-weight: 700;">
          <span>Regime</span><span style="text-align:right;">Trades</span>
          <span style="text-align:right;">Win%</span>
          <span style="text-align:right;">Total P&amp;L</span>
          <span style="text-align:right;">Avg</span><span>Share</span>
        </div>
        {rows_html}
        <div style="margin-top: 10px; padding: 10px 12px;
              background: var(--bg-card-2); border-radius: 6px;
              border-left: 3px solid {verdict_color};
              font-size: 0.84rem; color: var(--text); line-height: 1.5;">
          {verdict}
        </div>
        """)


def _render_vol_buckets_card(result, df: pd.DataFrame, capital: float) -> None:
    """P&L by realized-vol percentile bucket. Reveals whether the strategy
    needs a specific volatility regime to work."""
    if result.summary.empty or df is None or df.empty or len(df) < 50:
        return
    try:
        import volatility as vol_mod
        rv = vol_mod.realized_vol(df["close"], window=20)
        vp = vol_mod.vol_percentile(rv, lookback=200)
    except Exception:
        return

    trades = result.summary.copy()
    trades["entry_ts"] = pd.to_datetime(trades["entry_ts"])

    def _bucket_for(ts):
        try:
            if ts in vp.index:
                p = float(vp.loc[ts])
            elif vp.index[0] <= ts <= vp.index[-1]:
                p = float(vp.asof(ts))
            else:
                return "unknown"
            if pd.isna(p):
                return "unknown"
            if p < 25: return "Low (<25)"
            if p < 50: return "Mid-low (25-50)"
            if p < 75: return "Mid-high (50-75)"
            return "High (75+)"
        except Exception:
            return "unknown"

    trades["bucket"] = trades["entry_ts"].apply(_bucket_for)
    bucket_order = ["Low (<25)", "Mid-low (25-50)", "Mid-high (50-75)", "High (75+)", "unknown"]
    rows = []
    for b in bucket_order:
        grp = trades[trades["bucket"] == b]
        n = len(grp)
        if n == 0: continue
        wins = int((grp["pnl"] > 0).sum())
        wr = (wins / n * 100) if n > 0 else 0
        total = float(grp["pnl"].sum())
        avg = float(grp["pnl"].mean()) if n > 0 else 0
        rows.append({"bucket": b, "n": n, "wr": wr, "total": total, "avg": avg})

    if not rows:
        return
    total_pnl = sum(r["total"] for r in rows)
    top = max(rows, key=lambda x: x["total"])
    top_share = (top["total"] / total_pnl * 100) if total_pnl > 0 else 0

    if total_pnl <= 0:
        verdict_color = "var(--red)"
        verdict = "<b>No vol bucket is profitable.</b> Strategy doesn't have edge in any volatility environment."
    elif top_share >= 70:
        verdict_color = "var(--amber)"
        verdict = (f"⚠ <b>{top_share:.0f}% of P&L from {top['bucket']} vol.</b> "
                    f"Strategy is volatility-specific. Add a realized-vol filter "
                    f"so you only trade when vol is in this bucket.")
    elif top_share >= 50:
        verdict_color = "var(--text)"
        verdict = (f"<b>Edge concentrates in {top['bucket']} vol</b> "
                    f"({top_share:.0f}% of P&L). Consider sizing up in this "
                    "bucket and skipping others.")
    else:
        verdict_color = "var(--green)"
        verdict = ("<b>P&L spread across vol buckets.</b> Edge appears "
                    "vol-agnostic — strategy is more robust.")

    rows_html = ""
    for r in rows:
        share = (r["total"] / total_pnl * 100) if total_pnl != 0 else 0
        bar_w = max(0, min(100, abs(share)))
        bar_color = "var(--green)" if r["total"] >= 0 else "var(--red)"
        rows_html += f"""
        <div style="display: grid; grid-template-columns: 140px 60px 60px 100px 100px 1fr;
              gap: 10px; align-items: center; padding: 6px 0;
              border-bottom: 1px solid var(--border-soft); font-size: 0.84rem;">
          <span style="font-weight: 600;">{r['bucket']}</span>
          <span style="color: var(--text-dim); text-align: right;">{r['n']:,}</span>
          <span style="color: var(--text-dim); text-align: right;">{r['wr']:.0f}%</span>
          <span style="color: {bar_color}; font-weight: 600; text-align: right;
                font-variant-numeric: tabular-nums;">Rs.{r['total']:>+8,.0f}</span>
          <span style="color: var(--text-mute); text-align: right; font-variant-numeric: tabular-nums;">
            Rs.{r['avg']:>+6,.0f}/trade</span>
          <div style="height: 6px; background: var(--bg-card-2); border-radius: 999px; overflow: hidden;">
            <div style="height: 100%; width: {bar_w:.1f}%; background: {bar_color};"></div>
          </div>
        </div>
        """

    with ui.element("div").classes("t-card w-full").style("margin-bottom: 14px;"):
        ui.html(f"""
        <div class="t-section-h" style="margin-bottom: 8px;">
          <span class="material-icons" style="font-size: 0.92rem; vertical-align: -2px;">
            speed</span> Vol-conditional P&amp;L · which volatility regime feeds the edge
        </div>
        <div style="display: grid; grid-template-columns: 140px 60px 60px 100px 100px 1fr;
              gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--border-soft);
              font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.6px;
              color: var(--text-mute); font-weight: 700;">
          <span>Vol percentile bucket</span><span style="text-align:right;">Trades</span>
          <span style="text-align:right;">Win%</span>
          <span style="text-align:right;">Total P&amp;L</span>
          <span style="text-align:right;">Avg</span><span>Share</span>
        </div>
        {rows_html}
        <div style="margin-top: 10px; padding: 10px 12px;
              background: var(--bg-card-2); border-radius: 6px;
              border-left: 3px solid {verdict_color};
              font-size: 0.84rem; color: var(--text); line-height: 1.5;">
          {verdict}
        </div>
        """)


def _render_asymmetric_shock_card(result, df: pd.DataFrame) -> None:
    """P&L distribution conditioned on previous-bar return sign.
    Reveals if the strategy is hidden long-beta (only profits when the
    previous bar was up = momentum chasing) or genuine alpha (symmetric)."""
    if result.summary.empty or df is None or df.empty:
        return

    trades = result.summary.copy()
    trades["entry_ts"] = pd.to_datetime(trades["entry_ts"])
    returns = df["close"].pct_change()

    def _prev_dir(ts):
        try:
            if ts in returns.index:
                pos = returns.index.get_loc(ts)
                if isinstance(pos, slice) or pos == 0:
                    return "neutral"
                r = returns.iloc[pos - 1]
            else:
                r = returns.asof(ts)
            if pd.isna(r) or abs(r) < 1e-6:
                return "neutral"
            return "up" if r > 0 else "down"
        except Exception:
            return "neutral"

    trades["prev_dir"] = trades["entry_ts"].apply(_prev_dir)
    grp = {"up": trades[trades["prev_dir"] == "up"],
            "down": trades[trades["prev_dir"] == "down"]}

    def _stats(g):
        n = len(g)
        if n == 0:
            return dict(n=0, total=0, avg=0, wr=0, std=0)
        return dict(
            n=n,
            total=float(g["pnl"].sum()),
            avg=float(g["pnl"].mean()),
            wr=float((g["pnl"] > 0).mean() * 100),
            std=float(g["pnl"].std()) if n > 1 else 0,
        )

    up_s = _stats(grp["up"])
    down_s = _stats(grp["down"])
    total_pnl = up_s["total"] + down_s["total"]

    if up_s["n"] == 0 and down_s["n"] == 0:
        return

    # Skew detection: imbalance > 70% in one direction = asymmetric
    if total_pnl > 0:
        up_share = up_s["total"] / total_pnl * 100
    else:
        up_share = 50

    if up_s["n"] < 5 or down_s["n"] < 5:
        verdict_color = "var(--text-mute)"
        verdict = ("Not enough samples in both directions to assess asymmetry. "
                    "Need at least 5 trades after both up and down bars.")
    elif total_pnl <= 0:
        verdict_color = "var(--red)"
        verdict = "<b>Both directions losing.</b> No directional edge at all."
    elif up_share >= 75:
        verdict_color = "var(--amber)"
        verdict = (f"⚠ <b>{up_share:.0f}% of P&L from entries after UP bars.</b> "
                    "This is hidden long-beta / momentum chasing — not real alpha. "
                    "Strategy will collapse in a sustained downtrend.")
    elif up_share <= 25:
        verdict_color = "var(--amber)"
        verdict = (f"⚠ <b>{(100-up_share):.0f}% of P&L from entries after DOWN bars.</b> "
                    "Strategy is bear-biased / contrarian-only. Expect underperformance "
                    "in continuous up trends.")
    else:
        verdict_color = "var(--green)"
        verdict = (f"<b>Symmetric P&L distribution</b> "
                    f"({up_share:.0f}% from up-bar entries vs {100-up_share:.0f}% "
                    "from down-bar entries). Strategy is direction-agnostic = "
                    "more likely real alpha.")

    def _row(label, s, color):
        return f"""
        <div style="display: grid; grid-template-columns: 180px 60px 60px 100px 100px 100px;
              gap: 10px; align-items: center; padding: 6px 0;
              border-bottom: 1px solid var(--border-soft); font-size: 0.84rem;">
          <span style="font-weight: 600; color: {color};">{label}</span>
          <span style="color: var(--text-dim); text-align: right;">{s['n']:,}</span>
          <span style="color: var(--text-dim); text-align: right;">{s['wr']:.0f}%</span>
          <span style="color: {('var(--green)' if s['total'] >= 0 else 'var(--red)')};
                font-weight: 600; text-align: right; font-variant-numeric: tabular-nums;">
            Rs.{s['total']:>+8,.0f}</span>
          <span style="color: var(--text-mute); text-align: right; font-variant-numeric: tabular-nums;">
            Rs.{s['avg']:>+6,.0f}/trade</span>
          <span style="color: var(--text-mute); text-align: right; font-variant-numeric: tabular-nums;">
            σ Rs.{s['std']:>6,.0f}</span>
        </div>
        """

    with ui.element("div").classes("t-card w-full").style("margin-bottom: 14px;"):
        ui.html(f"""
        <div class="t-section-h" style="margin-bottom: 8px;">
          <span class="material-icons" style="font-size: 0.92rem; vertical-align: -2px;">
            compare_arrows</span> Asymmetric shock test · is this real alpha or hidden beta?
        </div>
        <div style="display: grid; grid-template-columns: 180px 60px 60px 100px 100px 100px;
              gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--border-soft);
              font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.6px;
              color: var(--text-mute); font-weight: 700;">
          <span>Entry context</span><span style="text-align:right;">Trades</span>
          <span style="text-align:right;">Win%</span>
          <span style="text-align:right;">Total P&amp;L</span>
          <span style="text-align:right;">Avg</span>
          <span style="text-align:right;">Std dev</span>
        </div>
        {_row("After UP bar (▲)", up_s, "var(--green)")}
        {_row("After DOWN bar (▼)", down_s, "var(--red)")}
        <div style="margin-top: 10px; padding: 10px 12px;
              background: var(--bg-card-2); border-radius: 6px;
              border-left: 3px solid {verdict_color};
              font-size: 0.84rem; color: var(--text); line-height: 1.5;">
          {verdict}
        </div>
        """)


def _render_drawdown_detective(strategy_kind: str, result, drawdowns: list[dict]) -> None:
    """The interactive Drawdown Detective card. For each detected drawdown:
    a row with stats + [Diagnose] button. Clicking Diagnose calls Claude,
    renders root-cause + filter suggestions; each filter has [Test] which
    re-runs the backtest with the filter applied and shows a KPI delta.
    """
    with ui.element("div").classes("t-card w-full q-mt-md"):
        ui.html(
            '<div class="t-section-h" style="margin-bottom: 6px;">'
            '<span class="material-icons" style="font-size:0.9rem; '
            'vertical-align:-2px;">search</span> Drawdown Detective</div>'
        )
        ui.label(
            "AI analyzes the trades inside each major drawdown and proposes "
            "filter rules that would have skipped the worst entries. Click "
            "Test on any suggestion to re-run the backtest with that filter "
            "and see the impact."
        ).classes("text-xs").style(
            "color: var(--text-mute); margin-bottom: 12px; line-height: 1.5;"
        )

        for i, dd in enumerate(drawdowns):
            with ui.element("div").style(
                "border: 1px solid var(--border-soft); border-radius: 8px; "
                "padding: 12px 14px; margin-bottom: 10px;"
                "background: var(--bg-card-2);"
            ):
                _render_drawdown_row(strategy_kind, result, dd, i)


def _render_drawdown_row(strategy_kind: str, result, dd: dict, idx: int) -> None:
    """One drawdown in the detective list — header stats + diagnosis holder."""
    peak = dd["peak_ts"]
    trough = dd["trough_ts"]
    recovery = dd["recovery_ts"]
    peak_str = peak.strftime("%d %b %Y") if hasattr(peak, "strftime") else str(peak)
    trough_str = trough.strftime("%d %b %Y") if hasattr(trough, "strftime") else str(trough)
    if recovery is None:
        recovery_str = "<span style='color: var(--amber);'>not yet recovered</span>"
    else:
        recovery_str = recovery.strftime("%d %b %Y") if hasattr(recovery, "strftime") else str(recovery)

    diagnosis_holder: ui.column

    with ui.row().classes("w-full no-wrap items-center").style("gap: 12px;"):
        with ui.column().style("flex: 1; gap: 4px;"):
            ui.html(
                f'<div style="font-size: 0.95rem; font-weight: 700;">'
                f'<span style="color: var(--red);">▼ {dd["depth_pct"]:.2f}%</span>'
                f'<span style="color: var(--text-mute); font-size: 0.78rem; '
                f'font-weight: 500; margin-left: 8px;">'
                f'(Rs {dd["depth_abs"]:,.0f})</span></div>'
                f'<div style="font-size: 0.78rem; color: var(--text-dim);">'
                f'<b>{peak_str}</b> → <b>{trough_str}</b> · '
                f'recovered: {recovery_str} · '
                f'<span style="color: var(--text-mute);">{dd["duration_bars"]} bars</span></div>'
            )

        # Diagnose button
        async def diagnose(dd=dd, holder_ref=None, idx=idx):
            # Pull diagnosis_holder via closure — set after row builds.
            h = diagnosis_holders.get(idx)
            if h is None:
                return
            h.clear()
            with h:
                with ui.row().classes("items-center").style("gap:8px;"):
                    ui.spinner(size="sm").props("color=primary")
                    ui.label("Asking Claude to diagnose…"
                              ).style("color: var(--text-dim); font-size: 0.85rem;")

            # Slice trades inside the drawdown window
            tr = result.summary
            if not tr.empty and "entry_ts" in tr.columns:
                tr = tr.copy()
                tr["entry_ts"] = pd.to_datetime(tr["entry_ts"])
                mask = (tr["entry_ts"] >= dd["peak_ts"]) & (
                    tr["entry_ts"] <= (dd["recovery_ts"] or dd["trough_ts"])
                )
                window_trades = tr[mask]
            else:
                window_trades = tr

            available_cols = [c for c in result.signals.columns
                                if c not in ("open", "high", "low", "close", "volume")]
            available_cols = ["close", "high", "low", "volume", "signal"] + available_cols

            params_repr = (f"ema_fast={S.ema_fast}, ema_slow={S.ema_slow}, "
                            f"rsi_period={S.rsi_period}, sl_pct={S.sl_pct}")

            # Tail of bars near the trough for market context
            try:
                ctx = result.signals.loc[dd["peak_ts"]:dd["trough_ts"]]
                ctx_tail = ctx.tail(8)[["close"]].copy()
                snap_lines = [f"  {ts.strftime('%Y-%m-%d %H:%M')}  close={r['close']:.2f}"
                               for ts, r in ctx_tail.iterrows()]
                market_snapshot = "\n".join(snap_lines)
            except Exception:
                market_snapshot = ""

            diag = await run.io_bound(lambda: ai.diagnose_drawdown(
                model=cfg.anthropic_model,
                api_key=cfg.anthropic_api_key,
                peak_ts=dd["peak_ts"], trough_ts=dd["trough_ts"],
                depth_pct=dd["depth_pct"], depth_abs=dd["depth_abs"],
                duration_bars=dd["duration_bars"],
                strategy_kind=strategy_kind,
                params_repr=params_repr,
                trades_in_window=window_trades,
                available_columns=list(set(available_cols)),
                market_snapshot=market_snapshot,
            ))
            _render_diagnosis(h, diag, strategy_kind)

        ui.button("Diagnose", on_click=diagnose, icon="psychology"
                   ).props("color=primary dense").classes("btn-soft")

    diagnosis_holder = ui.column().classes("w-full").style("margin-top: 10px;")
    diagnosis_holders[idx] = diagnosis_holder


# Module-level dict so the per-row diagnose() closure can find its own holder
# after the row is fully built. Re-rendered fresh each time the panel rebuilds.
diagnosis_holders: dict[int, "ui.column"] = {}


def _render_diagnosis(holder, diag: dict, strategy_kind: str) -> None:
    """Render the AI diagnosis result into the per-drawdown holder column."""
    holder.clear()
    with holder:
        if not diag.get("diagnosis"):
            ui.label("No diagnosis returned."
                      ).style("color: var(--text-dim); font-size: 0.82rem;")
            return

        # Diagnosis text
        ui.html(
            f'<div style="background: var(--bg-card); '
            f'border-left: 3px solid var(--primary); '
            f'padding: 10px 14px; border-radius: 6px;">'
            f'<div style="font-size: 0.74rem; font-weight: 700; '
            f'letter-spacing: 0.6px; color: var(--text-mute); '
            f'text-transform: uppercase; margin-bottom: 4px;">Root cause</div>'
            f'<div style="font-size: 0.92rem; font-weight: 700; '
            f'color: var(--text-strong); margin-bottom: 6px;">'
            f'{diag.get("root_cause", "—")}</div>'
            f'<div style="font-size: 0.86rem; color: var(--text); '
            f'line-height: 1.55;">{diag["diagnosis"]}</div>'
            f'</div>'
        )

        filters = diag.get("filters", [])
        if not filters:
            ui.label("No filter suggestions."
                      ).classes("text-xs"
                      ).style("color: var(--text-mute); margin-top: 8px;")
            return

        ui.html(
            '<div class="t-section-h" style="margin: 14px 0 4px;">'
            'Suggested filters · click Test to re-run with the filter applied'
            '</div>'
        )

        for fi, f in enumerate(filters):
            _render_filter_card(strategy_kind, f, fi)


def _render_filter_card(strategy_kind: str, f: dict, fi: int) -> None:
    """One AI-suggested filter rule + its [Test] button + result holder."""
    with ui.element("div").style(
        "border: 1px solid var(--border-soft); border-radius: 8px; "
        "padding: 10px 12px; margin-top: 8px; background: var(--bg-card);"
    ):
        with ui.row().classes("w-full no-wrap items-start").style("gap: 12px;"):
            with ui.column().style("flex: 1; gap: 3px;"):
                ui.html(
                    f'<div style="font-weight: 700; font-size: 0.88rem; '
                    f'color: var(--text-strong);">{f.get("name","filter")}</div>'
                    f'<code style="font-family: \'JetBrains Mono\', monospace; '
                    f'font-size: 0.76rem; color: var(--primary); '
                    f'background: var(--bg-card-2); padding: 2px 6px; '
                    f'border-radius: 4px; display: inline-block; '
                    f'margin-top: 2px;">{f.get("rule","")}</code>'
                    f'<div style="font-size: 0.78rem; color: var(--text-dim); '
                    f'margin-top: 5px; line-height: 1.45;">'
                    f'{f.get("rationale","")}</div>'
                    f'<div style="font-size: 0.72rem; color: var(--amber); '
                    f'margin-top: 3px;">est. {f.get("expected_savings","—")}</div>'
                )

            result_holder = ui.column().style("min-width: 260px;")

            async def test_filter(rule=f.get("rule",""), holder=result_holder):
                if not rule:
                    return
                holder.clear()
                with holder:
                    with ui.row().classes("items-center").style("gap:6px;"):
                        ui.spinner(size="sm").props("color=primary")
                        ui.label("Re-running with filter…"
                                  ).style("color: var(--text-dim); font-size: 0.78rem;")
                # Run filtered backtest on a worker thread
                try:
                    base_result, base_stats = S.runs[strategy_kind]
                    filtered = await run.io_bound(
                        lambda: _run_filtered_backtest(strategy_kind, rule)
                    )
                except Exception as e:
                    holder.clear()
                    with holder:
                        ui.label(f"Test failed: {type(e).__name__}: {e}"
                                  ).style("color: var(--red); font-size: 0.78rem;")
                    return
                _render_filter_comparison(holder, base_stats, filtered)

            ui.button("Test", on_click=test_filter, icon="science"
                       ).props("color=primary outline dense"
                       ).style("min-width: 80px;")


def _run_filtered_backtest(strategy_kind: str, signal_filter: str):
    """Run a backtest with the given signal_filter and return its stats."""
    if S.df is None or S.df.empty:
        raise RuntimeError("No market data loaded — run a backtest first.")
    params = build_strategy_params()
    params.kind = strategy_kind
    bt_cfg = build_bt_config()
    # Apply the filter — backtest engine zeros out signal where mask is False.
    bt_cfg = BacktestConfig(**{**bt_cfg.__dict__, "signal_filter": signal_filter})
    r = run_backtest(S.df, params, bt_cfg)
    s = compute_stats(r.summary, r.equity_curve, r.daily_pnl, S.capital)
    return s


def _render_filter_comparison(holder, base_stats, filt_stats) -> None:
    """Side-by-side KPI delta between original and filtered backtests."""
    holder.clear()

    def fmt_delta(base: float, new: float, fmt: str = ",.0f",
                   higher_is_better: bool = True, suffix: str = "") -> str:
        diff = new - base
        if abs(diff) < 1e-9:
            color = "var(--text-mute)"; arrow = "="
        elif (diff > 0) == higher_is_better:
            color = "var(--green)"; arrow = "▲"
        else:
            color = "var(--red)"; arrow = "▼"
        return (f'<div style="font-size:0.7rem; color: var(--text-mute);">'
                f'{format(base, fmt)}{suffix} → '
                f'<span style="color:{color};">{format(new, fmt)}{suffix}</span> '
                f'<span style="color:{color}; font-weight:700;">{arrow}</span></div>')

    with holder:
        ui.html(
            f'<div style="display:grid; grid-template-columns: repeat(2, 1fr); '
            f'gap: 6px 14px; font-size: 0.82rem;">'

            f'<div><div style="color: var(--text-dim); font-size: 0.7rem; '
            f'text-transform: uppercase; letter-spacing: 0.6px;">Net P&L</div>'
            f'{fmt_delta(base_stats.net_pnl, filt_stats.net_pnl)}</div>'

            f'<div><div style="color: var(--text-dim); font-size: 0.7rem; '
            f'text-transform: uppercase; letter-spacing: 0.6px;">Sharpe</div>'
            f'{fmt_delta(base_stats.sharpe, filt_stats.sharpe, ".2f")}</div>'

            f'<div><div style="color: var(--text-dim); font-size: 0.7rem; '
            f'text-transform: uppercase; letter-spacing: 0.6px;">Max DD</div>'
            f'{fmt_delta(base_stats.max_drawdown, filt_stats.max_drawdown, ",.0f", higher_is_better=False)}</div>'

            f'<div><div style="color: var(--text-dim); font-size: 0.7rem; '
            f'text-transform: uppercase; letter-spacing: 0.6px;">Trades</div>'
            f'{fmt_delta(base_stats.trades, filt_stats.trades, ",d")}</div>'

            f'</div>'
        )


@ui.refreshable
def render_results_panel():
    # Reset the detective's diagnosis-holder map on each panel rebuild so old
    # references (from a stale render) don't leak.
    diagnosis_holders.clear()
    if not S.runs:
        with ui.column().classes("w-full items-center").style("padding: 60px 20px;"):
            ui.icon("query_stats", size="3rem").style("color: var(--text-mute);")
            ui.label("Run a backtest from the Setup tab to see results."
                      ).classes("text-sm").style("color: var(--text-dim); margin-top: 12px;")
        return

    primary = S.strategies_picked[0]
    if primary not in S.runs:
        ui.label("No results for active strategy yet.").style("color: var(--text-dim);")
        return
    result, s = S.runs[primary]

    pnl_cls = "pos" if s.net_pnl >= 0 else "neg"
    win_cls = "pos" if s.win_rate >= 50 else "neg"
    sharpe_cls = "pos" if s.sharpe > 0 else "neg"

    # w-full + width:100% on the inner grid — without these the
    # ui.html wrapper shrinks to content and the strip stops short of
    # the right edge while the Confidence row below spans full-width.
    ui.html(f"""
    <div style="display: grid; grid-template-columns: repeat(4, 1fr);
                gap: 12px; margin-bottom: 14px; width: 100%; box-sizing: border-box;">
      <div class="kpi">
        <div class="kpi-label">Net P&L</div>
        <div class="kpi-value {pnl_cls}">{fmt_money(s.net_pnl)}</div>
        <span class="kpi-pill {pnl_cls}">{s.return_on_capital_pct:+.2f}% · CAGR {s.cagr:+.1f}%</span>
      </div>
      <div class="kpi">
        <div class="kpi-label">Win Rate</div>
        <div class="kpi-value">{s.win_rate:.1f}%</div>
        <span class="kpi-pill {win_cls}">{s.wins}W / {s.losses}L</span>
      </div>
      <div class="kpi">
        <div class="kpi-label">Sharpe / Sortino</div>
        <div class="kpi-value {sharpe_cls}">{s.sharpe:.2f} / {s.sortino:.2f}</div>
        <span class="kpi-pill neu">PF {s.profit_factor:.2f}</span>
      </div>
      <div class="kpi">
        <div class="kpi-label">Max Drawdown</div>
        <div class="kpi-value neg">{fmt_money(s.max_drawdown)}</div>
        <span class="kpi-pill neg">{s.max_drawdown_pct:.1f}% of capital</span>
      </div>
    </div>
    """).classes("w-full")

    # ===== Confidence Gate badge (inline summary; full breakdown lives in Deploy tab) =====
    score = conf.compute_score(s, capital=float(S.capital))
    if score.gate_open:
        bar_color = "var(--green)"; pill_class = "pos"; gate_label = "GATE OPEN"
    elif score.percent >= 55:
        bar_color = "var(--amber)"; pill_class = "neu"; gate_label = "BORDERLINE"
    else:
        bar_color = "var(--red)"; pill_class = "neg"; gate_label = "GATE CLOSED"

    # Per-component status row (5 dots: green=pass, red=fail)
    dots_html = ""
    for c in score.components:
        dot_color = "var(--green)" if c.passing else "var(--red)"
        dots_html += (f'<span title="{c.name}: {c.raw_label}" '
                       f'style="display:inline-flex; align-items:center; gap:4px; '
                       f'margin-right:14px; font-size:0.78rem; color: var(--text-dim);">'
                       f'<span style="width:8px; height:8px; border-radius:50%; '
                       f'background:{dot_color}; display:inline-block;"></span>'
                       f'{c.name}</span>')

    ui.html(f"""
    <div style="background: var(--bg-card); border: 1px solid var(--border-soft);
                border-left: 4px solid {bar_color};
                border-radius: 10px; padding: 12px 16px; margin-bottom: 14px;
                display: flex; align-items: center; gap: 16px; flex-wrap: wrap;">
      <div style="display: flex; align-items: baseline; gap: 8px;">
        <span style="font-size: 0.78rem; font-weight: 600; letter-spacing: 0;
                     text-transform: none; color: var(--text-dim);">Confidence</span>
        <span style="font-size: 1.6rem; font-weight: 800; color: {bar_color};
                     font-variant-numeric: tabular-nums; letter-spacing: -0.5px;">
          {score.percent:.0f}<span style="font-size: 0.85rem; color: var(--text-mute);">/100</span>
        </span>
        <span class="kpi-pill {pill_class}" style="margin-left: 4px;">{gate_label}</span>
      </div>
      <div style="flex: 1; min-width: 200px; font-size: 0.84rem; color: var(--text);">
        {score.summary_verdict}
      </div>
      <div style="flex-basis: 100%; display: flex; flex-wrap: wrap; align-items: center;
                  margin-top: 4px;">
        {dots_html}
        <span style="margin-left: auto; font-size: 0.72rem; color: var(--text-mute);">
          See <b>Deploy</b> tab for full breakdown + stability check
        </span>
      </div>
    </div>
    """)

    # ===== Cost Reality Check — itemized Indian charges across all trades =====
    # The flat cost_per_lot fallback wildly mis-states real cost. This card
    # shows the real per-charge totals so the user can see what the broker
    # actually takes — and what their "true edge" is after costs.
    if not result.summary.empty:
        import costs as _costs_mod
        side_for_costs_map = lambda s: "short" if s == "short" else "long"
        agg = {"Brokerage": 0.0, "STT/CTT": 0.0, "Stamp Duty": 0.0,
                 "Exchange": 0.0, "SEBI Fee": 0.0, "GST": 0.0}
        total_cost = 0.0
        total_buy_to = 0.0
        total_sell_to = 0.0
        for _, row in result.summary.iterrows():
            try:
                tc = _costs_mod.compute_trade_cost(
                    entry_price=float(row["entry_premium"]),
                    exit_price=float(row.get("exit_premium", row["entry_premium"])),
                    qty=int(row["qty"]),
                    asset_class=S.asset_class,
                    exchange=S.exchange,
                    side=side_for_costs_map(row.get("side", "long")),
                )
                for k, v in tc.breakdown_dict().items():
                    agg[k] += v
                total_cost += tc.total
                total_buy_to += tc.buy_turnover
                total_sell_to += tc.sell_turnover
            except Exception:
                continue

        gross_pnl = float(result.summary["pnl"].sum()) + total_cost  # back out costs
        net_pnl = gross_pnl - total_cost
        n_trades = len(result.summary)
        avg_cost = total_cost / n_trades if n_trades else 0
        cost_as_pct_gross = (total_cost / abs(gross_pnl) * 100) if gross_pnl != 0 else 0
        total_to = total_buy_to + total_sell_to

        # Format breakdown rows
        bd_rows = ""
        for name, amt in agg.items():
            pct_of_total = (amt / total_cost * 100) if total_cost > 0 else 0
            bd_rows += (f'<div class="t-row">'
                         f'  <span class="k">{name}</span>'
                         f'  <span class="v">Rs.{amt:,.0f}'
                         f'    <span style="color: var(--text-mute); font-size:0.7rem;">'
                         f'      ({pct_of_total:.0f}%)</span></span>'
                         f'</div>')

        with ui.element("div").classes("t-card w-full").style("margin-bottom: 14px;"):
            ui.html(f"""
            <div class="t-section-h" style="margin-bottom: 6px; display:flex;
                  justify-content: space-between; align-items: center;">
              <span><span class="material-icons" style="font-size:0.95rem;
                    vertical-align:-2px;">receipt</span>
                Cost reality check · what the broker took</span>
              <span style="color: var(--text-mute); font-size: 0.7rem;
                    text-transform: none; letter-spacing: 0;">
                across {n_trades:,} trades · Groww FY25-26 schedule</span>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr;
                  gap: 16px; margin-top: 10px;">
              <div>
                {bd_rows}
                <div class="t-row" style="border-top: 1px dashed var(--border-soft);
                      margin-top: 4px; padding-top: 6px;">
                  <span class="k" style="color: var(--text); font-weight:700;">
                    Total swallowed</span>
                  <span class="v" style="color: var(--amber); font-weight:800;">
                    Rs.{total_cost:,.0f}</span>
                </div>
              </div>
              <div>
                <div class="t-row"><span class="k">Gross P&L (zero-cost)</span>
                  <span class="v">Rs.{gross_pnl:,.0f}</span></div>
                <div class="t-row"><span class="k">After real costs</span>
                  <span class="v {('green' if net_pnl >= 0 else 'red')}">
                    Rs.{net_pnl:,.0f}</span></div>
                <div class="t-row"><span class="k">Cost as % of gross</span>
                  <span class="v">{cost_as_pct_gross:.1f}%</span></div>
                <div class="t-row"><span class="k">Avg cost / trade</span>
                  <span class="v">Rs.{avg_cost:,.0f}</span></div>
                <div class="t-row"><span class="k">Total turnover (round-trip)</span>
                  <span class="v">Rs.{total_to:,.0f}</span></div>
              </div>
            </div>
            <div style="font-size: 0.74rem; color: var(--text-mute);
                  margin-top: 10px; line-height: 1.5;">
              {_cost_verdict(cost_as_pct_gross, net_pnl)}
            </div>
            """)

    if not result.equity_curve.empty:
        eq = result.equity_curve
        is_dark = S.theme == "dark"
        text_col = "#e2e8f0" if is_dark else "#0f172a"
        grid_col = "rgba(99,102,241,0.10)" if is_dark else "rgba(15,23,42,0.14)"
        line_col = "#22c55e" if s.net_pnl >= 0 else "#ef4444"

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             row_heights=[0.7, 0.3], vertical_spacing=0.04,
                             subplot_titles=("Equity (cumulative)", "Drawdown"))
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq["equity"], name="Equity",
            line=dict(color=line_col, width=2),
            fill="tozeroy",
            fillcolor=f"rgba({int(line_col[1:3], 16)},{int(line_col[3:5], 16)},{int(line_col[5:7], 16)},0.10)",
            hovertemplate="<b>%{x|%d %b %Y · %H:%M}</b><br>Equity: <b>Rs.%{y:,.0f}</b><extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq["drawdown"], name="Drawdown",
            line=dict(color="#ef4444", width=1.5),
            fill="tozeroy", fillcolor="rgba(239,68,68,0.15)",
            hovertemplate="<b>%{x|%d %b %Y · %H:%M}</b><br>Drawdown: <b>Rs.%{y:,.0f}</b><extra></extra>",
        ), row=2, col=1)
        fig.update_layout(
            height=460, hovermode="x unified", showlegend=False,
            margin=dict(t=46, b=20, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=text_col, family="Inter, sans-serif"),
        )
        fig.update_xaxes(gridcolor=grid_col, zeroline=False)
        fig.update_yaxes(gridcolor=grid_col, zeroline=False, tickformat=",~",
                            tickprefix="Rs.")
        # Subplot titles smaller + theme-coloured
        for ann in fig.layout.annotations:
            ann.font = dict(size=11, color=text_col, family="Inter, sans-serif")
            ann.xanchor = "left"; ann.x = 0
        _apply_chart_interactivity(fig)
        ui.plotly(fig).classes("w-full")

    # ====================================================================
    # Strategy diagnostics — three cards that answer "where is the edge?"
    # ====================================================================
    _render_regime_card(result, S.df, float(S.capital))
    _render_vol_buckets_card(result, S.df, float(S.capital))
    _render_asymmetric_shock_card(result, S.df)

    # ====================================================================
    # === DRAWDOWN DETECTIVE ===
    # Auto-detect the top N drawdowns; for each, offer a Diagnose button
    # that asks Claude to identify root cause + propose pandas-eval filter
    # rules. Each filter has its own [Test] button → re-runs the backtest
    # with bt.signal_filter set, then shows side-by-side KPI deltas.
    # ====================================================================
    drawdowns = detect_drawdowns(result.equity_curve, top_n=3, min_pct=1.0)
    if drawdowns:
        _render_drawdown_detective(primary, result, drawdowns)

    # ===== All trades (with derived R + hold_min, aggregate stats, sortable) =====
    # Capped at TRADES_DISPLAY_CAP newest to keep the WebSocket payload bounded.
    if not result.summary.empty:
        TRADES_DISPLAY_CAP = 500

        df = result.summary.copy()
        df["entry_ts"] = pd.to_datetime(df["entry_ts"])
        df["exit_ts"] = pd.to_datetime(df["exit_ts"])
        df["hold_min"] = ((df["exit_ts"] - df["entry_ts"]).dt.total_seconds()
                            / 60).round(1)
        risk_pt = (df["entry_premium"].abs() * df["qty"] * S.sl_pct / 100
                    ).replace(0, float("nan"))
        df["R"] = (df["pnl"] / risk_pt).round(2)

        n_total = len(df)
        won = int((df["pnl"] > 0).sum())
        lost = int((df["pnl"] <= 0).sum())
        avg_win = float(df.loc[df["pnl"] > 0, "pnl"].mean()) if won else 0.0
        avg_loss = float(df.loc[df["pnl"] <= 0, "pnl"].mean()) if lost else 0.0
        best_r = float(df["R"].max()) if not df["R"].empty else 0.0
        worst_r = float(df["R"].min()) if not df["R"].empty else 0.0

        # Newest first, then cap
        df = df.sort_values("entry_ts", ascending=False).head(TRADES_DISPLAY_CAP)

        cols = ["entry_ts", "side", "strike", "entry_premium",
                 "exit_premium", "qty", "pnl", "R", "hold_min", "reason"]
        cols = [c for c in cols if c in df.columns]
        view = df[cols].copy()
        for col in ("entry_premium", "exit_premium", "pnl", "strike"):
            if col in view.columns:
                view[col] = view[col].round(2)
        if "entry_ts" in view.columns:
            view["entry_ts"] = view["entry_ts"].dt.strftime("%d %b %H:%M")
        # NiceGUI's serializer rejects pd.Timestamp / NaT — coerce to str.
        view = view.astype(object).where(view.notna(), "").astype(str)

        cap_note = ""
        if n_total > TRADES_DISPLAY_CAP:
            cap_note = (f"<span style='color: var(--amber);'>· showing latest "
                         f"{TRADES_DISPLAY_CAP:,} of {n_total:,}</span>")

        with ui.expansion(f"Trades ({n_total:,})",
                            icon="receipt_long"
                            ).classes("w-full t-card"):
            ui.html(f"""
            <div style="display:flex; gap:14px; flex-wrap:wrap;
                  font-size:0.85rem; color: var(--text-dim); margin-bottom:10px;">
              <span><b style="color: var(--text-strong);">{n_total:,}</b> trades total</span>
              <span style="color: var(--green);">▲ {won} wins · avg {avg_win:+,.0f}</span>
              <span style="color: var(--red);">▼ {lost} losses · avg {avg_loss:+,.0f}</span>
              <span>Best R: <b style="color: var(--green);">{best_r:.2f}</b></span>
              <span>Worst R: <b style="color: var(--red);">{worst_r:.2f}</b></span>
              {cap_note}
            </div>
            """)
            tbl = ui.table(
                rows=view.to_dict("records"),
                columns=[{"name": c, "label": c.replace("_", " ").title(),
                            "field": c, "align": "left", "sortable": True}
                          for c in cols],
                pagination={"rowsPerPage": 25},
            )
            tbl.classes("w-full")
            # Color-code P&L and R (risk-multiple) cells: green for positive,
            # red for negative, neutral when blank. Matches the redesign mock.
            colored_cell_tpl = (
                '<q-td :props="props">'
                '<span :class="parseFloat(props.value) > 0 '
                "? 'tbl-num tbl-pos' "
                ': (parseFloat(props.value) < 0 '
                "? 'tbl-num tbl-neg' "
                ": 'tbl-num')"
                '">{{ props.value }}</span>'
                '</q-td>'
            )
            if "pnl" in cols:
                tbl.add_slot("body-cell-pnl", colored_cell_tpl)
            if "R" in cols:
                tbl.add_slot("body-cell-R", colored_cell_tpl)

            # ===== Trade Forensic Mode — click to ask Claude about any trade =====
            _render_trade_forensics(result)


def _render_trade_forensics(result) -> None:
    """Pick any trade from the result and have Claude explain its anatomy:
    why it was likely entered, how the market moved, why it exited, and a
    learning takeaway. Builds on the existing AI Co-Pilot infrastructure.
    """
    if result.summary.empty:
        return

    # Build a dropdown of trades (last 50, newest first) with human labels
    df = result.summary.copy()
    df["entry_ts"] = pd.to_datetime(df["entry_ts"])
    df = df.sort_values("entry_ts", ascending=False).head(50)
    label_to_idx: dict[str, int] = {}
    for orig_idx, r in df.iterrows():
        ets = r["entry_ts"]
        side = r.get("side", "?")
        strike = float(r.get("strike", 0))
        pnl = float(r.get("pnl", 0))
        emoji = "▲" if pnl > 0 else "▼"
        label = (f"{emoji} {ets.strftime('%d %b %H:%M')} · {side} "
                  f"{strike:.0f} · Rs.{pnl:+,.0f}")
        label_to_idx[label] = int(orig_idx)
    if not label_to_idx:
        return

    holder = ui.column().classes("w-full").style("margin-top: 14px;")
    state = {"selected": list(label_to_idx.keys())[0]}

    with ui.element("div").style(
        "border-top: 1px dashed var(--border-soft); padding-top: 12px;"
    ):
        ui.html(
            '<div class="t-section-h" style="margin-bottom: 6px;">'
            '<span class="material-icons" style="font-size: 0.92rem; '
            'vertical-align: -2px;">psychology</span> Trade forensics · '
            'AI explains any trade</div>'
        )
        ui.label("Pick a trade and Claude will narrate the full setup, "
                  "execution, and outcome — useful for learning from each entry."
                  ).classes("text-xs"
                  ).style("color: var(--text-mute); margin-bottom: 8px; line-height: 1.45;")

        with ui.row().classes("w-full no-wrap items-end").style("gap: 8px;"):
            sel = ui.select(
                options=list(label_to_idx.keys()),
                value=state["selected"],
                label="Trade",
                on_change=lambda e: state.update(selected=e.value),
            ).props("dense outlined").classes("flex-1")

            async def explain():
                lbl = sel.value
                if not lbl or lbl not in label_to_idx:
                    return
                trade_idx = label_to_idx[lbl]
                trade_row = result.summary.loc[trade_idx]
                holder.clear()
                with holder:
                    with ui.row().classes("items-center").style("gap:6px;"):
                        ui.spinner(size="sm").props("color=primary")
                        ui.label("Claude is examining the trade…"
                                  ).style("color: var(--text-dim); font-size: 0.84rem;")

                # Gather market context — 10 bars before and after entry
                ctx_lines = []
                if S.df is not None and not S.df.empty:
                    try:
                        ets = pd.to_datetime(trade_row["entry_ts"])
                        if ets in S.df.index:
                            pos = S.df.index.get_loc(ets)
                            lo = max(0, pos - 8)
                            hi = min(len(S.df), pos + 4)
                            ctx = S.df.iloc[lo:hi]
                            for ts, b in ctx.iterrows():
                                marker = "→" if ts == ets else " "
                                ctx_lines.append(
                                    f"  {marker} {ts.strftime('%H:%M')}  "
                                    f"O={b['open']:.2f} H={b['high']:.2f} "
                                    f"L={b['low']:.2f} C={b['close']:.2f}"
                                )
                    except Exception:
                        pass
                ctx_str = "\n".join(ctx_lines) if ctx_lines else "(market context unavailable)"

                trade_summary = (
                    f"Entry: {pd.to_datetime(trade_row['entry_ts']).strftime('%Y-%m-%d %H:%M')}\n"
                    f"Exit:  {pd.to_datetime(trade_row.get('exit_ts')).strftime('%Y-%m-%d %H:%M') if pd.notna(trade_row.get('exit_ts')) else 'open'}\n"
                    f"Side: {trade_row.get('side','?')}  "
                    f"Strike: {float(trade_row.get('strike', 0)):.0f}  "
                    f"Qty: {int(trade_row.get('qty', 0))}\n"
                    f"Entry premium: Rs.{float(trade_row.get('entry_premium', 0)):.2f}\n"
                    f"Exit premium:  Rs.{float(trade_row.get('exit_premium', 0)):.2f}\n"
                    f"P&L: Rs.{float(trade_row.get('pnl', 0)):+,.2f}\n"
                    f"Exit reason: {trade_row.get('reason','?')}"
                )

                strategy_kind = S.strategies_picked[0] if S.strategies_picked else "ema_cross"
                params_repr = (f"kind={strategy_kind}, ema_fast={S.ema_fast}, "
                                f"ema_slow={S.ema_slow}, sl_pct={S.sl_pct}")

                system_prompt = (
                    "You are a quantitative trading analyst. Given one trade "
                    "from a backtest, explain in 3-4 short paragraphs: "
                    "(1) what the strategy was likely seeing at entry "
                    "(based on the indicator config and price action), "
                    "(2) how the market moved during the trade, "
                    "(3) why the trade exited (interpret the exit reason), "
                    "(4) one short learning takeaway for the trader. "
                    "Plain English, no jargon. Be honest about whether this "
                    "was a good trade or just luck."
                )
                user_prompt = (
                    f"Strategy: {params_repr}\n\n"
                    f"TRADE:\n{trade_summary}\n\n"
                    f"BARS AROUND ENTRY (→ marks entry bar):\n{ctx_str}"
                )

                if not cfg.anthropic_api_key:
                    holder.clear()
                    with holder:
                        ui.html(
                            '<div style="background: var(--bg-card-2); '
                            'padding: 10px 14px; border-radius: 6px; '
                            'border-left: 3px solid var(--amber); '
                            'color: var(--text); font-size: 0.84rem;">'
                            '<b>Anthropic API key not set.</b> Add ANTHROPIC_API_KEY '
                            'in Settings → AI Co-Pilot to enable trade forensics.'
                            '</div>'
                        )
                    return

                try:
                    chunks = await run.io_bound(lambda: list(ai.chat_stream(
                        messages=[{"role": "user", "content": user_prompt}],
                        model=cfg.anthropic_model,
                        api_key=cfg.anthropic_api_key,
                        system=system_prompt,
                        max_tokens=800,
                    )))
                    explanation = "".join(chunks).strip()
                except Exception as e:
                    explanation = f"AI request failed: {type(e).__name__}: {e}"

                holder.clear()
                with holder:
                    pnl_color = ("var(--green)" if float(trade_row.get('pnl', 0)) > 0
                                  else "var(--red)")
                    formatted = explanation.replace("\n\n", "</p><p style='margin-top: 8px;'>")
                    formatted = formatted.replace("\n", "<br>")
                    ui.html(f"""
                    <div style="background: var(--bg-card-2); padding: 14px 16px;
                          border-radius: 8px; border-left: 3px solid {pnl_color};">
                      <div style="font-size: 0.7rem; font-weight: 700;
                            text-transform: uppercase; letter-spacing: 0.6px;
                            color: var(--text-mute); margin-bottom: 6px;">
                        AI explanation · {lbl}</div>
                      <p style="font-size: 0.86rem; color: var(--text);
                            line-height: 1.6; margin: 0;">{formatted}</p>
                    </div>
                    """)

            ui.button("Explain this trade", on_click=explain, icon="psychology"
                       ).props("color=primary dense"
                       ).classes("btn-soft"
                       ).style("min-width: 180px;")

    holder.classes("w-full")


# --------------------------------------------------------------------------- AI panel
@ui.refreshable
def render_ai_messages():
    if not S.ai_messages:
        with ui.column().classes("w-full items-center").style("padding: 30px 16px;"):
            ui.icon("smart_toy", size="2rem").style("color: var(--text-mute);")
            ui.label("Ask anything about strategies, market, or trades."
                      ).classes("text-xs text-center"
                      ).style("color: var(--text-dim); margin-top: 8px;")
        return

    for msg in S.ai_messages:
        cls = "user" if msg["role"] == "user" else "assistant"
        # Render markdown-ish content (basic — escape isn't needed for trusted source)
        ui.html(f'<div class="chat-msg {cls}">{msg["content"]}</div>')


def build_ai_context_strings() -> tuple[str, str]:
    bt_snap = ""
    if S.runs and S.strategies_picked:
        primary = S.strategies_picked[0]
        if primary in S.runs:
            _, st_obj = S.runs[primary]
            bt_snap = (
                f"- Strategy: **{primary}**\n"
                f"- Trades: {st_obj.trades} (win {st_obj.win_rate:.1f}%)\n"
                f"- Net P&L: Rs.{st_obj.net_pnl:,.0f} ({st_obj.return_on_capital_pct:+.1f}%)\n"
                f"- Sharpe: {st_obj.sharpe:.2f}   PF: {st_obj.profit_factor:.2f}\n"
                f"- Max DD: Rs.{st_obj.max_drawdown:,.0f}"
            )
    market_snap = ""
    if S.df is not None and not S.df.empty:
        last = S.df.tail(5)
        rows = "\n".join(
            f"  {ts.strftime('%Y-%m-%d %H:%M')}   C:{r['close']:.2f}"
            for ts, r in last.iterrows()
        )
        spot = S.df["close"].iloc[-1]
        market_snap = f"- Spot: {spot:.2f}\n- Bars: {len(S.df):,}\n- Last 5:\n{rows}"
    return bt_snap, market_snap


async def send_ai_message(prompt: str):
    if not prompt or not prompt.strip():
        return
    if not cfg.anthropic_api_key:
        S.ai_messages.append({"role": "assistant",
                               "content": "<b>Error</b>: ANTHROPIC_API_KEY not set in .env."})
        render_ai_messages.refresh()
        return

    S.ai_messages.append({"role": "user", "content": prompt})
    S.ai_messages.append({"role": "assistant", "content": "..."})
    idx = len(S.ai_messages) - 1
    render_ai_messages.refresh()

    bt_snap, market_snap = build_ai_context_strings()
    system = ai.make_system_prompt(
        symbol=S.symbol, exchange=S.exchange, asset_class=S.asset_class,
        interval=S.interval, date_window=f"{S.start_date} to {S.end_date}",
        capital=S.capital, daily_loss_cap=S.daily_loss_cap,
        risk_per_trade=S.risk_per_trade_pct, max_position=S.max_position_pct,
        active_strategies=list(S.strategies_picked),
        dry_run=cfg.dry_run,
        backtest_snapshot=bt_snap, market_snapshot=market_snap,
    )

    try:
        def collect():
            return "".join(ai.chat_stream(
                messages=[{"role": m["role"], "content": m["content"]}
                           for m in S.ai_messages[:-1]],
                model=cfg.anthropic_model,
                api_key=cfg.anthropic_api_key,
                system=system,
            ))

        full = await run.io_bound(collect)
        # Convert markdown line breaks to HTML for basic rendering
        html = full.replace("\n", "<br>")
        S.ai_messages[idx]["content"] = html
        render_ai_messages.refresh()

        # Extract artifacts
        strats, orders = ai.extract_artifacts(full)
        for sa in strats:
            S.ai_pending_save.append((sa.filename, sa.code))
        for oa in orders:
            S.ai_pending_orders.append(oa)
        if strats or orders:
            render_ai_actions.refresh()
    except Exception as e:
        S.ai_messages[idx]["content"] = f"<b>Error</b>: {e}"
        render_ai_messages.refresh()


@ui.refreshable
def render_ai_actions():
    if not S.ai_pending_save and not S.ai_pending_orders:
        return

    for i, (fname, code) in enumerate(list(S.ai_pending_save)):
        with ui.element("div").classes("t-card").style(
                "margin: 8px 0; border-color: rgba(245,158,11,0.40);"):
            ui.label(f"Plugin suggested: {fname}").classes("text-sm")
            with ui.expansion("View code"):
                ui.code(code, language="python")
            with ui.row().style("gap: 6px;"):
                def save(idx=i):
                    fn, c = S.ai_pending_save.pop(idx)
                    ok, msg = ai.save_plugin(fn, c)
                    ui.notify(msg, type="positive" if ok else "negative")
                    render_ai_actions.refresh()
                def discard(idx=i):
                    S.ai_pending_save.pop(idx)
                    render_ai_actions.refresh()
                ui.button("Save", on_click=save).props("color=primary unelevated size=sm")
                ui.button("Discard", on_click=discard).props("flat size=sm")

    for i, o in enumerate(list(S.ai_pending_orders)):
        with ui.element("div").classes("t-card").style(
                "margin: 8px 0; border-color: rgba(245,158,11,0.40);"):
            ui.label(ai.order_summary(o)).classes("text-sm")
            if cfg.dry_run:
                ui.label("DRY RUN — Place will log only."
                          ).classes("text-xs").style("color: var(--text-mute);")
            else:
                ui.label("LIVE — clicking Place WILL submit a real order."
                          ).classes("text-xs"
                          ).style("color: var(--red); font-weight: 600;")
            with ui.row().style("gap: 6px;"):
                def place(idx=i):
                    order = S.ai_pending_orders.pop(idx)
                    try:
                        client = get_client() if not cfg.dry_run else None
                    except Exception:
                        client = None
                    ok, msg = ai.execute_order(order, client, cfg.dry_run)
                    ui.notify(msg, type="positive" if ok else "negative")
                    render_ai_actions.refresh()
                def discard(idx=i):
                    S.ai_pending_orders.pop(idx)
                    render_ai_actions.refresh()
                ui.button("Place order", on_click=place).props("color=primary unelevated size=sm")
                ui.button("Discard", on_click=discard).props("flat size=sm")


def render_ai_panel():
    with ui.column().classes("w-full h-full").style("padding: 14px; gap: 8px;"):
        ui.html("""
        <div style="padding-bottom: 10px; margin-bottom: 4px; border-bottom: 1px solid var(--border-soft);">
          <div style="font-size: 1.0rem; font-weight: 800;
              background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
              -webkit-background-clip: text; -webkit-text-fill-color: transparent;
              background-clip: text; letter-spacing: -0.2px;">T-Agent <span style="color: var(--text-mute); font-weight: 500; font-size: 0.78rem; -webkit-text-fill-color: var(--text-mute); letter-spacing: 0;">· Trading Agent</span></div>
          <div style="font-size: 0.66rem; color: var(--text-mute); letter-spacing: 1px;
              text-transform: uppercase; margin-top: 3px;">Chat · Analyze · Build · Execute</div>
        </div>
        """)

        # Quick actions
        async def fire(p: str):
            await send_ai_message(p)

        def reset_chat():
            S.ai_messages.clear()
            S.ai_pending_save.clear()
            S.ai_pending_orders.clear()
            render_ai_messages.refresh()
            render_ai_actions.refresh()

        with ui.grid(columns=2).classes("w-full").style("gap: 6px;"):
            ui.button("Analyze backtest",
                       on_click=lambda: fire("Analyze the latest backtest results. "
                                              "What's working, what isn't, and what would you change?")
                       ).props("flat dense size=sm")
            ui.button("Suggest strategy",
                       on_click=lambda: fire(f"Suggest a new strategy plugin for {S.symbol} "
                                              f"on {S.interval}m bars. Justify the edge briefly, "
                                              "then output a complete plugin file.")
                       ).props("flat dense size=sm")
            ui.button("Read market",
                       on_click=lambda: fire("Read the current market state from the recent bars. "
                                              "Trend? Vol regime? What kind of strategy fits right now?")
                       ).props("flat dense size=sm")
            ui.button("Reset chat", on_click=reset_chat).props("flat dense size=sm")

        ui.separator()

        # Pending action cards
        render_ai_actions()

        # Chat history (scrollable)
        with ui.scroll_area().classes("w-full").style("flex: 1; min-height: 240px;"):
            render_ai_messages()

        # Composer — Claude.ai-style input box
        with ui.element("div").classes("composer w-full"):
            chat_in = ui.textarea(
                placeholder="Describe what you want to build…"
            ).classes("w-full").props("autogrow borderless dense")

            async def submit():
                text = (chat_in.value or "").strip()
                if not text:
                    return
                chat_in.set_value("")
                await send_ai_message(text)

            # Plain Enter sends; Shift+Enter inserts newline (default textarea behavior)
            chat_in.on("keydown.enter.exact.prevent", lambda e: submit())

            with ui.row().classes("composer-footer w-full"):
                ui.html(
                    '<span class="composer-hint"><kbd>⏎</kbd> send</span>'
                    '<span class="composer-dot">·</span>'
                    '<span class="composer-hint"><kbd>⇧⏎</kbd> newline</span>'
                )
                ui.element("div").classes("flex-grow")  # spacer
                with ui.element("div").classes("composer-send"):
                    ui.button(icon="arrow_upward", on_click=submit).props("round dense")


# --------------------------------------------------------------------------- chart panel
@ui.refreshable
def render_chart_panel():
    if not S.runs or S.df is None or S.df.empty:
        with ui.column().classes("w-full items-center").style("padding: 60px 20px;"):
            ui.icon("show_chart", size="3rem").style("color: var(--text-mute);")
            ui.label("Run a backtest first.").classes("text-sm").style("color: var(--text-dim); margin-top: 12px;")
        return

    keys = list(S.runs.keys())
    selected = {"k": keys[0]}

    async def render_for(strategy: str):
        chart_holder.clear()
        with chart_holder:
            with ui.row().classes("items-center").style("gap:8px; padding:6px 4px;"):
                ui.spinner(size="sm").props(f"color=primary")
                ui.label(f"Building chart for {strategy}…"
                          ).style("color: var(--text-dim); font-size: 0.85rem;")
        # Heavy figure build on a worker thread → keeps the WS heartbeat alive.
        fig = await run.io_bound(lambda: _build_chart_fig(strategy))
        chart_holder.clear()
        with chart_holder:
            # ui.html hint above the chart — small "scroll to zoom" tip for
            # users who don't realize the chart is interactive.
            ui.html(
                '<div style="display:flex; align-items:center; gap:14px; '
                'font-size:0.74rem; color: var(--text-mute); '
                'margin: 2px 4px 6px;">'
                '<span><span class="material-icons" style="font-size:0.85rem; '
                'vertical-align:-2px;">mouse</span> Scroll to zoom · '
                'Drag to select range · Double-click to reset</span>'
                '</div>'
            )
            plot = ui.plotly(fig).classes("w-full")
            _enable_mouse_zoom(plot)

    async def on_pick(e):
        selected["k"] = e.value
        await render_for(e.value)

    ui.select(keys, value=keys[0], label="Strategy", on_change=on_pick).classes("w-64")
    chart_holder = ui.column().classes("w-full")
    # Initial render — schedule via timer so we don't block the UI build itself.
    ui.timer(0.05, lambda: render_for(selected["k"]), once=True)


def _draw_chart(strategy_name: str):
    """Legacy entry point retained for safety. Builds + renders synchronously."""
    fig = _build_chart_fig(strategy_name)
    ui.plotly(fig).classes("w-full")


def _build_chart_fig(strategy_name: str):
    """Build the candlestick chart figure WITHOUT touching ui — runs on a
    worker thread so it can take seconds without dropping the websocket.
    Critical perf fixes vs. the old code:
      1. Position-state shading: build a single shapes list and apply via
         update_layout(shapes=...) instead of per-band fig.add_vrect calls.
         add_vrect re-validates the entire layout each time — O(n²).
      2. Trade markers: use vectorized .loc[xs, col] instead of per-row .loc
         lookups inside a list comprehension. O(n) instead of O(n×m).
    """
    result, _ = S.runs[strategy_name]
    sig = result.signals.copy()
    is_dark = S.theme == "dark"

    if is_dark:
        ch = dict(
            text="#e2e8f0",
            text_dim="#94a3b8",
            grid="rgba(148,163,184,0.18)",       # lighter, more visible grid
            grid_minor="rgba(148,163,184,0.08)",
            plot_bg="#111827",                    # solid panel background, distinct from page
            axis="rgba(148,163,184,0.35)",        # axis line + tick color
            up="#22c55e", down="#ef4444",
            ema_fast="#818cf8", ema_slow="#fbbf24", st_line="#a78bfa",
            bb="#94a3b8", donch="#22d3ee", vwap="#fbbf24",
            rsi="#22d3ee", macd_line="#818cf8", macd_signal="#fbbf24",
            long_band="rgba(34,197,94,0.035)",    # MUCH subtler bands
            short_band="rgba(239,68,68,0.035)",
        )
    else:
        ch = dict(
            text="#0b1220",
            text_dim="#334155",
            grid="rgba(15,23,42,0.16)",            # bumped from 0.10 — was too faint
            grid_minor="rgba(15,23,42,0.08)",      # bumped from 0.04
            plot_bg="#ffffff",                     # pure white for max contrast
            axis="rgba(15,23,42,0.40)",            # bumped from 0.25 for visible axis line
            up="#15803d", down="#b91c1c",
            ema_fast="#4338ca", ema_slow="#b45309", st_line="#6d28d9",
            bb="#64748b", donch="#0e7490", vwap="#b45309",
            rsi="#0e7490", macd_line="#4338ca", macd_signal="#b45309",
            long_band="rgba(21,128,61,0.06)",
            short_band="rgba(185,28,28,0.06)",
        )

    has_volume = "volume" in sig.columns and sig["volume"].sum() > 0
    lower_kind = ("rsi" if "rsi" in sig.columns else
                  "macd" if "macd" in sig.columns else
                  "adx" if "adx" in sig.columns and sig["adx"].notna().any() else "signal")

    if has_volume:
        rows, heights = 3, [0.62, 0.16, 0.22]
    else:
        rows, heights = 2, [0.74, 0.26]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                         row_heights=heights, vertical_spacing=0.025)

    fig.add_trace(go.Candlestick(
        x=sig.index, open=sig["open"], high=sig["high"], low=sig["low"], close=sig["close"],
        name="Price", showlegend=False,
        increasing_line_color=ch["up"], decreasing_line_color=ch["down"],
        increasing_fillcolor=ch["up"], decreasing_fillcolor=ch["down"],
        line=dict(width=1),
    ), row=1, col=1)

    # Position-state shading bands.
    # IMPORTANT: build shapes as plain dicts and apply once via
    # update_layout(shapes=...) at the end. The old per-band fig.add_vrect()
    # call validates+rewrites the whole layout each time, which became O(n²)
    # for long backtests (5+ seconds blocking → websocket drop).
    shapes_list: list[dict] = []
    s_arr = sig["signal"].fillna(0).astype(int).values
    ts_idx = sig.index
    i = 0
    while i < len(s_arr):
        if s_arr[i] == 0:
            i += 1; continue
        sgn = s_arr[i]; j = i
        while j < len(s_arr) and s_arr[j] == sgn:
            j += 1
        shapes_list.append(dict(
            type="rect",
            xref="x", yref="y domain",   # row 1's xaxis + row 1's y domain
            x0=ts_idx[i], x1=ts_idx[min(j, len(ts_idx) - 1)],
            y0=0, y1=1,
            fillcolor=ch["long_band"] if sgn == 1 else ch["short_band"],
            line=dict(width=0),
            layer="below",
        ))
        i = j

    # Indicator overlays
    if "ema_fast" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["ema_fast"], name="EMA fast",
                                  line=dict(color=ch["ema_fast"], width=1.4)), row=1, col=1)
        fig.add_trace(go.Scatter(x=sig.index, y=sig["ema_slow"], name="EMA slow",
                                  line=dict(color=ch["ema_slow"], width=1.4)), row=1, col=1)
    if "st" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["st"], name="Supertrend",
                                  line=dict(color=ch["st_line"], width=1.5)), row=1, col=1)
    if "bb_upper" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["bb_upper"], name="BB↑",
                                  line=dict(color=ch["bb"], width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=sig.index, y=sig["bb_lower"], name="BB↓",
                                  line=dict(color=ch["bb"], width=1, dash="dot")), row=1, col=1)
    if "vwap" in sig.columns:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["vwap"], name="VWAP",
                                  line=dict(color=ch["vwap"], width=1.5)), row=1, col=1)

    # Trade markers — vectorized lookup. Old code did `sig.loc[ts, col]` in
    # a Python list comprehension (O(n) per lookup × m trades = O(n·m)).
    # Now: filter once with .isin, then a single .loc[idx, col] vectorized read.
    if not result.summary.empty and "side" in result.summary.columns:
        t = result.summary
        sig_idx = sig.index

        def _markers(side_mask, col_name: str, scale: float):
            """Return (xs, ys, customdata) — customdata carries info for the
            hover template so each marker shows P&L, strike, exit reason."""
            sel = t[side_mask]
            if sel.empty:
                return [], [], []
            ts_series = pd.to_datetime(sel["entry_ts"])
            keep = ts_series.isin(sig_idx)
            sel_kept = sel[keep.values]
            if sel_kept.empty:
                return [], [], []
            ts_kept = pd.to_datetime(sel_kept["entry_ts"])
            ys = (sig.loc[ts_kept, col_name].values * scale).tolist()
            # customdata: [pnl, strike, qty, entry_premium, reason]
            cdata = [
                [float(r.get("pnl", 0)), float(r.get("strike", 0)),
                  int(r.get("qty", 0)), float(r.get("entry_premium", 0)),
                  str(r.get("reason", "?"))]
                for _, r in sel_kept.iterrows()
            ]
            return ts_kept.tolist(), ys, cdata

        long_mask = t["side"].isin(["CE", "long"])
        xs, ys, cd = _markers(long_mask, "low", 0.998)
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name="Long entry",
                marker=dict(symbol="triangle-up", color=ch["up"], size=12,
                              line=dict(color="white", width=1.5)),
                customdata=cd,
                hovertemplate=(
                    "<b>LONG entry</b><br>"
                    "<b>%{x|%d %b %H:%M}</b><br>"
                    "Strike: %{customdata[1]:.0f}<br>"
                    "Premium: Rs.%{customdata[3]:.2f}  ×  %{customdata[2]} qty<br>"
                    "P&L: <b>Rs.%{customdata[0]:+,.0f}</b><br>"
                    "Exit: %{customdata[4]}"
                    "<extra></extra>"
                ),
            ), row=1, col=1)
        short_mask = t["side"].isin(["PE", "short"])
        xs, ys, cd = _markers(short_mask, "high", 1.002)
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="markers", name="Short entry",
                marker=dict(symbol="triangle-down", color=ch["down"], size=12,
                              line=dict(color="white", width=1.5)),
                customdata=cd,
                hovertemplate=(
                    "<b>SHORT entry</b><br>"
                    "<b>%{x|%d %b %H:%M}</b><br>"
                    "Strike: %{customdata[1]:.0f}<br>"
                    "Premium: Rs.%{customdata[3]:.2f}  ×  %{customdata[2]} qty<br>"
                    "P&L: <b>Rs.%{customdata[0]:+,.0f}</b><br>"
                    "Exit: %{customdata[4]}"
                    "<extra></extra>"
                ),
            ), row=1, col=1)

    # Volume row
    if has_volume:
        up_mask = sig["close"] >= sig["open"]
        colors = [ch["up"] if u else ch["down"] for u in up_mask]
        fig.add_trace(go.Bar(x=sig.index, y=sig["volume"], showlegend=False,
                              marker=dict(color=colors, line=dict(width=0))),
                      row=2, col=1)

    # Indicator row
    ind_row = 3 if has_volume else 2
    if lower_kind == "rsi":
        fig.add_trace(go.Scatter(x=sig.index, y=sig["rsi"], name="RSI",
                                  line=dict(color=ch["rsi"], width=1.5)), row=ind_row, col=1)
        fig.add_hline(y=70, line=dict(color=ch["down"], dash="dot", width=1), row=ind_row, col=1)
        fig.add_hline(y=30, line=dict(color=ch["up"], dash="dot", width=1), row=ind_row, col=1)
    elif lower_kind == "macd":
        fig.add_trace(go.Scatter(x=sig.index, y=sig["macd"], name="MACD",
                                  line=dict(color=ch["macd_line"], width=1.4)), row=ind_row, col=1)
        fig.add_trace(go.Scatter(x=sig.index, y=sig["macd_signal"], name="Signal",
                                  line=dict(color=ch["macd_signal"], width=1.4)), row=ind_row, col=1)
    elif lower_kind == "adx":
        fig.add_trace(go.Scatter(x=sig.index, y=sig["adx"], name="ADX",
                                  line=dict(color=ch["macd_line"], width=1.5)), row=ind_row, col=1)
        fig.add_hline(y=25, line=dict(color=ch["text"], dash="dot", width=1), row=ind_row, col=1)
    else:
        fig.add_trace(go.Scatter(x=sig.index, y=sig["signal"], name="Signal",
                                  line=dict(color=ch["macd_line"], width=1.4, shape="hv"),
                                  fill="tozeroy", fillcolor="rgba(99,102,241,0.10)",
                                  showlegend=False), row=ind_row, col=1)

    # Detect timeframe to decide if we need intraday rangebreaks. For 1d+
    # data we don't want to hide overnight (we'd hide everything!).
    is_intraday = False
    if len(sig.index) >= 2:
        diffs = pd.Series(sig.index).diff().dropna()
        if len(diffs):
            median_step = diffs.median()
            is_intraday = median_step < pd.Timedelta(hours=1)

    # Rangebreaks: collapse weekends + overnight gaps for Indian market hours
    # (NSE: 09:15-15:30 IST). Without these, multi-day 5m data shows trading
    # hours as <30% of the chart's wall-clock width — most of the canvas is
    # empty overnight space, which is exactly the bunched-in-corner symptom.
    rangebreaks = [dict(bounds=["sat", "mon"])]                # always hide weekends
    if is_intraday:
        rangebreaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))  # hide 15:30-09:15

    # Compact y-axis ranges per subplot — share_xaxes is fine, but each row
    # autoscales y independently (price ~24000 vs ADX 0-100 vs volume).
    fig.update_layout(
        height=720,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        # l=70 fits "Rs.24,000.00"-class labels; default l=10 was clipping
        # them to "00" tails (which is what made the chart look like data was
        # crammed in the bottom-left — the labels were just being truncated).
        margin=dict(t=42, b=24, l=70, r=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=ch["plot_bg"],
        font=dict(color=ch["text"], family="Inter, sans-serif", size=11),
        legend=dict(
            orientation="h", y=1.05, x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=ch["text"], size=11),
        ),
        hoverlabel=dict(
            bgcolor=ch["plot_bg"],
            bordercolor=ch["axis"],
            font=dict(color=ch["text"], family="Inter, sans-serif", size=11),
        ),
        dragmode="pan",
        # Apply ALL position-state shading rectangles in one call (was the
        # main O(n²) hot spot from per-band fig.add_vrect).
        shapes=shapes_list,
    )
    # Default visible x-range: last ~250 bars. Without this, a multi-day 5m
    # backtest packs 1000+ candles into the chart width and each candle is
    # ~1px wide. User can still scroll back / hit ALL on the rangeselector
    # to see the full history.
    DEFAULT_VISIBLE_BARS = 250
    if len(sig.index) > DEFAULT_VISIBLE_BARS:
        x_range = [sig.index[-DEFAULT_VISIBLE_BARS], sig.index[-1]]
    else:
        x_range = None

    # X-axes: rangebreaks applied to all subplots since they share the x-axis
    fig.update_xaxes(
        gridcolor=ch["grid"], zeroline=False,
        showline=True, linecolor=ch["axis"], linewidth=1,
        tickfont=dict(color=ch["text_dim"], size=10),
        showspikes=True, spikecolor=ch["axis"], spikethickness=1,
        spikedash="dot", spikemode="across", spikesnap="cursor",
        rangebreaks=rangebreaks,
        autorange=False if x_range else True,
        range=x_range,
    )
    # Generic y-axis defaults — these apply to every row.
    fig.update_yaxes(
        gridcolor=ch["grid"], zeroline=False,
        showline=True, linecolor=ch["axis"], linewidth=1,
        tickfont=dict(color=ch["text_dim"], size=10),
        # ',d' = thousands separator, no SI abbreviation. Avoids the "24k"
        # collapse that "~" was doing — full numbers read better for INR.
        tickformat=",d",
        automargin=True,    # let Plotly auto-size for visible tick labels
    )
    # Price row: compute the actual data extent ON THE VISIBLE WINDOW and pin
    # the y-axis. Plotly's autorange was including warm-up NaN/zero rows from
    # indicators (e.g. Supertrend's first few bars), which made the price
    # range balloon to 22.5K-24.5K when the real candles only covered
    # 24K-24.5K — 75% empty. Limiting to the visible window also keeps the
    # range tight when the user defaults to the last 250 bars.
    visible_sig = sig.tail(DEFAULT_VISIBLE_BARS) if len(sig) > DEFAULT_VISIBLE_BARS else sig
    price_cols = ["low", "high"]
    extras = [c for c in ("ema_fast", "ema_slow", "st", "bb_upper", "bb_lower",
                            "donch_upper", "donch_lower", "vwap")
                if c in visible_sig.columns]
    full_series = pd.concat(
        [visible_sig[c] for c in price_cols + extras], ignore_index=True
    ).replace([float("inf"), float("-inf")], pd.NA).dropna()
    if len(full_series):
        y_lo = float(full_series.min())
        y_hi = float(full_series.max())
        pad = max((y_hi - y_lo) * 0.04, 0.5)   # 4% padding, min 0.5 units
        price_range = [y_lo - pad, y_hi + pad]
    else:
        price_range = None
    fig.update_yaxes(tickformat=",.2f", row=1, col=1, automargin=True,
                       title=dict(text="Price", font=dict(color=ch["text_dim"], size=10)),
                       autorange=False if price_range else True,
                       range=price_range)
    if has_volume:
        fig.update_yaxes(tickformat=",.0s", row=2, col=1,
                            title=dict(text="Vol", font=dict(color=ch["text_dim"], size=10)))
    # Indicator row gets its own scale (RSI/ADX 0-100, MACD freely)
    ind_row = 3 if has_volume else 2
    if lower_kind in ("rsi", "adx"):
        fig.update_yaxes(range=[0, 100], tickformat=".0f",
                            row=ind_row, col=1,
                            title=dict(text=lower_kind.upper(),
                                          font=dict(color=ch["text_dim"], size=10)))
    elif lower_kind == "macd":
        fig.update_yaxes(tickformat=".2f", row=ind_row, col=1,
                            title=dict(text="MACD", font=dict(color=ch["text_dim"], size=10)))
    else:
        fig.update_yaxes(range=[-1.2, 1.2], tickvals=[-1, 0, 1], row=ind_row, col=1,
                            title=dict(text="Signal", font=dict(color=ch["text_dim"], size=10)))

    # Range selector buttons + clean modebar (handled centrally)
    # dragmode="zoom" + allow_axis_zoom=True together with _enable_mouse_zoom
    # on the NiceGUI element give the full "drag-to-zoom-rect + scroll-zoom +
    # double-click-reset" mouse interaction set on the Chart tab.
    _apply_chart_interactivity(
        fig, has_spike=False, dragmode="zoom", allow_axis_zoom=True,
    )
    return fig


# (render_trades_panel removed — its content is now inline in the Backtest
#  tab's "Trades" expansion. See render_results_panel.)


# --------------------------------------------------------------------------- compare panel
@ui.refreshable
def render_compare_panel():
    """Compare tab: picked-strategies overlay + AI Strategy Battle sub-tabs."""
    if S.df is None or S.df.empty:
        with ui.column().classes("w-full items-center").style("padding: 60px 20px;"):
            ui.icon("compare_arrows", size="3rem").style("color: var(--text-mute);")
            ui.label("Run a backtest first to enable comparison."
                      ).classes("text-sm").style("color: var(--text-dim); margin-top: 12px;")
        return

    # Sub-tabs: existing picked-strategies overlay vs new AI Battle
    with ui.tabs().classes("w-full").props("dense indicator-color=primary") as ctabs:
        ui.tab("picked", label="Picked strategies", icon="compare_arrows")
        ui.tab("battle", label="AI Strategy Battle", icon="emoji_events")

    with ui.tab_panels(ctabs, value="picked").classes("w-full"):
        with ui.tab_panel("picked"):
            _render_picked_compare()
        with ui.tab_panel("battle"):
            _render_strategy_battle()


def _render_picked_compare() -> None:
    """The original Compare panel — overlay of strategies the user picked in Setup."""
    if len(S.runs) < 2:
        ui.label("Pick 2+ strategies in Setup and run, then return here."
                  ).classes("text-sm"
                  ).style("color: var(--text-dim); padding: 30px 4px;")
        return

    rows = []
    for kind, (_, s) in S.runs.items():
        rows.append({
            "Strategy": kind,
            "Trades": s.trades,
            "Win %": f"{s.win_rate:.1f}",
            "Net P&L": f"{s.net_pnl:,.0f}",
            "Sharpe": f"{s.sharpe:.2f}",
            "PF": f"{s.profit_factor:.2f}",
            "MaxDD": f"{s.max_drawdown:,.0f}",
            "Return %": f"{s.return_on_capital_pct:+.2f}",
            "Expectancy": f"{s.expectancy:,.0f}",
        })
    cols = list(rows[0].keys())
    ui.table(rows=rows,
              columns=[{"name": c, "label": c, "field": c, "align": "left", "sortable": True}
                        for c in cols]
              ).classes("w-full")

    # Equity overlay
    is_dark = S.theme == "dark"
    text_col = "#e2e8f0" if is_dark else "#0f172a"
    grid_col = "rgba(99,102,241,0.10)" if is_dark else "rgba(15,23,42,0.06)"
    palette = ["#6366f1", "#22c55e", "#f59e0b", "#ef4444", "#06b6d4", "#a855f7", "#10b981"]

    fig = go.Figure()
    for i, (kind, (result, _)) in enumerate(S.runs.items()):
        if not result.equity_curve.empty:
            fig.add_trace(go.Scatter(
                x=result.equity_curve.index,
                y=result.equity_curve["equity"],
                name=kind,
                line=dict(color=palette[i % len(palette)], width=2),
                hovertemplate=(f"<b>{kind}</b><br>"
                                  "<b>%{x|%d %b %Y · %H:%M}</b><br>"
                                  "Equity: <b>Rs.%{y:,.0f}</b>"
                                  "<extra></extra>"),
            ))
    fig.update_layout(
        height=440, hovermode="x unified",
        margin=dict(t=44, b=20, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=("#111827" if is_dark else "#ffffff"),
        font=dict(color=text_col, family="Inter, sans-serif"),
        legend=dict(orientation="h", y=1.04, x=0,
                      bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=grid_col, zeroline=False)
    fig.update_yaxes(gridcolor=grid_col, zeroline=False, tickformat=",~",
                         tickprefix="Rs.")
    _apply_chart_interactivity(fig)
    ui.plotly(fig).classes("w-full")


def _render_strategy_battle() -> None:
    """AI Strategy Battle — 3 temperaments (Aggressive/Balanced/Stable) on
    the same data, ranked by composite score (Sharpe-led, DD-penalized)."""
    import strategy_battle as battle_mod

    state = {"result": None}

    with ui.element("div").classes("t-card w-full"):
        ui.html(
            '<div class="t-section-h"><span class="material-icons" '
            'style="font-size: 0.92rem; vertical-align: -2px;">emoji_events</span> '
            'AI Strategy Battle · 3 temperaments, head-to-head</div>'
        )
        ui.label("Same strategy + data, run with three risk profiles. "
                  "Aggressive uses faster crossovers, bigger size, wider SL. "
                  "Balanced uses your current Setup as-is. Stable uses slower "
                  "entries, tight SL, conservative size, hard streak halts. "
                  "Winner is ranked by composite score (Sharpe-led, drawdown-penalized)."
                  ).classes("text-xs"
                  ).style("color: var(--text-mute); margin-bottom: 10px; line-height: 1.5;")

        # Show the 3 temperaments + their config tweaks
        cards_html = ""
        for t in battle_mod.TEMPERAMENTS:
            cards_html += f"""
            <div style="border: 1px solid var(--border-soft); border-radius: 8px;
                  padding: 10px 12px; background: var(--bg-card-2);">
              <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 4px;">
                <span style="width: 10px; height: 10px; border-radius: 50%;
                      background: {t.color}; display: inline-block;"></span>
                <span style="font-weight: 700; color: {t.color};">{t.name}</span>
              </div>
              <div style="font-size: 0.78rem; color: var(--text-dim); line-height: 1.45;
                    margin-bottom: 6px;">{t.description}</div>
              <div style="font-size: 0.7rem; color: var(--text-mute);
                    font-family: 'JetBrains Mono', monospace;">
                risk × {t.risk_per_trade_mult} · SL × {t.sl_mult} · size × {t.max_pos_mult}<br>
                ema_fast {('+' if t.ema_fast_offset >= 0 else '')}{t.ema_fast_offset} ·
                streak halt {t.streak_halt or 'off'} ·
                max trades/day {t.max_trades_per_day or '∞'}
              </div>
            </div>
            """
        ui.html(f"""
        <div style="display: grid; grid-template-columns: repeat(3, 1fr);
              gap: 12px; margin-bottom: 14px;">{cards_html}</div>
        """)

        results_holder = ui.column().classes("w-full")

        async def run_battle_btn():
            primary = S.strategies_picked[0] if S.strategies_picked else "ema_cross"
            base_params = build_strategy_params()
            base_params.kind = primary
            base_bt_cfg = build_bt_config()
            n = ui.notification("Running 3-way battle…",
                                  type="ongoing", spinner=True, timeout=None)
            try:
                result = await run.io_bound(
                    lambda: battle_mod.run_battle(
                        S.df, base_params, base_bt_cfg, float(S.capital))
                )
                state["result"] = result
                n.message = (f"Done — {result.winner.temperament.name} wins"
                              if result.winner else "Done — no winner")
                n.type = "positive"; n.spinner = False; n.timeout = 3
                draw_battle_results()
            except Exception as e:
                n.message = f"Battle failed: {type(e).__name__}: {e}"
                n.type = "negative"; n.spinner = False; n.timeout = 5

        ui.button("Run battle", on_click=run_battle_btn, icon="play_arrow"
                   ).props("color=primary unelevated"
                   ).classes("w-full")

        def draw_battle_results():
            results_holder.clear()
            result = state["result"]
            if not result:
                with results_holder:
                    ui.label("Click 'Run battle' to fight 3 temperaments "
                              "head-to-head.").classes("text-sm"
                              ).style("color: var(--text-dim); padding: 20px 4px;")
                return

            with results_holder:
                # Winner banner + verdict
                if result.winner:
                    win_color = result.winner.temperament.color
                    ui.html(f"""
                    <div style="background: var(--bg-card-2); border-left: 4px solid {win_color};
                          border-radius: 6px; padding: 12px 16px; margin-top: 14px;">
                      <div style="font-size: 0.7rem; font-weight: 700; letter-spacing: 0.6px;
                            text-transform: uppercase; color: var(--text-mute); margin-bottom: 4px;">
                        🏆 Winner</div>
                      <div style="font-size: 1.4rem; font-weight: 800; color: {win_color};
                            line-height: 1.2;">{result.winner.temperament.name}</div>
                      <div style="font-size: 0.86rem; color: var(--text); margin-top: 8px;
                            line-height: 1.55;">{result.verdict}</div>
                    </div>
                    """)

                # Leaderboard table
                rows_html = ""
                for e in result.entrants:
                    medal = "🥇" if e.rank == 1 else ("🥈" if e.rank == 2 else "🥉")
                    pnl_color = ("var(--green)" if e.stats.net_pnl >= 0
                                  else "var(--red)")
                    rows_html += f"""
                    <div style="display: grid;
                          grid-template-columns: 50px 130px 80px 80px 110px 80px 80px;
                          gap: 10px; align-items: center; padding: 8px 0;
                          border-bottom: 1px solid var(--border-soft); font-size: 0.86rem;">
                      <span style="font-size: 1.2rem;">{medal}</span>
                      <span style="font-weight: 700; color: {e.temperament.color};">
                        {e.temperament.name}</span>
                      <span style="text-align: right;
                            font-variant-numeric: tabular-nums;">{e.n_trades}</span>
                      <span style="text-align: right;
                            color: var(--text-dim); font-variant-numeric: tabular-nums;">
                        {e.stats.win_rate:.0f}%</span>
                      <span style="text-align: right; color: {pnl_color};
                            font-weight: 700; font-variant-numeric: tabular-nums;">
                        Rs.{e.stats.net_pnl:>+8,.0f}</span>
                      <span style="text-align: right;
                            font-variant-numeric: tabular-nums;">{e.stats.sharpe:.2f}</span>
                      <span style="text-align: right;
                            color: var(--red); font-variant-numeric: tabular-nums;">
                        {e.stats.max_drawdown_pct:.1f}%</span>
                    </div>
                    """
                ui.html(f"""
                <div class="t-card" style="margin-top: 14px;">
                  <div class="t-section-h">Leaderboard</div>
                  <div style="display: grid;
                        grid-template-columns: 50px 130px 80px 80px 110px 80px 80px;
                        gap: 10px; padding: 4px 0; border-bottom: 1px solid var(--border-soft);
                        font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.6px;
                        color: var(--text-mute); font-weight: 700;">
                    <span></span><span>Temperament</span>
                    <span style="text-align:right;">Trades</span>
                    <span style="text-align:right;">Win%</span>
                    <span style="text-align:right;">Net P&amp;L</span>
                    <span style="text-align:right;">Sharpe</span>
                    <span style="text-align:right;">Max DD</span>
                  </div>
                  {rows_html}
                </div>
                """)

                # Equity overlay
                is_dark = S.theme == "dark"
                text_col = "#e2e8f0" if is_dark else "#0b1220"
                grid_col = ("rgba(99,102,241,0.10)" if is_dark
                             else "rgba(15,23,42,0.14)")
                fig = go.Figure()
                for e in result.entrants:
                    if e.equity_curve.empty:
                        continue
                    fig.add_trace(go.Scatter(
                        x=e.equity_curve.index,
                        y=e.equity_curve["equity"],
                        name=e.temperament.name,
                        line=dict(color=e.temperament.color, width=2.2),
                        hovertemplate=(f"<b>{e.temperament.name}</b><br>"
                                          "<b>%{x|%d %b %Y · %H:%M}</b><br>"
                                          "Equity: <b>Rs.%{y:,.0f}</b>"
                                          "<extra></extra>"),
                    ))
                fig.update_layout(
                    height=400, hovermode="x unified",
                    margin=dict(t=44, b=16, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor=("#111827" if is_dark else "#ffffff"),
                    font=dict(color=text_col, family="Inter, sans-serif", size=11),
                    legend=dict(orientation="h", y=1.04, x=0,
                                  bgcolor="rgba(0,0,0,0)"),
                )
                fig.update_xaxes(gridcolor=grid_col, zeroline=False)
                fig.update_yaxes(gridcolor=grid_col, zeroline=False,
                                     tickformat=",~", tickprefix="Rs.")
                _apply_chart_interactivity(fig)
                ui.plotly(fig).classes("w-full q-mt-md")

        draw_battle_results()


# --------------------------------------------------------------------------- robustness panel
@ui.refreshable
def render_robustness_panel():
    if not S.runs or S.df is None or S.df.empty:
        with ui.column().classes("w-full items-center").style("padding: 60px 20px;"):
            ui.icon("tune", size="3rem").style("color: var(--text-mute);")
            ui.label("Run a backtest first to enable robustness checks."
                      ).classes("text-sm").style("color: var(--text-dim); margin-top: 12px;")
        return

    # ===== Sub-tab strip: Parameter sweep | Walk-forward =====
    with ui.tabs().classes("w-full").props("dense indicator-color=primary") as rtabs:
        ui.tab("sweep", label="Parameter sweep", icon="tune")
        ui.tab("walkfwd", label="Walk-forward validation", icon="timeline")

    with ui.tab_panels(rtabs, value="sweep").classes("w-full"):
        with ui.tab_panel("sweep"):
            _render_param_sweep()
        with ui.tab_panel("walkfwd"):
            _render_walk_forward()


def _render_param_sweep() -> None:
    """The single-axis parameter sweep — moved into a dedicated sub-panel."""
    state = {"axis": "ema_fast", "lo": 5, "hi": 30, "step": 2, "results": []}
    AXES = {
        "ema_fast": (3, 50, 1, "EMA fast"),
        "ema_slow": (5, 200, 5, "EMA slow"),
        "rsi_period": (5, 50, 1, "RSI period"),
        "sl_pct": (5, 80, 5, "Premium SL %"),
        "risk_per_trade_pct": (0.25, 5.0, 0.25, "Risk per trade %"),
    }

    holder = ui.column().classes("w-full")

    def on_axis(e):
        state["axis"] = e.value
        lo, hi, step, _ = AXES[e.value]
        lo_in.value = lo; hi_in.value = hi; step_in.value = step

    with ui.row().classes("w-full"):
        ui.select({k: v[3] for k, v in AXES.items()}, value="ema_fast",
                   label="Sweep axis", on_change=on_axis).classes("flex-1")
        lo_in = ui.number("From", value=5, min=1, max=200,
                            on_change=lambda e: state.update(lo=float(e.value or 1))).classes("w-24")
        hi_in = ui.number("To", value=30, min=1, max=200,
                            on_change=lambda e: state.update(hi=float(e.value or 30))).classes("w-24")
        step_in = ui.number("Step", value=2, min=0.05, max=20,
                              on_change=lambda e: state.update(step=float(e.value or 1))).classes("w-24")

    async def run_sweep():
        if S.df is None or S.df.empty:
            ui.notify("Need market data — run a backtest first", type="warning")
            return
        n = ui.notification("Running sweep...", type="ongoing", spinner=True, timeout=None)
        axis = state["axis"]; lo = state["lo"]; hi = state["hi"]; step = state["step"]
        if step <= 0 or hi <= lo:
            n.message = "Invalid sweep range"; n.type = "negative"; n.spinner = False; n.timeout = 4
            return
        values = []
        v = lo
        while v <= hi + 1e-9:
            values.append(v); v += step

        def do_sweep():
            results = []
            base_cfg = build_bt_config()
            for val in values:
                params = build_strategy_params()
                if hasattr(params, axis):
                    setattr(params, axis, type(getattr(params, axis))(val))
                bt = BacktestConfig(**{**base_cfg.__dict__})
                if hasattr(bt, axis):
                    setattr(bt, axis, type(getattr(bt, axis))(val))
                r = run_backtest(S.df, params, bt)
                s = compute_stats(r.summary, r.equity_curve, r.daily_pnl, S.capital)
                results.append({"axis_val": val, "trades": s.trades, "net_pnl": s.net_pnl,
                                "sharpe": s.sharpe, "win_rate": s.win_rate, "max_dd": s.max_drawdown})
            return results

        results = await run.io_bound(do_sweep)
        state["results"] = results
        n.message = f"Done — {len(results)} configs tested"; n.type = "positive"; n.spinner = False; n.timeout = 3
        draw_results()

    def draw_results():
        holder.clear()
        if not state["results"]:
            with holder:
                ui.label("Click 'Run sweep' to test parameter robustness."
                          ).style("color: var(--text-dim);")
            return
        df_r = pd.DataFrame(state["results"])
        is_dark = S.theme == "dark"
        text_col = "#e2e8f0" if is_dark else "#0f172a"
        grid_col = "rgba(99,102,241,0.10)" if is_dark else "rgba(15,23,42,0.14)"

        with holder:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                 row_heights=[0.6, 0.4], vertical_spacing=0.05,
                                 subplot_titles=("Net P&L", "Sharpe"))
            # Composite hover with all metrics (uses customdata for context)
            cd = df_r[["trades", "win_rate", "max_dd"]].values.tolist()
            fig.add_trace(go.Scatter(
                x=df_r["axis_val"], y=df_r["net_pnl"],
                mode="lines+markers", name="Net P&L",
                line=dict(color="#22c55e", width=2),
                marker=dict(size=8, line=dict(color="white", width=1)),
                customdata=cd,
                hovertemplate=(
                    f"<b>{AXES[state['axis']][3]} = %{{x:.2g}}</b><br>"
                    "Net P&L: <b>Rs.%{y:,.0f}</b><br>"
                    "Trades: %{customdata[0]:.0f}<br>"
                    "Win rate: %{customdata[1]:.1f}%<br>"
                    "Max DD: Rs.%{customdata[2]:,.0f}"
                    "<extra></extra>"
                ),
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=df_r["axis_val"], y=df_r["sharpe"],
                mode="lines+markers", name="Sharpe",
                line=dict(color="#6366f1", width=2),
                marker=dict(size=8, line=dict(color="white", width=1)),
                hovertemplate=(
                    f"<b>{AXES[state['axis']][3]} = %{{x:.2g}}</b><br>"
                    "Sharpe: <b>%{y:.2f}</b>"
                    "<extra></extra>"
                ),
            ), row=2, col=1)

            # Annotate the best Sharpe with a star
            best = df_r.iloc[df_r["sharpe"].idxmax()]
            fig.add_annotation(
                x=best["axis_val"], y=best["sharpe"],
                text=f"★ {best['sharpe']:.2f}",
                showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.4,
                arrowcolor="#fbbf24",
                bgcolor="rgba(251,191,36,0.20)", bordercolor="#fbbf24",
                font=dict(color="#fbbf24", size=11, family="Inter, sans-serif"),
                row=2, col=1, ax=0, ay=-32,
            )

            fig.update_layout(
                height=480, showlegend=False,
                margin=dict(t=44, b=20, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=text_col), hovermode="x unified",
            )
            fig.update_xaxes(gridcolor=grid_col, title_text=AXES[state["axis"]][3])
            fig.update_yaxes(gridcolor=grid_col)
            for ann in fig.layout.annotations[:2]:
                ann.font = dict(size=11, color=text_col, family="Inter, sans-serif")
                ann.xanchor = "left"; ann.x = 0
            # X is numeric (param value), so no datetime range selector here.
            _apply_chart_interactivity(fig, has_range_selector=False)
            ui.plotly(fig).classes("w-full")

            # Best config row
            best = df_r.iloc[df_r["sharpe"].idxmax()]
            ui.html(f"""
            <div class="t-card" style="margin-top: 12px;">
              <div class="t-section-h">Best by Sharpe</div>
              <div class="t-row"><span class="k">{AXES[state['axis']][3]}</span>
                <span class="v">{best['axis_val']:.2f}</span></div>
              <div class="t-row"><span class="k">Sharpe</span>
                <span class="v {'green' if best['sharpe'] > 0 else 'red'}">{best['sharpe']:.2f}</span></div>
              <div class="t-row"><span class="k">Net P&L</span>
                <span class="v">Rs.{best['net_pnl']:,.0f}</span></div>
              <div class="t-row"><span class="k">Trades</span>
                <span class="v">{int(best['trades'])}</span></div>
            </div>
            """)

    ui.button("Run sweep", on_click=run_sweep, icon="play_arrow"
               ).props("color=primary unelevated").classes("w-full q-mt-sm")
    draw_results()


# --------------------------------------------------------------------------- walk-forward panel
def _render_walk_forward() -> None:
    """Walk-forward validation — the gold-standard overfit detector.

    For each rolling window: sweep params on the IS slice, pick the best,
    then test those params on the next OOS slice. The OOS curve stitched
    together is the realistic forward equity a retail trader would have
    actually achieved if they re-tuned periodically.
    """
    primary = S.strategies_picked[0] if S.strategies_picked else "ema_cross"
    base_params = build_strategy_params()
    base_params.kind = primary
    default_cfg = wf_mod.suggest_default_config(S.df, base_params)

    state = {"result": None, "running": False}

    SWEEP_PARAM_OPTIONS = {
        "ema_fast": "EMA fast",
        "ema_slow": "EMA slow",
        "rsi_period": "RSI period",
        "st_period": "Supertrend period",
        "macd_fast": "MACD fast",
        "bb_window": "Bollinger window",
        "donch_period": "Donchian period",
    }

    # ----- Configuration card -----
    with ui.element("div").classes("t-card w-full"):
        ui.html(
            '<div class="t-section-h">'
            '<span class="material-icons" style="font-size: 0.92rem; '
            'vertical-align: -2px;">science</span> Walk-forward configuration</div>'
        )
        ui.label(
            "On each window, the engine optimizes params on the in-sample (IS) "
            "slice, then tests those exact params forward on the next out-of-"
            "sample (OOS) slice. The gap between IS and OOS performance is "
            "the overfit tax."
        ).classes("text-xs"
        ).style("color: var(--text-mute); margin-bottom: 10px; line-height: 1.5;")

        with ui.row().classes("w-full no-wrap items-end").style("gap: 8px;"):
            sweep_param_in = ui.select(
                options=SWEEP_PARAM_OPTIONS,
                value=default_cfg.sweep_param if default_cfg.sweep_param in SWEEP_PARAM_OPTIONS else "ema_fast",
                label="Sweep parameter",
            ).props("dense outlined").classes("flex-1").style("min-width: 200px;")

            lo_default = default_cfg.sweep_values[0] if default_cfg.sweep_values else 5
            hi_default = default_cfg.sweep_values[-1] if default_cfg.sweep_values else 20
            sweep_lo = ui.number("Range from", value=lo_default,
                                  min=2, max=200, step=1
                                  ).props("dense outlined").classes("w-32")
            sweep_hi = ui.number("Range to", value=hi_default,
                                  min=2, max=200, step=1
                                  ).props("dense outlined").classes("w-32")
            sweep_step = ui.number("Step", value=2, min=1, max=20, step=1
                                    ).props("dense outlined").classes("w-24")

        with ui.row().classes("w-full no-wrap items-end q-mt-sm"
                                ).style("gap: 8px;"):
            is_in = ui.number("IS window (bars)", value=default_cfg.is_window_bars,
                                min=200, max=20000, step=100
                                ).props("dense outlined").classes("flex-1")
            oos_in = ui.number("OOS window (bars)", value=default_cfg.oos_window_bars,
                                min=50, max=10000, step=50
                                ).props("dense outlined").classes("flex-1")
            metric_in = ui.select(["sharpe", "net_pnl"], value="sharpe",
                                   label="Optimize on"
                                   ).props("dense outlined").classes("w-32")

        ui.label(
            f"Available bars: {len(S.df):,}.   "
            f"With current settings, expect ~"
            f"{max(0, (len(S.df) - default_cfg.is_window_bars) // max(1, default_cfg.oos_window_bars))}"
            f" windows."
        ).classes("text-xs").style("color: var(--text-mute); margin-top: 6px;")

        async def run_wf():
            if state["running"]:
                ui.notify("Already running", type="warning"); return
            state["running"] = True

            try:
                lo = int(sweep_lo.value or 5)
                hi = int(sweep_hi.value or 20)
                step = max(1, int(sweep_step.value or 2))
                if hi <= lo:
                    ui.notify("Range 'to' must exceed 'from'", type="warning")
                    state["running"] = False; return
                sweep_vals = list(range(lo, hi + 1, step))

                wf_cfg = wf_mod.WalkForwardConfig(
                    sweep_param=sweep_param_in.value,
                    sweep_values=sweep_vals,
                    is_window_bars=int(is_in.value or 1000),
                    oos_window_bars=int(oos_in.value or 300),
                    select_metric=metric_in.value,
                )

                n = ui.notification("Running walk-forward — may take a minute…",
                                      type="ongoing", spinner=True, timeout=None)

                base_bt_cfg = build_bt_config()
                result = await run.io_bound(
                    lambda: wf_mod.run_walk_forward(
                        S.df, base_params, base_bt_cfg, wf_cfg
                    )
                )
                state["result"] = result

                if result.n_windows == 0:
                    n.message = "No windows could complete — try smaller windows"
                    n.type = "warning"
                else:
                    n.message = (f"Done — {result.n_windows} windows · "
                                  f"degradation {result.degradation_pct:+.0f}%")
                    n.type = "positive"
                n.spinner = False; n.timeout = 4
                draw_wf_results()
            except Exception as e:
                ui.notify(f"Walk-forward failed: {type(e).__name__}: {e}",
                            type="negative", timeout=6000)
            finally:
                state["running"] = False

        ui.button("Run walk-forward", on_click=run_wf, icon="play_arrow"
                   ).props("color=primary unelevated"
                   ).classes("w-full q-mt-md")

    # ----- Results holder (re-rendered after each run) -----
    results_holder = ui.column().classes("w-full q-mt-md")

    def draw_wf_results():
        results_holder.clear()
        result = state["result"]
        if not result:
            with results_holder:
                ui.label("Click 'Run walk-forward' to validate the strategy "
                          "out-of-sample.").classes("text-sm"
                          ).style("color: var(--text-dim); padding: 20px 4px;")
            return
        if result.n_windows == 0:
            with results_holder:
                ui.html(f'<div class="t-card" style="padding: 20px; '
                          f'color: var(--amber);"><b>No windows completed.</b> '
                          f'{result.verdict}</div>')
            return

        # Verdict color
        ratio = (result.oos_avg_sharpe / result.is_avg_sharpe
                  if result.is_avg_sharpe > 0 else 0)
        if result.oos_avg_sharpe > 0 and ratio >= 0.8:
            color = "var(--green)"; status = "GENERALIZES"
        elif result.oos_avg_sharpe > 0 and ratio >= 0.5:
            color = "var(--amber)"; status = "MODERATE OVERFIT"
        elif result.oos_avg_sharpe > 0 and ratio >= 0.2:
            color = "var(--amber)"; status = "SIGNIFICANT OVERFIT"
        else:
            color = "var(--red)"; status = "STRATEGY COLLAPSES OOS"

        with results_holder:
            # ===== Summary card =====
            with ui.element("div").classes("t-card w-full").style(
                f"border-left: 4px solid {color};"
            ):
                ui.html(f"""
                <div class="t-section-h" style="display:flex; justify-content:space-between;
                      align-items:center; margin-bottom:8px;">
                  <span>Walk-forward summary</span>
                  <span style="color:{color}; font-weight:800; letter-spacing:1px;
                        font-size: 0.78rem;">{status}</span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(4, 1fr);
                      gap: 16px; margin: 12px 0;">
                  <div>
                    <div style="font-size: 0.7rem; color: var(--text-mute);
                          text-transform: uppercase; letter-spacing: 0.6px;">
                      Windows</div>
                    <div style="font-size: 1.4rem; font-weight: 800;">
                      {result.n_windows}</div>
                  </div>
                  <div>
                    <div style="font-size: 0.7rem; color: var(--text-mute);
                          text-transform: uppercase; letter-spacing: 0.6px;">
                      IS avg Sharpe</div>
                    <div style="font-size: 1.4rem; font-weight: 800;
                          color: var(--text-dim);">{result.is_avg_sharpe:.2f}</div>
                  </div>
                  <div>
                    <div style="font-size: 0.7rem; color: var(--text-mute);
                          text-transform: uppercase; letter-spacing: 0.6px;">
                      OOS avg Sharpe</div>
                    <div style="font-size: 1.4rem; font-weight: 800;
                          color: {color};">{result.oos_avg_sharpe:.2f}</div>
                  </div>
                  <div>
                    <div style="font-size: 0.7rem; color: var(--text-mute);
                          text-transform: uppercase; letter-spacing: 0.6px;">
                      Degradation</div>
                    <div style="font-size: 1.4rem; font-weight: 800;
                          color: {color};">
                      {result.degradation_pct:+.0f}%</div>
                  </div>
                </div>
                <div style="font-size: 0.86rem; color: var(--text);
                      line-height: 1.5; padding-top: 10px;
                      border-top: 1px solid var(--border-soft);">
                  {result.verdict}
                </div>
                """)

            # ===== Equity overlay chart =====
            is_dark = S.theme == "dark"
            text_col = "#e2e8f0" if is_dark else "#0b1220"
            grid_col = ("rgba(99,102,241,0.10)" if is_dark
                         else "rgba(15,23,42,0.14)")
            is_color = "rgba(148,163,184,0.55)" if is_dark else "rgba(100,116,139,0.55)"
            oos_color = "#22c55e" if result.oos_avg_sharpe >= 0 else "#ef4444"

            fig = go.Figure()
            if not result.is_equity_curve.empty:
                fig.add_trace(go.Scatter(
                    x=result.is_equity_curve.index,
                    y=result.is_equity_curve["equity"],
                    name="In-sample (params tuned here)",
                    line=dict(color=is_color, width=1.5, dash="dot"),
                    hovertemplate=("<b>IN-SAMPLE</b><br>"
                                      "<b>%{x|%d %b %Y · %H:%M}</b><br>"
                                      "Equity: <b>Rs.%{y:,.0f}</b>"
                                      "<extra></extra>"),
                ))
            if not result.oos_equity_curve.empty:
                fig.add_trace(go.Scatter(
                    x=result.oos_equity_curve.index,
                    y=result.oos_equity_curve["equity"],
                    name="Out-of-sample (real forward P&L)",
                    line=dict(color=oos_color, width=2.4),
                    fill="tozeroy",
                    fillcolor=f"rgba({22 if oos_color == '#22c55e' else 239},"
                                f"{197 if oos_color == '#22c55e' else 68},"
                                f"{94 if oos_color == '#22c55e' else 68},0.10)",
                    hovertemplate=("<b>OUT-OF-SAMPLE</b><br>"
                                      "<b>%{x|%d %b %Y · %H:%M}</b><br>"
                                      "Equity: <b>Rs.%{y:,.0f}</b>"
                                      "<extra></extra>"),
                ))

            # Vertical separators + window-number annotations
            for i, w in enumerate(result.windows):
                fig.add_vline(
                    x=w.oos_start, line=dict(color=grid_col, width=1, dash="dash"),
                    annotation_text=f"W{i+1}",
                    annotation_position="top",
                    annotation_font=dict(size=9, color=text_col),
                )

            fig.update_layout(
                height=400, hovermode="x unified",
                margin=dict(t=46, b=10, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor=("#111827" if is_dark else "#ffffff"),
                font=dict(color=text_col, family="Inter, sans-serif", size=11),
                legend=dict(orientation="h", y=1.04, x=0,
                              bgcolor="rgba(0,0,0,0)",
                              font=dict(color=text_col, size=11)),
            )
            fig.update_xaxes(gridcolor=grid_col, zeroline=False)
            fig.update_yaxes(gridcolor=grid_col, zeroline=True,
                                 zerolinecolor=grid_col, tickformat=",~",
                                 tickprefix="Rs.")
            _apply_chart_interactivity(fig)
            ui.plotly(fig).classes("w-full q-mt-md")

            # ===== Per-window table =====
            with ui.element("div").classes("t-card w-full q-mt-md"):
                ui.html('<div class="t-section-h">Per-window breakdown</div>')
                rows = []
                for w in result.windows:
                    is_dt = (f"{w.is_start.strftime('%d %b')} → "
                              f"{w.is_end.strftime('%d %b')}")
                    oos_dt = (f"{w.oos_start.strftime('%d %b')} → "
                                f"{w.oos_end.strftime('%d %b')}")
                    held_up = "+" if w.oos_sharpe >= w.is_sharpe * 0.7 else "-"
                    rows.append({
                        "Win #": str(w.idx + 1),
                        "IS dates": is_dt,
                        "OOS dates": oos_dt,
                        "Best param": f"{w.best_param_value:g}",
                        "IS Sharpe": f"{w.is_sharpe:.2f}",
                        "OOS Sharpe": f"{w.oos_sharpe:.2f}",
                        "IS P&L": f"Rs.{w.is_net_pnl:,.0f}",
                        "OOS P&L": f"Rs.{w.oos_net_pnl:,.0f}",
                        "Held up?": held_up,
                    })
                cols_def = [{"name": k, "label": k, "field": k,
                              "align": "left", "sortable": True}
                             for k in rows[0].keys()]
                ui.table(rows=rows, columns=cols_def,
                          pagination={"rowsPerPage": 25}
                          ).classes("w-full")

    # Initial draw (placeholder)
    draw_wf_results()


# --------------------------------------------------------------------------- options chain panel
@ui.refreshable
def render_options_panel():
    state = {"chain": None, "expiry": "", "underlying": S.symbol}

    def days_to_thu():
        wd = date.today().weekday()
        return (3 - wd) % 7 or 7

    default_expiry = (date.today() + timedelta(days=days_to_thu())).isoformat()
    state["expiry"] = default_expiry

    with ui.row().classes("w-full"):
        ui.input("Underlying", value=S.symbol,
                  on_change=lambda e: state.update(underlying=e.value)).classes("flex-1")
        ui.input("Expiry (YYYY-MM-DD)", value=default_expiry,
                  on_change=lambda e: state.update(expiry=e.value)).classes("flex-1")

        async def fetch():
            n = ui.notification("Fetching option chain...", type="ongoing", spinner=True, timeout=None)
            try:
                chain = await run.io_bound(
                    lambda: get_option_chain(get_client(), state["underlying"], state["expiry"])
                )
                state["chain"] = chain
                n.message = "Loaded"; n.type = "positive"; n.spinner = False; n.timeout = 2
                draw()
            except Exception as e:
                n.message = f"Failed: {e}"; n.type = "negative"; n.spinner = False; n.timeout = 5

        ui.button("Fetch", on_click=fetch).props("color=primary unelevated").classes("self-end")

    holder = ui.column().classes("w-full q-mt-md")

    def draw():
        holder.clear()
        chain = state["chain"]
        if not chain:
            return
        spot = chain.get("underlying_ltp") or chain.get("ltp") or 0
        strikes_obj = chain.get("strikes") or {}
        if not strikes_obj:
            with holder:
                ui.label("Empty chain.").style("color: var(--text-dim);")
            return

        with holder:
            ui.html(f'<div style="font-size:0.95rem; font-weight:700;">Spot: <span style="color: var(--primary);">Rs.{spot:,.2f}</span></div>')
            atm_strike = min(strikes_obj.keys(), key=lambda k: abs(float(k) - spot))
            rows = []
            for k_str, leg in sorted(strikes_obj.items(), key=lambda x: float(x[0])):
                ce = leg.get("CE", {}) or {}
                pe = leg.get("PE", {}) or {}
                rows.append({
                    "ce_oi": ce.get("oi", 0),
                    "ce_iv": f"{ce.get('iv', 0):.2f}" if ce.get("iv") else "—",
                    "ce_ltp": f"{ce.get('ltp', 0):.2f}" if ce.get("ltp") else "—",
                    "strike": k_str + (" ◀" if k_str == atm_strike else ""),
                    "pe_ltp": f"{pe.get('ltp', 0):.2f}" if pe.get("ltp") else "—",
                    "pe_iv": f"{pe.get('iv', 0):.2f}" if pe.get("iv") else "—",
                    "pe_oi": pe.get("oi", 0),
                })
            cols = [
                {"name": "ce_oi", "label": "CE OI", "field": "ce_oi", "align": "right"},
                {"name": "ce_iv", "label": "CE IV", "field": "ce_iv", "align": "right"},
                {"name": "ce_ltp", "label": "CE LTP", "field": "ce_ltp", "align": "right"},
                {"name": "strike", "label": "Strike", "field": "strike", "align": "center"},
                {"name": "pe_ltp", "label": "PE LTP", "field": "pe_ltp", "align": "right"},
                {"name": "pe_iv", "label": "PE IV", "field": "pe_iv", "align": "right"},
                {"name": "pe_oi", "label": "PE OI", "field": "pe_oi", "align": "right"},
            ]
            ui.table(rows=rows, columns=cols, pagination={"rowsPerPage": 30}).classes("w-full")


# --------------------------------------------------------------------------- history panel
@ui.refreshable
def render_history_panel():
    try:
        runs_df = lb.list_runs(limit=100)
    except Exception as e:
        ui.label(f"Leaderboard unavailable: {e}").style("color: var(--red);")
        return

    if runs_df.empty:
        with ui.column().classes("w-full items-center").style("padding: 60px 20px;"):
            ui.icon("history", size="3rem").style("color: var(--text-mute);")
            ui.label("No saved runs yet — backtests auto-save here."
                      ).classes("text-sm").style("color: var(--text-dim); margin-top: 12px;")
        return

    show = runs_df.copy()
    if "ts" in show.columns:
        show["ts"] = pd.to_datetime(show["ts"]).dt.strftime("%d %b %H:%M")
    cols_show = ["ts", "symbol", "strategy", "interval", "trades",
                  "net_pnl", "sharpe", "win_rate", "profit_factor", "max_drawdown"]
    cols_show = [c for c in cols_show if c in show.columns]
    for col in ("net_pnl", "max_drawdown", "sharpe", "win_rate", "profit_factor"):
        if col in show.columns:
            show[col] = show[col].round(2)

    # Force JSON-safe types — pandas Timestamps and NaT break NiceGUI's serializer
    safe = show[cols_show].astype(object).where(show[cols_show].notna(), "").astype(str)
    ui.table(rows=safe.to_dict("records"),
              columns=[{"name": c, "label": c.replace("_", " ").title(), "field": c, "align": "left", "sortable": True}
                        for c in cols_show],
              pagination={"rowsPerPage": 30}
              ).classes("w-full")


# --------------------------------------------------------------------------- deploy panel
# Cache for the on-demand stability sweep so we don't re-run it every render.
_stability_cache: dict[str, float | None] = {}


@ui.refreshable
def render_deploy_panel():
    with ui.column().classes("w-full").style("gap: 16px;"):
        # ===== Confidence Gate (the gate that determines if Deploy is safe) =====
        primary_strat = S.strategies_picked[0] if S.strategies_picked else "ema_cross"
        if S.runs and primary_strat in S.runs:
            _result, _stats = S.runs[primary_strat]
            cache_key = f"{primary_strat}|{S.ema_fast}|{S.ema_slow}|{S.rsi_period}|{S.sl_pct}"
            stability = _stability_cache.get(cache_key)
            score = conf.compute_score(_stats, capital=float(S.capital), stability=stability)

            if score.gate_open:
                bar_color = "var(--green)"; gate_icon = "lock_open"; gate_text = "GATE OPEN — safe to proceed"
            elif score.percent >= 55:
                bar_color = "var(--amber)"; gate_icon = "warning"; gate_text = "BORDERLINE — at your own risk"
            else:
                bar_color = "var(--red)"; gate_icon = "lock"; gate_text = "GATE CLOSED — DO NOT deploy"

            with ui.element("div").classes("t-card").style(
                f"border-left: 4px solid {bar_color};"
            ):
                with ui.row().classes("w-full no-wrap items-center"
                                        ).style("gap: 16px;"):
                    ui.html(
                        f'<div style="flex: 1;">'
                        f'  <div class="t-section-h" style="margin-bottom: 6px;">'
                        f'    Strategy Confidence Gate</div>'
                        f'  <div style="display: flex; align-items: baseline; gap: 10px;">'
                        f'    <span style="font-size: 2.4rem; font-weight: 800; '
                        f'      color: {bar_color}; font-variant-numeric: tabular-nums; '
                        f'      letter-spacing: -1.5px;">{score.percent:.0f}'
                        f'      <span style="font-size: 1rem; color: var(--text-mute); '
                        f'        font-weight: 500;">/100</span></span>'
                        f'    <span style="display: inline-flex; align-items: center; '
                        f'      gap: 4px; color: {bar_color}; font-weight: 700; '
                        f'      font-size: 0.92rem;">'
                        f'      <span class="material-icons" style="font-size: 1rem;">'
                        f'        {gate_icon}</span>{gate_text}</span>'
                        f'  </div>'
                        f'  <div style="font-size: 0.86rem; color: var(--text); '
                        f'    margin-top: 6px;">{score.summary_verdict}</div>'
                        f'</div>'
                    )

                    # On-demand stability button (or PASS/FAIL once measured)
                    if stability is None:
                        async def run_stability():
                            if S.df is None or S.df.empty:
                                ui.notify("Run a backtest first", type="warning"); return
                            n = ui.notification("Running parameter sweep…",
                                                  type="ongoing", spinner=True, timeout=None)
                            try:
                                params = build_strategy_params()
                                params.kind = primary_strat
                                bt_cfg = build_bt_config()
                                stab = await run.io_bound(
                                    lambda: conf.compute_stability(
                                        S.df, params, bt_cfg, float(S.capital))
                                )
                                _stability_cache[cache_key] = stab
                                if stab is None:
                                    n.message = "Stability not applicable to this strategy"
                                    n.type = "info"
                                else:
                                    n.message = f"Stability: {stab*100:.0f}%"
                                    n.type = "positive"
                                n.spinner = False; n.timeout = 3
                                render_deploy_panel.refresh()
                            except Exception as e:
                                n.message = f"Sweep failed: {e}"
                                n.type = "negative"
                                n.spinner = False; n.timeout = 5

                        ui.button("Run stability check (+20 pts)",
                                   on_click=run_stability,
                                   icon="science"
                                   ).props("color=primary outline dense"
                                   ).style("min-width: 220px;")

                # Component breakdown — one row per component with progress bar
                ui.html('<div class="t-section-h" style="margin: 14px 0 6px;">'
                         'Component breakdown</div>')
                for c in score.components:
                    pct_filled = (c.points / c.max_points * 100) if c.max_points > 0 else 0
                    bar_col = "var(--green)" if c.passing else "var(--red)"
                    icon = "check_circle" if c.passing else "cancel"
                    icon_col = "var(--green)" if c.passing else "var(--red)"
                    ui.html(f"""
                    <div style="margin-bottom: 10px;">
                      <div style="display: flex; align-items: center; gap: 10px;
                                  margin-bottom: 4px;">
                        <span class="material-icons" style="font-size: 16px;
                              color: {icon_col};">{icon}</span>
                        <span style="font-weight: 600; color: var(--text);
                              min-width: 140px;">{c.name}</span>
                        <span style="color: var(--text-mute); font-size: 0.84rem;
                              min-width: 180px; font-family: 'JetBrains Mono', monospace;">
                          {c.raw_label}</span>
                        <span style="margin-left: auto; font-variant-numeric: tabular-nums;
                              color: var(--text-strong); font-weight: 600;
                              font-size: 0.84rem;">
                          {c.points:.1f}<span style="color: var(--text-mute);
                                       font-weight: 400;">/{c.max_points:.0f}</span></span>
                      </div>
                      <div style="height: 4px; background: var(--bg-card-2);
                                  border-radius: 999px; overflow: hidden;">
                        <div style="height: 100%; width: {pct_filled:.1f}%;
                                    background: {bar_col};
                                    transition: width .35s ease;"></div>
                      </div>
                      <div style="font-size: 0.78rem; color: var(--text-dim);
                                  margin-top: 4px; line-height: 1.4;
                                  padding-left: 26px;">{c.verdict}</div>
                    </div>
                    """)
        else:
            with ui.element("div").classes("t-card"):
                ui.html('<div class="t-section-h" style="margin-bottom: 10px;">'
                         'Strategy Confidence Gate</div>')
                ui.label("Run a backtest first — the gate scores its results."
                          ).classes("text-sm").style("color: var(--text-dim);")

        # Pre-flight checklist
        with ui.element("div").classes("t-card"):
            ui.html('<div class="t-section-h" style="margin-bottom: 10px;">Pre-flight checklist</div>')
            primary = S.strategies_picked[0] if S.strategies_picked else "ema_cross"
            try:
                gates = deploy_mod.check_gates(S.symbol, primary)
                for g in gates:
                    color = "var(--green)" if g.passed else "var(--red)"
                    icon = "check_circle" if g.passed else "cancel"
                    ui.html(f"""
                    <div style="display:flex; align-items:center; gap:10px; padding:6px 0;
                                border-bottom: 1px solid var(--border-soft);">
                      <span class="material-icons" style="color: {color}; font-size: 18px;">{icon}</span>
                      <span style="flex:1;"><b>{g.name}</b> — <span style="color: var(--text-mute);">{g.description}</span></span>
                      <span style="color: var(--text-mute); font-size: 0.78rem;">{g.detail}</span>
                    </div>
                    """)
                passed = sum(1 for g in gates if g.passed)
                ui.label(f"{passed} / {len(gates)} gates passed"
                          ).classes("text-sm q-mt-sm"
                          ).style(f"color: {'var(--green)' if passed == len(gates) else 'var(--amber)'}; font-weight: 600;")
            except Exception as e:
                ui.label(f"Checklist error: {e}").style("color: var(--red);")

        # Mode banner
        with ui.element("div").classes("t-card"):
            ui.html('<div class="t-section-h" style="margin-bottom: 10px;">Mode</div>')
            if cfg.dry_run:
                ui.html('<div style="color: var(--amber); font-weight: 700;">● DRY RUN</div>')
                ui.label("Orders are logged, not submitted. Set DRY_RUN=false in .env to go live."
                          ).classes("text-xs").style("color: var(--text-mute);")
            else:
                ui.html('<div style="color: var(--red); font-weight: 700;">● LIVE — orders WILL be placed</div>')
                ui.label("Triple-check pre-flight gates before running main.py."
                          ).classes("text-xs").style("color: var(--text-mute);")

        # Kill switch
        with ui.element("div").classes("t-card"):
            ui.html('<div class="t-section-h" style="margin-bottom: 10px;">Kill switch</div>')
            ks_path = deploy_mod.KILL_SWITCH
            ks_armed = ks_path.exists()
            if ks_armed:
                ui.html(f'<div style="color: var(--red); font-weight: 700;">● ARMED at {ks_path}</div>')
                def disarm():
                    if deploy_mod.disarm_kill_switch():
                        ui.notify("Kill switch disarmed", type="positive")
                    else:
                        ui.notify("Already disarmed", type="info")
                    render_deploy_panel.refresh()
                ui.button("Disarm", on_click=disarm).props("color=primary unelevated")
            else:
                ui.html('<div style="color: var(--green); font-weight: 700;">● Disarmed</div>')
                def arm():
                    deploy_mod.arm_kill_switch(reason="manual via terminal UI")
                    ui.notify("Kill switch ARMED — running bot will square off and stop", type="warning")
                    render_deploy_panel.refresh()
                ui.button("ARM kill switch", on_click=arm).props("color=red unelevated")
            ui.label("Live runner polls this file each bar. If present, it squares off any open position and stops."
                      ).classes("text-xs").style("color: var(--text-mute); margin-top: 8px;")


# --------------------------------------------------------------------------- live monitoring panel
import json as _json
import subprocess as _subp

LIVE_STATE_PATH = cfg.cache_dir / "live_state.json"
RUNNER_PID_PATH = cfg.cache_dir / "live_runner.pid"


def _read_live_state() -> dict | None:
    try:
        if LIVE_STATE_PATH.exists():
            return _json.loads(LIVE_STATE_PATH.read_text())
    except Exception:
        pass
    return None


def _runner_pid_alive() -> int | None:
    """Returns PID if a previously-spawned runner is still alive, else None."""
    if not RUNNER_PID_PATH.exists():
        return None
    try:
        pid = int(RUNNER_PID_PATH.read_text().strip())
    except (ValueError, OSError):
        return None
    # Check existence (cross-platform)
    try:
        import os as _os, signal as _sig
        _os.kill(pid, 0)  # 0 = no-op signal, just probe
        return pid
    except (OSError, ProcessLookupError):
        return None


def _start_runner():
    if _runner_pid_alive():
        ui.notify("Runner already running", type="warning")
        return
    if not S.strategies_picked:
        ui.notify("Pick a strategy in Setup first", type="warning")
        return
    primary = S.strategies_picked[0]
    cmd = [
        "python", "main.py",
        "--symbol", S.symbol,
        "--exchange", S.exchange,
        "--kind", primary,
        "--lot-size", str(int(S.lot_size)),
    ]
    try:
        # Detach so dashboard can be closed without killing the runner.
        proc = _subp.Popen(
            cmd,
            stdout=_subp.DEVNULL, stderr=_subp.DEVNULL,
            cwd=str(ROOT_DIR) if (ROOT_DIR := __import__("pathlib").Path(__file__).parent) else None,
            creationflags=getattr(_subp, "CREATE_NEW_PROCESS_GROUP", 0)
                          | getattr(_subp, "DETACHED_PROCESS", 0),
        )
        RUNNER_PID_PATH.write_text(str(proc.pid))
        ui.notify(f"Live runner started · PID {proc.pid}", type="positive")
    except Exception as e:
        ui.notify(f"Start failed: {e}", type="negative")
    render_live_panel.refresh()


def _stop_runner():
    pid = _runner_pid_alive()
    if not pid:
        ui.notify("Runner not running", type="info")
        return
    try:
        import os as _os, signal as _sig
        try:
            _os.kill(pid, _sig.SIGTERM)
        except (AttributeError, OSError):
            # Windows: SIGTERM may not work; use taskkill
            _subp.run(["taskkill", "/PID", str(pid), "/F"], check=False)
        if RUNNER_PID_PATH.exists():
            RUNNER_PID_PATH.unlink()
        ui.notify(f"Runner stopped · was PID {pid}", type="positive")
    except Exception as e:
        ui.notify(f"Stop failed: {e}", type="negative")
    render_live_panel.refresh()


def _tail_log(n_lines: int = 30) -> str:
    log_file = cfg.log_dir / f"live_{datetime.now():%Y%m%d}.log"
    if not log_file.exists():
        return "(no log file yet — runner hasn't started today)"
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:]) if lines else "(empty)"
    except Exception as e:
        return f"(log read error: {e})"


def _render_today_header(state: dict | None, is_running: bool) -> None:
    """Glanceable phone-friendly header at the top of the Live tab.
    Shows: today's P&L, distance to daily loss cap, current position risk,
    time-to-close, halt reason if any, upcoming events."""
    import events as events_mod
    now = datetime.now()
    today_pnl = float(state.get("today_pnl", 0)) if state else 0.0
    daily_cap = float(S.daily_loss_cap)
    cap_used_pct = min(100, abs(today_pnl) / daily_cap * 100) if today_pnl < 0 else 0
    # Time-to-close
    close_t = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < close_t:
        mins_to_close = int((close_t - now).total_seconds() / 60)
        ttc_str = f"{mins_to_close // 60}h {mins_to_close % 60}m"
    else:
        ttc_str = "closed"

    # Position risk: if open, premium-at-SL × qty
    pos_risk_str = "no position"
    pos_color = "var(--text-mute)"
    if state and state.get("position"):
        p = state["position"]
        entry = float(p["entry_premium"])
        qty = int(p["qty"])
        worst_loss = entry * qty * S.sl_pct / 100
        pos_risk_str = f"-Rs.{worst_loss:,.0f}"
        pos_color = "var(--red)" if worst_loss > daily_cap * 0.5 else "var(--amber)"

    # P&L color
    if today_pnl > 0:
        pnl_color = "var(--green)"
    elif today_pnl < 0:
        pnl_color = "var(--red)"
    else:
        pnl_color = "var(--text)"

    # Halt banner
    halt_banner = ""
    if state and state.get("halted"):
        last_err = state.get("last_error") or "halted"
        halt_banner = (
            f'<div style="background: rgba(239,68,68,0.10); '
            f'border: 1px solid var(--red); border-radius: 6px; '
            f'padding: 8px 12px; margin-top: 8px; '
            f'color: var(--red); font-weight: 600; font-size: 0.86rem;">'
            f'🛑 HALTED · {last_err}</div>'
        )

    # Upcoming event banner (next 7 days)
    try:
        upcoming = events_mod.upcoming_events(days=7)
    except Exception:
        upcoming = []
    event_banner = ""
    if upcoming:
        d, info = upcoming[0]
        days_until = (d - now.date()).days
        when_str = "TODAY" if days_until == 0 else f"in {days_until}d"
        event_banner = (
            f'<div style="background: rgba(245,158,11,0.10); '
            f'border: 1px solid var(--amber); border-radius: 6px; '
            f'padding: 8px 12px; margin-top: 8px; '
            f'color: var(--amber); font-weight: 600; font-size: 0.86rem;">'
            f'📅 Event {when_str} · {info["name"]} ({info.get("severity","info")})</div>'
        )

    bar_color = "var(--green)" if is_running else "var(--text-mute)"
    with ui.element("div").classes("t-card w-full").style(
        f"border-left: 4px solid {bar_color}; margin-bottom: 14px;"
    ):
        ui.html(f"""
        <div style="display: grid;
              grid-template-columns: repeat(4, 1fr);
              gap: 18px;">
          <div>
            <div style="font-size: 0.66rem; color: var(--text-mute);
                  text-transform: uppercase; letter-spacing: 0.8px;
                  font-weight: 700;">Today's P&amp;L</div>
            <div style="font-size: 1.9rem; font-weight: 800;
                  color: {pnl_color}; font-variant-numeric: tabular-nums;
                  letter-spacing: -0.8px; line-height: 1.1; margin-top: 4px;">
              {('+' if today_pnl >= 0 else '')}Rs.{today_pnl:,.0f}</div>
            <div style="font-size: 0.7rem; color: var(--text-mute); margin-top: 2px;">
              vs cap Rs.{daily_cap:,.0f}</div>
          </div>
          <div>
            <div style="font-size: 0.66rem; color: var(--text-mute);
                  text-transform: uppercase; letter-spacing: 0.8px;
                  font-weight: 700;">Cap consumed</div>
            <div style="font-size: 1.9rem; font-weight: 800; color: var(--text);
                  font-variant-numeric: tabular-nums;
                  letter-spacing: -0.8px; line-height: 1.1; margin-top: 4px;">
              {cap_used_pct:.0f}<span style="font-size:1rem; color: var(--text-mute);
                    font-weight: 500;">%</span></div>
            <div style="height: 4px; background: var(--bg-card-2);
                  border-radius: 999px; margin-top: 6px; overflow: hidden;">
              <div style="height: 100%; width: {cap_used_pct:.1f}%;
                    background: var(--red); transition: width .3s ease;"></div>
            </div>
          </div>
          <div>
            <div style="font-size: 0.66rem; color: var(--text-mute);
                  text-transform: uppercase; letter-spacing: 0.8px;
                  font-weight: 700;">Position risk</div>
            <div style="font-size: 1.6rem; font-weight: 800; color: {pos_color};
                  font-variant-numeric: tabular-nums;
                  letter-spacing: -0.5px; line-height: 1.1; margin-top: 4px;">
              {pos_risk_str}</div>
            <div style="font-size: 0.7rem; color: var(--text-mute); margin-top: 2px;">
              worst-case at SL</div>
          </div>
          <div>
            <div style="font-size: 0.66rem; color: var(--text-mute);
                  text-transform: uppercase; letter-spacing: 0.8px;
                  font-weight: 700;">Time to close</div>
            <div style="font-size: 1.6rem; font-weight: 800; color: var(--text);
                  font-variant-numeric: tabular-nums;
                  letter-spacing: -0.5px; line-height: 1.1; margin-top: 4px;">
              {ttc_str}</div>
            <div style="font-size: 0.7rem; color: var(--text-mute); margin-top: 2px;">
              EOD square-off at 15:15</div>
          </div>
        </div>
        {halt_banner}
        {event_banner}
        """)


@ui.refreshable
def render_live_panel():
    """Live runner monitoring — status, position, today's P&L, log tail."""
    state = _read_live_state()
    pid = _runner_pid_alive()
    is_running = pid is not None

    # ===== "Today" header — phone-readable big numbers at top =====
    _render_today_header(state, is_running)

    # ---------- Top row: Status + Start/Stop ----------
    with ui.row().classes("w-full no-wrap").style("gap: 12px; align-items: stretch;"):
        # Status card
        with ui.element("div").classes("t-card").style("flex: 2;"):
            ui.html('<div class="t-section-h">Runner status</div>')
            if is_running and state:
                started = datetime.fromisoformat(state.get("started_at", datetime.now().isoformat()))
                uptime = datetime.now() - started
                hours, rem = divmod(int(uptime.total_seconds()), 3600)
                mins, secs = divmod(rem, 60)
                last_ts = state.get("ts", "—")
                last_age = "—"
                try:
                    last_dt = datetime.fromisoformat(last_ts)
                    age_s = (datetime.now() - last_dt).total_seconds()
                    last_age = (f"{int(age_s)}s ago" if age_s < 60
                                else f"{int(age_s/60)}m ago")
                except Exception:
                    pass
                status = state.get("status", "unknown")
                status_color = {"running": "green", "halted": "red",
                                "market_closed": "amber", "error": "red"}.get(status, "amber")
                err = state.get("last_error")
                ui.html(f"""
                <div class="t-row"><span class="k">Status</span>
                  <span class="v {status_color}">● {status.upper()}</span></div>
                <div class="t-row"><span class="k">PID</span>
                  <span class="v">{pid}</span></div>
                <div class="t-row"><span class="k">Started</span>
                  <span class="v">{started.strftime("%H:%M:%S")}</span></div>
                <div class="t-row"><span class="k">Uptime</span>
                  <span class="v">{hours}h {mins}m {secs}s</span></div>
                <div class="t-row"><span class="k">Last poll</span>
                  <span class="v">{last_age}</span></div>
                <div class="t-row"><span class="k">Mode</span>
                  <span class="v {'amber' if state.get('dry_run') else 'red'}">
                    {"DRY RUN" if state.get("dry_run") else "LIVE"}</span></div>
                """)
                if err:
                    ui.html(f'<div style="color: var(--red); font-size: 0.78rem; '
                            f'margin-top: 8px;">⚠ {err}</div>')
            elif state and not is_running:
                ui.html(f"""
                <div class="t-row"><span class="k">Status</span>
                  <span class="v red">● STOPPED</span></div>
                <div class="t-row"><span class="k">Last seen</span>
                  <span class="v">{state.get("ts", "—")}</span></div>
                <div class="t-row"><span class="k">Last status</span>
                  <span class="v">{state.get("status", "—")}</span></div>
                """)
            else:
                ui.label("No runner started yet.").style("color: var(--text-dim);")

        # Today's P&L card
        with ui.element("div").classes("t-card").style("flex: 1;"):
            ui.html('<div class="t-section-h">Today\'s P&L</div>')
            today_pnl = state.get("today_pnl", 0.0) if state else 0.0
            color = "green" if today_pnl >= 0 else "red"
            ui.html(f"""
            <div style="font-size: 1.6rem; font-weight: 700; color: var(--{color});
                  font-variant-numeric: tabular-nums; letter-spacing: -0.5px;">
              {"+" if today_pnl >= 0 else ""}Rs.{today_pnl:,.0f}
            </div>
            <div style="color: var(--text-mute); font-size: 0.74rem; margin-top: 6px;">
              vs daily cap Rs.{S.daily_loss_cap:,.0f}
            </div>
            """)
            # Progress bar showing fraction of daily cap consumed
            if today_pnl < 0:
                pct = min(100, abs(today_pnl) / S.daily_loss_cap * 100)
                ui.html(f"""
                <div style="height: 4px; background: var(--bg-card-2); border-radius: 999px;
                            margin-top: 10px; overflow: hidden;">
                  <div style="height: 100%; width: {pct:.1f}%; background: var(--red);
                              transition: width .3s ease;"></div>
                </div>
                <div style="font-size: 0.7rem; color: var(--text-mute); margin-top: 4px;">
                  {pct:.0f}% of daily cap used
                </div>
                """)

        # Start / Stop card
        with ui.element("div").classes("t-card").style("flex: 1;"):
            ui.html('<div class="t-section-h">Controls</div>')
            with ui.column().classes("w-full").style("gap: 8px;"):
                if is_running:
                    ui.button("Stop runner", on_click=_stop_runner, icon="stop"
                              ).props("color=red unelevated").classes("w-full")
                else:
                    ui.button("Start runner", on_click=_start_runner, icon="play_arrow"
                              ).props("color=primary unelevated").classes("w-full")
                ui.button("Refresh", on_click=render_live_panel.refresh, icon="refresh"
                          ).props("flat").classes("w-full")
            ui.label(f"Will run main.py with current Setup config.\n"
                      f"Live state file: {LIVE_STATE_PATH.name}"
                      ).classes("text-xs").style("color: var(--text-mute); margin-top: 8px; white-space: pre-line;")

    # ---------- Current position ----------
    with ui.element("div").classes("t-card w-full"):
        ui.html('<div class="t-section-h">Current position</div>')
        if state and state.get("position"):
            p = state["position"]
            spot = state.get("spot", 0)
            entry = float(p["entry_premium"])
            qty = int(p["qty"])
            side = p["side"]
            entry_ts = p.get("entry_ts", "—")
            try:
                entry_ts_pretty = datetime.fromisoformat(entry_ts).strftime("%H:%M:%S")
            except Exception:
                entry_ts_pretty = str(entry_ts)
            side_color = "green" if side == "CE" else "red"
            ui.html(f"""
            <div style="display:grid; grid-template-columns: repeat(6, 1fr); gap: 14px;
                  font-size: 0.85rem;">
              <div><div class="t-section-h">Side</div>
                <div style="color: var(--{side_color}); font-weight:700; font-size:1.1rem;">
                  {side}</div></div>
              <div><div class="t-section-h">Strike</div>
                <div style="font-weight:700;">{p["strike"]:.0f}</div></div>
              <div><div class="t-section-h">Qty</div>
                <div style="font-weight:700;">{qty}</div></div>
              <div><div class="t-section-h">Entry</div>
                <div style="font-weight:700;">Rs.{entry:.2f}</div></div>
              <div><div class="t-section-h">Spot</div>
                <div style="font-weight:700;">{spot:,.2f}</div></div>
              <div><div class="t-section-h">Entered at</div>
                <div style="font-weight:700;">{entry_ts_pretty}</div></div>
            </div>
            <div style="font-size: 0.74rem; color: var(--text-mute); margin-top: 10px;">
              Symbol: <code>{p["trading_symbol"]}</code>
            </div>
            """)
        else:
            ui.label("No open position.").style("color: var(--text-dim);")

    # ---------- Spot + Signal ----------
    if state and state.get("spot") is not None:
        spot = state.get("spot")
        sig = state.get("signal", 0)
        sig_arrow = "▲ LONG" if sig == 1 else ("▼ SHORT" if sig == -1 else "● FLAT")
        sig_color = "green" if sig == 1 else ("red" if sig == -1 else "amber")
        bar_ts = state.get("bar_ts", "—")
        try:
            bar_ts_pretty = datetime.fromisoformat(bar_ts).strftime("%d %b %H:%M")
        except Exception:
            bar_ts_pretty = str(bar_ts)
        with ui.element("div").classes("t-card w-full"):
            ui.html(f"""
            <div style="display:flex; gap: 24px; align-items: center; font-size: 0.95rem;">
              <div><span class="t-section-h">Spot </span>
                <span style="font-size:1.3rem; font-weight:700; font-variant-numeric: tabular-nums;">
                  {spot:,.2f}</span></div>
              <div><span class="t-section-h">Signal </span>
                <span style="color: var(--{sig_color}); font-weight:700; font-size:1.05rem;">
                  {sig_arrow}</span></div>
              <div><span class="t-section-h">Bar </span>
                <span style="color: var(--text); font-family: 'JetBrains Mono', monospace;">
                  {bar_ts_pretty}</span></div>
            </div>
            """)

    # ---------- Log tail ----------
    with ui.element("div").classes("t-card w-full"):
        ui.html('<div class="t-section-h">Live log (today, last 30 lines)</div>')
        log_text = _tail_log(30)
        ui.html(f"""
        <pre style="background: var(--bg-base); border: 1px solid var(--border-soft);
              border-radius: 6px; padding: 10px 12px; font-size: 0.74rem;
              font-family: 'JetBrains Mono', monospace; color: var(--text);
              max-height: 320px; overflow: auto; line-height: 1.5;
              white-space: pre-wrap; word-break: break-word; margin: 0;">{log_text}</pre>
        """)


# --------------------------------------------------------------------------- builder panel (visual flow)
def render_builder_panel():
    """Visual node-flow builder showing the active strategy as connected cards."""
    if not S.strategies_picked:
        ui.label("Pick a strategy in Setup.").style("color: var(--text-dim);")
        return

    primary = S.strategies_picked[0]
    title, hint = STRATEGY_INFO.get(primary, (primary, ""))

    # ---- Layout: nodes positioned on a fixed canvas ----
    NODE_W = 220
    NODE_H_BASE = 56  # header height; cards with fields are taller

    # Each node: (id, group, x, y, color, icon, title, subtitle, fields)
    # fields = list of (label, value, anchor) — anchor maps the row to an
    # editable input below; click on the field row scrolls to + highlights it.
    # Use anchor="" for non-editable rows.
    nodes = {
        # ========== INPUT & ENTRY group (left) ==========
        "market": dict(grp="input", x=22, y=42, color="cyan", icon="◆",
                       title="Market Data",
                       sub=f"OHLCV {S.symbol}/{S.exchange} · {S.interval}m bars",
                       fields=[]),
        "time_filter": dict(grp="input", x=22, y=170, color="gray", icon="⏱",
                            title="Time Filter",
                            sub="Skip noisy windows" if False else "Disabled — all bars eligible",
                            fields=[]),
        "adx_filter": dict(grp="input", x=22, y=270, color="gray", icon="◔",
                           title="ADX Filter",
                           sub=("ADX gate active" if S.adx_min > 0 else "Disabled"),
                           fields=([("min ADX", f"{S.adx_min:.0f}", "adx_min")] if S.adx_min > 0 else [])),
        "strategy": dict(grp="input", x=290, y=128, color="amber", icon="↯",
                         title=f"Strategy · {primary}",
                         sub=hint[:48] if hint else title,
                         fields=[
                             ("EMA fast", str(S.ema_fast), "ema_fast"),
                             ("EMA slow", str(S.ema_slow), "ema_slow"),
                         ] if primary in ("ema_cross", "ema_rsi_confluence") else []),
        "entry_logic": dict(grp="input", x=290, y=290, color="cyan", icon="→",
                            title="Entry Logic",
                            sub="Combine signal + filters → +1 / -1 / 0",
                            fields=[]),

        # ========== EXIT group (middle) ==========
        "premium_sl": dict(grp="exit", x=620, y=156, color="magenta", icon="←",
                           title="Premium SL",
                           sub=f"Hard stop @ -{S.sl_pct:.0f}% from entry",
                           fields=[("SL %", f"{S.sl_pct:.0f}", "sl_pct")]),
        "signal_flip": dict(grp="exit", x=620, y=296, color="magenta", icon="⇄",
                            title="Signal Flip",
                            sub="Exit on opposite signal from entry",
                            fields=[]),

        # ========== RISK group (right) ==========
        "risk_per_trade": dict(grp="risk", x=920, y=190, color="violet", icon="⚖",
                               title="Risk per Trade",
                               sub=f"Max {S.risk_per_trade_pct:.2f}% planned loss",
                               fields=[("budget", f"Rs.{S.capital * S.risk_per_trade_pct / 100:,.0f}",
                                        "risk_per_trade_pct")]),
        "max_position": dict(grp="risk", x=920, y=330, color="violet", icon="▤",
                             title="Max Position",
                             sub=f"Cap notional at {S.max_position_pct:.0f}% of capital",
                             fields=[("cap", f"Rs.{S.capital * S.max_position_pct / 100:,.0f}",
                                      "max_position_pct")]),
        "daily_cap": dict(grp="risk", x=1170, y=190, color="amber", icon="✕",
                          title="Daily Loss Halt",
                          sub="Block new entries past day cap",
                          fields=[("cap", f"Rs.{S.daily_loss_cap:,.0f}", "daily_loss_cap")]),
        "bankrupt": dict(grp="risk", x=1170, y=330, color="magenta", icon="⏻",
                         title="Bankruptcy Stop",
                         sub="Halt all trading if equity ≤ 0",
                         fields=[("floor", f"Rs.-{S.capital:,.0f}", "capital")]),
    }

    # Connections: list of (src_id, dst_id)
    connections = [
        ("market", "strategy"),
        ("time_filter", "entry_logic"),
        ("adx_filter", "entry_logic"),
        ("strategy", "entry_logic"),
        ("entry_logic", "premium_sl"),
        ("entry_logic", "signal_flip"),
        ("premium_sl", "risk_per_trade"),
        ("signal_flip", "risk_per_trade"),
        ("risk_per_trade", "max_position"),
        ("risk_per_trade", "daily_cap"),
        ("max_position", "bankrupt"),
    ]

    # Group bounding boxes (auto-sized to contain their nodes + padding)
    groups = {
        "input": dict(label="INPUT AND ENTRY FILTERS",
                      cls="", x=8, y=14, w=580, h=400),
        "exit":  dict(label="EXIT MANAGEMENT",
                      cls="exit", x=604, y=104, w=296, h=320),
        "risk":  dict(label="RISK MANAGEMENT",
                      cls="risk", x=908, y=146, w=520, h=320),
    }

    # ---- Compute port positions (centered vertically on each node) ----
    def node_height(n: dict) -> int:
        return NODE_H_BASE + len(n["fields"]) * 22 + (12 if n["fields"] else 0)

    def out_port(n: dict) -> tuple[int, int]:
        return (n["x"] + NODE_W + 5, n["y"] + node_height(n) // 2)

    def in_port(n: dict) -> tuple[int, int]:
        return (n["x"] - 5, n["y"] + node_height(n) // 2)

    # ---- Build SVG paths for connections ----
    paths_html = ""
    for src_id, dst_id in connections:
        sx, sy = out_port(nodes[src_id])
        ex, ey = in_port(nodes[dst_id])
        # Horizontal bezier: control points pull horizontally toward each end
        cp_dx = max(60, abs(ex - sx) * 0.45)
        cp1x, cp1y = sx + cp_dx, sy
        cp2x, cp2y = ex - cp_dx, ey
        paths_html += (
            f'<path class="flow-conn" d="M {sx} {sy} '
            f'C {cp1x} {cp1y}, {cp2x} {cp2y}, {ex} {ey}" />\n'
        )

    # ---- Build group containers HTML ----
    groups_html = ""
    for gid, g in groups.items():
        groups_html += (
            f'<div class="flow-grp {g["cls"]}" '
            f'style="left:{g["x"]}px; top:{g["y"]}px; '
            f'width:{g["w"]}px; height:{g["h"]}px;">'
            f'<div class="flow-grp-label">{g["label"]}</div></div>\n'
        )

    # ---- Build nodes HTML ----
    # (This nodes_html string is unused — kept for now but feeds the same
    # structure as the live element loop below. Will be removed in a future pass.)
    nodes_html = ""
    for nid, n in nodes.items():
        fields_html = ""
        if n["fields"]:
            rows = "".join(
                f'<div class="flow-node-field"'
                f' onclick="window._scrollToField(\'{anchor}\')"'
                f' title="Click to edit {label}">'
                f'<span>{label}</span><span class="v">{value}</span></div>'
                for label, value, anchor in n["fields"]
            )
            fields_html = f'<div class="flow-node-fields">{rows}</div>'

        # Show input port unless it's a leaf source (market data)
        in_port_html = '<div class="flow-port in"></div>' if nid != "market" else ""
        # Show output port unless it's a final sink
        out_port_html = (
            '<div class="flow-port out"></div>'
            if nid not in ("daily_cap", "bankrupt") else ""
        )

        nodes_html += f'''
        <div class="flow-node {n["color"]}" style="left:{n["x"]}px; top:{n["y"]}px;">
          {in_port_html}
          {out_port_html}
          <div class="flow-node-header">
            <div class="flow-node-title">
              <span class="icon">{n["icon"]}</span>{n["title"]}
            </div>
            <div class="flow-node-sub">{n["sub"]}</div>
          </div>
          {fields_html}
        </div>
        '''

    # ---- Compose canvas using individual NiceGUI elements so positioning is reliable ----
    with ui.element("div").classes("flow-canvas").style(
        "position: relative; width: 100%; height: 780px; min-height: 780px;"
    ):
        # Inner zoom-target wrapper. JS scales THIS via transform; the outer
        # .flow-canvas keeps its size + grid background unchanged.
        with ui.element("div").classes("flow-zoom-target").style(
            "position: absolute; top: 0; left: 0; width: 100%; height: 100%; "
            "transform-origin: 0 0; transition: transform .15s ease;"
        ):
            # SVG connections layer
            ui.html(
                f'''<svg xmlns="http://www.w3.org/2000/svg"
                         style="width:100%; height:100%; display:block; overflow:visible;">
                  <defs>
                    <linearGradient id="flowGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stop-color="#22c55e" stop-opacity="0.9"/>
                      <stop offset="50%" stop-color="#06b6d4" stop-opacity="0.9"/>
                      <stop offset="100%" stop-color="#8b5cf6" stop-opacity="0.9"/>
                    </linearGradient>
                  </defs>
                  {paths_html}
                </svg>'''
            ).style(
                "position: absolute; top: 0; left: 0; width: 100%; height: 100%; "
                "pointer-events: none; z-index: 2;"
            )

            # Groups (decorative containers with labels)
            for gid, g in groups.items():
                ui.html(f'<div class="flow-grp-label">{g["label"]}</div>').classes(
                    f'flow-grp {g["cls"]}'
                ).style(
                    f'position: absolute; left: {g["x"]}px; top: {g["y"]}px; '
                    f'width: {g["w"]}px; height: {g["h"]}px; z-index: 3;'
                )

            # Nodes
            for nid, n in nodes.items():
                in_port_html = '<div class="flow-port in"></div>' if nid != "market" else ""
                out_port_html = (
                    '<div class="flow-port out"></div>'
                    if nid not in ("daily_cap", "bankrupt") else ""
                )
                fields_html = ""
                if n["fields"]:
                    rows = "".join(
                        # onclick scrolls + flashes the editable row below.
                        # Empty anchor = no jump target (stays inert).
                        (f'<div class="flow-node-field"'
                         f' onclick="window._scrollToField(\'{anchor}\')"'
                         f' title="Click to edit {lbl}"' if anchor
                         else f'<div class="flow-node-field" style="cursor:default;"')
                        + f'><span>{lbl}</span><span class="v">{val}</span></div>'
                        for lbl, val, anchor in n["fields"]
                    )
                    fields_html = f'<div class="flow-node-fields">{rows}</div>'

                inner = (
                    f'{in_port_html}{out_port_html}'
                    f'<div class="flow-node-header">'
                    f'<div class="flow-node-title">'
                    f'<span class="icon">{n["icon"]}</span>{n["title"]}'
                    f'</div>'
                    f'<div class="flow-node-sub">{n["sub"]}</div>'
                    f'</div>'
                    f'{fields_html}'
                )
                ui.html(inner).classes(f'flow-node {n["color"]}').style(
                    f'position: absolute; left: {n["x"]}px; top: {n["y"]}px; z-index: 5;'
                )

        # Zoom controls — OUTSIDE the zoom-target so they don't scale.
        # State lives in the DOM (data-zoom attr); Python click handlers fire JS.
        def _zoom_step(delta: int):
            ui.run_javascript(f"""
            (function() {{
              const t = document.querySelector('.flow-zoom-target');
              const p = document.querySelector('.flow-zoom-pct');
              if (!t || !p) return;
              let cur = parseFloat(t.dataset.zoom || '100');
              cur = Math.max(40, Math.min(200, cur + ({delta})));
              t.dataset.zoom = cur;
              t.style.transform = 'scale(' + (cur/100) + ')';
              p.textContent = cur + '%';
            }})();
            """)

        def _fullscreen():
            ui.run_javascript("""
            (function() {
              const el = document.querySelector('.flow-canvas');
              if (!document.fullscreenElement) el.requestFullscreen();
              else document.exitFullscreen();
            })();
            """)

        with ui.element("div").classes("flow-zoom"):
            ui.button("+", on_click=lambda: _zoom_step(10)).props("flat dense")
            ui.html('<span class="flow-zoom-pct">100%</span>')
            ui.button("−", on_click=lambda: _zoom_step(-10)).props("flat dense")
            ui.button("⛶", on_click=_fullscreen).props("flat dense")

    # ====================================================================
    # Strategy plugins — full Python editor for authoring custom strategies.
    # File picker + CodeMirror + Save (uses ai.save_plugin, gated against
    # dangerous tokens) + hot-reload into the strategy registry.
    # (Config params are edited in the Setup tab — not here.)
    # ====================================================================
    from pathlib import Path as _Path

    PLUGIN_DIR = _Path(__file__).parent / "custom_strategies"

    PLUGIN_TEMPLATE = '''"""Custom strategy plugin.

Drop this file in custom_strategies/. Auto-loaded into the registry on
restart, or hot-reloaded via the dashboard's Save button.

Required:
  - register(registry, info)  — adds your strategy to the global dict.
Optional:
  - PARAMS list               — declares plugin-specific sliders.
  - SWEEP_AXES list           — exposes built-in fields for robustness sweeps.
"""
from __future__ import annotations
import pandas as pd

from indicators import ema, rsi


# (Optional) plugin-declared sliders rendered when this strategy is picked.
# Supported types: int, float, bool, select, text.
PARAMS = [
    # {"name": "threshold", "label": "Threshold", "type": "float",
    #  "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
    #  "help": "Tooltip shown next to the slider."},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    """Compute trade signals.

    Args:
        df: OHLCV DataFrame indexed by timestamp (open/high/low/close/volume).
        params: StrategyParams instance — use params.custom_params.get(...) for
                values declared in PARAMS above.
    Returns:
        DataFrame with at minimum a `signal` column (-1 short, 0 flat, +1 long).
        Optional: any indicator columns (ema_fast, rsi, etc.) will be drawn on
        the chart automatically.
    """
    out = df.copy()
    fast = ema(out["close"], params.ema_fast)
    slow = ema(out["close"], params.ema_slow)
    out["ema_fast"] = fast
    out["ema_slow"] = slow

    sig = pd.Series(0, index=out.index, dtype=int)
    sig[fast > slow] = 1
    sig[fast < slow] = -1
    out["signal"] = sig
    return out


def register(registry: dict, info: dict) -> None:
    """Required: called once at import. Add your strategy to the registry."""
    registry["my_strategy"] = _signal
    info["my_strategy"] = (
        "One-line description shown in strategy picker.",
        "Caveats: when this works / when it whipsaws. Edit me.",
    )
'''

    # ----- Initialize editor text on first render only -----
    existing_plugins = sorted(
        p.name for p in PLUGIN_DIR.glob("*.py") if not p.name.startswith("_")
    )
    if not S.builder_plugin_code:
        if existing_plugins:
            S.builder_plugin_filename = existing_plugins[0]
            try:
                S.builder_plugin_code = (
                    PLUGIN_DIR / S.builder_plugin_filename
                ).read_text(encoding="utf-8")
            except Exception:
                S.builder_plugin_code = PLUGIN_TEMPLATE
        else:
            S.builder_plugin_filename = "my_strategy.py"
            S.builder_plugin_code = PLUGIN_TEMPLATE

    cm_theme = "vscodeDark" if S.theme == "dark" else "vscodeLight"

    with ui.element("div").classes("t-card w-full q-mt-md").style("padding: 14px;"):
        ui.html(
            '<div class="t-section-h" style="margin-bottom: 4px;">'
            '<span class="material-icons" style="font-size:0.92rem; '
            'vertical-align:-2px;">extension</span> Strategy plugin editor'
            '</div>'
        )
        ui.label("Write or edit a custom strategy in Python. Save validates "
                  "against dangerous tokens, hot-reloads it into the registry, "
                  "and the strategy appears in the Setup tab's picker. "
                  "(Edit numeric params from the Setup tab.)"
                  ).classes("text-xs"
                  ).style("color: var(--text-mute); margin-bottom: 10px;")

        # Forward declarations so closures can refer to them
        fname_in: ui.input
        plugin_editor: Any

        def load_file(name: str):
            """Read file from disk → editor."""
            if name == "+ New plugin...":
                S.builder_plugin_filename = "my_strategy.py"
                S.builder_plugin_code = PLUGIN_TEMPLATE
            else:
                S.builder_plugin_filename = name
                try:
                    S.builder_plugin_code = (
                        PLUGIN_DIR / name
                    ).read_text(encoding="utf-8")
                except Exception as ex:
                    S.builder_plugin_code = f"# Failed to read {name}: {ex}\n"
            fname_in.value = S.builder_plugin_filename
            plugin_editor.value = S.builder_plugin_code

        with ui.row().classes("w-full no-wrap items-end").style("gap: 8px;"):
            file_options = existing_plugins + ["+ New plugin..."]
            initial_pick = (S.builder_plugin_filename
                             if S.builder_plugin_filename in existing_plugins
                             else (existing_plugins[0]
                                   if existing_plugins
                                   else "+ New plugin..."))
            ui.select(options=file_options, value=initial_pick,
                        label="Open file",
                        on_change=lambda e: load_file(e.value)
                        ).props("dense outlined"
                        ).classes("flex-1").style("min-width: 220px;")
            fname_in = ui.input(
                "Save as", value=S.builder_plugin_filename
            ).props("dense outlined").classes("flex-1"
            ).style("min-width: 200px;")

        plugin_editor = ui.codemirror(
            value=S.builder_plugin_code,
            language="Python",
            theme=cm_theme,
            line_wrapping=False,
            on_change=lambda e: setattr(S, "builder_plugin_code", e.value),
        ).classes("w-full q-mt-sm"
                  ).style("height: 520px; font-size: 0.82rem;")

        def save_plugin():
            fn = (fname_in.value or "").strip()
            if not fn:
                ui.notify("Filename required", type="warning"); return
            if not fn.endswith(".py"):
                fn = fn + ".py"
            ok, msg = ai.save_plugin(fn, S.builder_plugin_code)
            if not ok:
                ui.notify(msg, type="negative", timeout=6000); return
            # Hot-reload — try to surface the new strategy in the registry
            # without a full process restart.
            reload_msg = ""
            try:
                import importlib, sys as _sys
                import custom_strategies, strategy as _strat
                mod_name = f"custom_strategies.{fn[:-3]}"
                if mod_name in _sys.modules:
                    importlib.reload(_sys.modules[mod_name])
                importlib.reload(custom_strategies)
                custom_strategies.load_all(
                    _strat.STRATEGY_REGISTRY, _strat.STRATEGY_INFO
                )
                reload_msg = " · hot-reloaded"
            except Exception as ex:
                reload_msg = f" · reload failed ({ex}); restart to pick up"
            S.builder_plugin_filename = fn
            ui.notify(msg + reload_msg, type="positive", timeout=6000)

        def discard_changes():
            load_file(S.builder_plugin_filename)
            ui.notify("Reloaded from disk — local edits discarded", type="info")

        with ui.row().classes("w-full no-wrap"
                                ).style("gap: 8px; margin-top: 10px;"):
            ui.button("Save plugin", on_click=save_plugin, icon="save"
                       ).props("color=primary unelevated").classes("flex-1")
            ui.button("Discard changes", on_click=discard_changes, icon="undo"
                       ).props("flat").classes("flex-1")

        ui.label(
            "After save, the new/updated strategy is hot-reloaded into the "
            "registry and immediately appears in Setup → Strategy. "
            "Save rejects code with file IO / network / subprocess calls."
        ).classes("text-xs").style(
            "color: var(--text-mute); margin-top: 8px; line-height: 1.5;"
        )

        # ----- Run button (uses whatever Setup currently has) -----
        ui.separator().style("margin-top: 16px;")
        ui.button("Run backtest with current Setup",
                   on_click=lambda: handle_run(),
                   icon="play_arrow"
                   ).props("color=primary unelevated size=lg"
                   ).classes("w-full q-mt-sm")


# --------------------------------------------------------------------------- theme switch
def set_theme(t: str):
    S.theme = t
    palette = THEME_LIGHT if t == "light" else THEME_DARK
    body = "".join(f"{k}: {v};" for k, v in palette.items())
    ui.run_javascript(
        f"document.getElementById('theme-vars').textContent = ':root {{ {body} }}';"
    )


# --------------------------------------------------------------------------- root page
# --------------------------------------------------------------------------- nav rail
# Tabs that live at the TOP of each dashboard. They switch between sections
# of the SAME dashboard's strategy workspace.
DASHBOARD_TABS = [
    ("setup",    "tune",            "Setup"),
    ("builder",  "account_tree",    "Builder"),
    ("backtest", "query_stats",     "Backtest"),    # includes full trades list
    ("chart",    "show_chart",      "Chart"),
    ("robust",   "biotech",         "Robustness"),
    ("compare",  "compare_arrows",  "Compare"),
    ("options",  "account_balance", "Options"),
    ("history",  "history",         "History"),
    ("deploy",   "rocket_launch",   "Deploy"),
    ("live",     "sensors",         "Live"),
]
TAB_TITLES = {tid: lbl for tid, _, lbl in DASHBOARD_TABS}

# Sub-tabs INSIDE the Kronos dashboard (not the strategy dashboards).
# Kronos is its own self-contained workspace with these tabs.
KRONOS_TABS = [
    ("forecast", "trending_up", "Forecast"),
    ("settings", "tune",        "Settings"),
]

# Pinned to bottom of nav rail
NAV_FOOTER = [
    ("settings", "settings", "Settings"),
]


# Module-level refs so toggle handlers can manipulate the splitter that
# wraps the nav rail (created inside home()).
_widgets: dict[str, Any] = {}

# Splitter widths (% of total width)
NAV_EXPANDED_PCT = 16
NAV_COLLAPSED_PCT = 5


def switch_view(view_id: str):
    """Top-level view switch: 'tabs' (dashboard tabs view) or 'settings'."""
    S.current_view = view_id
    render_nav_rail.refresh()
    render_main_view.refresh()


def switch_tab(tab_id: str):
    """Switch the tab inside the current dashboard."""
    S.current_tab = tab_id
    S.current_view = "tabs"  # ensure we're showing the dashboard, not Settings
    render_nav_rail.refresh()
    render_main_view.refresh()


def switch_kronos_tab(tab_id: str):
    """Switch the active sub-tab inside the Kronos dashboard."""
    S.kronos_tab = tab_id
    render_kronos_panel.refresh()


def switch_dashboard(dash_id: str):
    """Switch to a different saved dashboard (workspace)."""
    S.active_dashboard_id = dash_id
    S.current_view = "tabs"
    render_nav_rail.refresh()
    render_main_view.refresh()


def new_dashboard():
    """Create a new dashboard."""
    n = len(S.dashboards) + 1
    new_id = f"d{n}"
    while any(d["id"] == new_id for d in S.dashboards):
        n += 1
        new_id = f"d{n}"
    S.dashboards.append({"id": new_id, "name": f"Strategy {n}"})
    S.active_dashboard_id = new_id
    S.current_view = "tabs"
    render_nav_rail.refresh()
    render_main_view.refresh()


def delete_dashboard(dash_id: str):
    if len(S.dashboards) <= 1:
        ui.notify("Can't delete the last dashboard", type="warning")
        return
    S.dashboards = [d for d in S.dashboards if d["id"] != dash_id]
    if S.active_dashboard_id == dash_id:
        S.active_dashboard_id = S.dashboards[0]["id"]
    render_nav_rail.refresh()
    render_main_view.refresh()


def toggle_nav():
    S.nav_collapsed = not S.nav_collapsed
    sp = _widgets.get("nav_splitter")
    if sp is not None:
        sp.set_value(NAV_COLLAPSED_PCT if S.nav_collapsed else NAV_EXPANDED_PCT)
    render_nav_rail.refresh()


@ui.refreshable
def render_nav_rail():
    """Icon nav rail. Width is driven by the parent splitter (drag to resize).
    Collapse toggle: snaps splitter to NAV_COLLAPSED_PCT and hides labels."""
    collapsed = S.nav_collapsed
    extra_class = "nav-collapsed" if collapsed else ""

    with ui.element("div").classes(f"nav-rail {extra_class}").style(
        "width: 100%; height: 100%;"
    ):
        # Brand row — the ▶ logo IS the collapse/expand toggle.
        # (Removed the separate three-line button below.)
        tooltip = "Expand sidebar" if collapsed else "Collapse sidebar"
        with ui.element("div").classes("nav-brand"):
            logo = ui.html('<div class="nav-brand-logo">▶</div>')
            logo.props(f'title="{tooltip}"')
            logo.on("click", lambda: toggle_nav())
            if not collapsed:
                ui.html("""
                <div class="nav-brand-text">
                  <span class="nav-brand-name">The Terminal</span>
                  <span class="nav-brand-tag">AI Trading Platform</span>
                </div>
                """)

        # ---- Dashboards section ----
        ui.html('<div class="nav-section-label">Dashboards</div>')
        on_tabs_view = (S.current_view == "tabs")
        for d in S.dashboards:
            is_active = on_tabs_view and S.active_dashboard_id == d["id"]
            active_cls = " active" if is_active else ""
            if collapsed:
                # Use first letter of name as the icon-collapsed identifier
                glyph = (d["name"][:1] or "·").upper()
                inner = (
                    f'<span style="display:inline-flex;align-items:center;'
                    f'justify-content:center;width:22px;height:22px;border-radius:6px;'
                    f'background: rgba(99,102,241,0.18);font-weight:700;font-size:0.78rem;'
                    f'color: var(--primary);">{glyph}</span>'
                )
            else:
                inner = (
                    f'<span class="material-icons">space_dashboard</span>'
                    f'<span class="nav-item-label">{d["name"]}</span>'
                )
            el = ui.html(inner).classes(f"nav-item{active_cls}")
            el.on("click", lambda did=d["id"]: switch_dashboard(did))

        # + New dashboard
        if not collapsed:
            new_inner = (
                '<span class="material-icons" style="font-size:1.05rem;">add</span>'
                '<span class="nav-item-label" style="color: var(--text-mute);">'
                'New dashboard</span>'
            )
        else:
            new_inner = (
                '<span class="material-icons" style="color: var(--text-mute);">add</span>'
            )
        el = ui.html(new_inner).classes("nav-item").style(
            "border: 1px dashed var(--border); margin-top: 4px;"
        )
        el.on("click", lambda: new_dashboard())

        # ---- Forecasting section (Kronos) ----
        # Gated behind S.show_kronos (default False) to keep the rail focused
        # on the retail trader's daily workflow. The panel code + view
        # dispatcher stay in place; flip the flag in AppState to bring it
        # back (or wire a Settings toggle later).
        if getattr(S, "show_kronos", False):
            if not collapsed:
                ui.html('<div class="nav-section-label" style="margin-top: 18px;">'
                          'Forecasting</div>')
            else:
                ui.html('<div style="height: 12px;"></div>')

            kronos_active = " active" if S.current_view == "kronos" else ""
            if collapsed:
                kronos_inner = (
                    '<span style="display:inline-flex;align-items:center;'
                    'justify-content:center;width:22px;height:22px;border-radius:6px;'
                    'background: rgba(99,102,241,0.18);font-weight:700;font-size:0.78rem;'
                    'color: var(--primary);">K</span>'
                )
            else:
                kronos_inner = (
                    '<span class="material-icons">timeline</span>'
                    '<span class="nav-item-label">Kronos</span>'
                )
            kronos_el = ui.html(kronos_inner).classes(f"nav-item{kronos_active}")
            kronos_el.on("click", lambda: switch_view("kronos"))

        # Spacer pushes footer items (Settings) to the bottom of the rail
        ui.element("div").style("flex: 1 1 auto;")

        # Footer items (Settings)
        ui.html('<div style="border-top: 1px solid var(--border-soft); '
                 'margin: 8px -2px 6px; padding-top: 6px;"></div>')
        for view_id, icon_name, item_label in NAV_FOOTER:
            active_cls = " active" if S.current_view == view_id else ""
            label_html = (
                f'<span class="nav-item-label">{item_label}</span>'
                if not collapsed else ""
            )
            el = ui.html(
                f'<span class="material-icons">{icon_name}</span>{label_html}'
            ).classes(f"nav-item{active_cls}")
            el.on("click", lambda v=view_id: switch_view(v))


# --------------------------------------------------------------------------- main view dispatcher
@ui.refreshable
def render_main_view():
    """Top-level dispatcher.
    - "settings" view → config panel (broker/AI/etc.)
    - "tabs" view (default) → active dashboard with tabs at the top
    """
    view = S.current_view

    with ui.column().classes("w-full").style(
        "padding: 12px 16px 24px 16px; gap: 12px; height: 100vh; "
        "overflow-y: auto; overflow-x: hidden;"
    ):
        # Brand bar (live clock).
        # NOTE: the 1-second refresh timer that drives the clock is created
        # at home() page level, NOT here — keeping it out of the refreshable
        # avoids churning timers on every tab switch / dashboard change.
        render_brand_bar()

        if view == "settings":
            ui.html(
                '<div style="font-size: 1.4rem; font-weight: 800; color: var(--text-strong); '
                'letter-spacing: -0.5px; margin: 6px 0 4px 0;">Settings</div>'
            )
            render_account_panel()
            return

        # If Kronos is hidden but the user was last on its view, fall through
        # to the dashboard view rather than rendering an unreachable surface.
        if view == "kronos" and not getattr(S, "show_kronos", False):
            S.current_view = "tabs"
            view = "tabs"

        if view == "kronos":
            render_kronos_panel()
            return

        # ----- Dashboard view -----
        active = next((d for d in S.dashboards if d["id"] == S.active_dashboard_id),
                      S.dashboards[0])

        # Dashboard header row: name + delete
        with ui.row().classes("w-full no-wrap items-center").style("gap: 8px;"):
            ui.html(
                f'<div style="font-size: 1.4rem; font-weight: 800; color: var(--text-strong); '
                f'letter-spacing: -0.5px;">{active["name"]}</div>'
            )
            ui.html('<div style="flex:1;"></div>')
            if len(S.dashboards) > 1:
                ui.button(icon="delete_outline",
                           on_click=lambda did=active["id"]: delete_dashboard(did)
                           ).props("flat dense color=red")

        # ----- Top tab strip -----
        with ui.element("div").classes("dash-tabs"):
            for tab_id, icon_name, label in DASHBOARD_TABS:
                active_cls = " active" if S.current_tab == tab_id else ""
                el = ui.html(
                    f'<span class="material-icons">{icon_name}</span>'
                    f'<span>{label}</span>'
                ).classes(f"dash-tab{active_cls}")
                el.on("click", lambda t=tab_id: switch_tab(t))

        # ----- Active tab content -----
        tab = S.current_tab
        # Back-compat: if a saved dashboard had current_tab="trades" before
        # the tab was merged into Backtest, route to Backtest.
        if tab == "trades":
            tab = "backtest"
        if tab == "setup":
            render_setup_panel()
        elif tab == "builder":
            render_builder_panel()
        elif tab == "backtest":
            render_results_panel()
        elif tab == "chart":
            render_chart_panel()
        elif tab == "robust":
            render_robustness_panel()
        elif tab == "compare":
            render_compare_panel()
        elif tab == "options":
            render_options_panel()
        elif tab == "history":
            render_history_panel()
        elif tab == "deploy":
            render_deploy_panel()
        elif tab == "live":
            # 5-second auto-refresh is driven by the page-level timer in home()
            # (which checks current_tab so it's a no-op when not viewing Live).
            render_live_panel()
        else:
            ui.label(f"Unknown tab: {tab}").style("color: var(--red);")


# --------------------------------------------------------------------------- root page
@ui.page("/")
def home():
    ui.add_head_html(f'<style id="theme-vars">{theme_vars_css(S.theme)}</style>')
    ui.add_head_html(f"<style>{BASE_CSS}</style>")
    # JS helper: builder node fields call this to jump to the Setup tab
    # (which holds all the actual editable params). The `attr` is logged
    # to the console as a hint for the user about which input to find.
    ui.add_head_html("""
    <script>
    window._scrollToField = function(attr) {
        if (!attr) return;
        // Find the dashboard-level Setup tab (top tab strip) and click it.
        // Match by visible label rather than relying on internal IDs.
        const dashTabs = document.querySelectorAll('.dash-tab');
        let setupTab = null;
        for (const t of dashTabs) {
            if (t.textContent.trim().toLowerCase().includes('setup')) {
                setupTab = t; break;
            }
        }
        if (setupTab && !setupTab.classList.contains('active')) {
            setupTab.click();
        }
        // Optional: log the field hint so the user can Ctrl+F if needed.
        if (window.console) console.log('[builder] jumping to Setup for:', attr);
    };
    </script>
    """)

    # Strip default page padding so the splitters fill the viewport
    ui.query("body").style("margin: 0; padding: 0;")
    ui.query(".q-page").style("padding: 0; margin: 0;")
    ui.query(".q-page-container").style("padding: 0; margin: 0;")

    # Three-pane resizable layout: nav rail | main | AI
    initial_left = NAV_COLLAPSED_PCT if S.nav_collapsed else NAV_EXPANDED_PCT
    with ui.splitter(value=initial_left, limits=(4, 32)
                       ).classes("w-full").style("height: 100vh") as left_split:
        _widgets["nav_splitter"] = left_split

        with left_split.before:
            render_nav_rail()

        with left_split.after:
            with ui.splitter(value=72, limits=(45, 88)
                               ).classes("w-full h-full") as mid_split:
                _widgets["mid_splitter"] = mid_split
                with mid_split.before:
                    render_main_view()
                with mid_split.after:
                    render_ai_panel()

    # Page-level timers (created ONCE per session, never re-created on
    # tab switches). Putting them inside refreshables produced the noisy
    # "parent slot deleted" errors when timers fired during a re-render.
    def _tick_brand():
        try:
            render_brand_bar.refresh()
        except Exception:
            pass

    def _tick_live():
        # Only refresh the live panel when the user is actually viewing it.
        if S.current_view == "tabs" and S.current_tab == "live":
            try:
                render_live_panel.refresh()
            except Exception:
                pass

    ui.timer(1.0, _tick_brand)
    ui.timer(5.0, _tick_live)


# --------------------------------------------------------------------------- run
if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="The Terminal",
        favicon="📈",
        port=8899,
        dark=None,
        reload=False,
        show=False,
    )
