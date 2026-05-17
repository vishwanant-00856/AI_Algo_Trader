"""Streamlit dashboard for backtesting and tuning strategies.

Run:
    streamlit run app.py
"""
from __future__ import annotations
import itertools
import json
import logging
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from auth import get_client
import ai_assistant as ai
from backtest import BacktestConfig, run_backtest
from config import cfg
from data import fetch_candles, get_option_chain
import deploy
import leaderboard as lb
from metrics import compute as compute_stats
from option_analytics import stats as chain_stats
import presets
from strategy import PLUGIN_PARAMS, PLUGIN_SWEEP_AXES, STRATEGY_INFO, StrategyParams, list_strategies


# Built-in dataclass fields exposed to the param sweep, per strategy. Each
# axis is an int/float field on StrategyParams. Plugin-declared params get
# appended automatically below from PLUGIN_PARAMS.
_BUILTIN_SWEEP_AXES: dict[str, list[dict]] = {
    "ema_cross": [
        {"label": "EMA fast", "name": "ema_fast", "type": "int",
         "lo": 3, "hi": 80, "default_range": (5, 20), "step": 2},
        {"label": "EMA slow", "name": "ema_slow", "type": "int",
         "lo": 5, "hi": 200, "default_range": (15, 50), "step": 5},
    ],
    "macd_cross": [
        {"label": "MACD fast", "name": "macd_fast", "type": "int",
         "lo": 5, "hi": 30, "default_range": (8, 16), "step": 1},
        {"label": "MACD slow", "name": "macd_slow", "type": "int",
         "lo": 15, "hi": 60, "default_range": (20, 35), "step": 2},
        {"label": "MACD signal", "name": "macd_signal", "type": "int",
         "lo": 5, "hi": 20, "default_range": (7, 12), "step": 1},
    ],
    "supertrend": [
        {"label": "Period", "name": "st_period", "type": "int",
         "lo": 5, "hi": 50, "default_range": (7, 20), "step": 2},
        {"label": "Multiplier", "name": "st_multiplier", "type": "float",
         "lo": 1.0, "hi": 6.0, "default_range": (2.0, 4.0), "step": 0.5},
    ],
    "rsi_meanrev": [
        {"label": "RSI period", "name": "rsi_period", "type": "int",
         "lo": 5, "hi": 50, "default_range": (10, 25), "step": 2},
        {"label": "Oversold", "name": "rsi_oversold", "type": "int",
         "lo": 10, "hi": 45, "default_range": (20, 35), "step": 5},
        {"label": "Overbought", "name": "rsi_overbought", "type": "int",
         "lo": 55, "hi": 90, "default_range": (65, 80), "step": 5},
    ],
    "bollinger_breakout": [
        {"label": "BB window", "name": "bb_window", "type": "int",
         "lo": 10, "hi": 60, "default_range": (15, 35), "step": 2},
        {"label": "BB std", "name": "bb_std", "type": "float",
         "lo": 1.0, "hi": 4.0, "default_range": (1.5, 3.0), "step": 0.25},
    ],
    "donchian_breakout": [
        {"label": "Period", "name": "donch_period", "type": "int",
         "lo": 5, "hi": 60, "default_range": (10, 30), "step": 2},
    ],
    "vwap_pullback": [
        {"label": "Slope window", "name": "vwap_slope_window", "type": "int",
         "lo": 2, "hi": 30, "default_range": (3, 10), "step": 1},
        {"label": "Touch band %", "name": "vwap_band_pct", "type": "float",
         "lo": 0.02, "hi": 0.50, "default_range": (0.05, 0.20), "step": 0.02},
    ],
    "orb": [
        {"label": "Range minutes", "name": "orb_range_min", "type": "int",
         "lo": 5, "hi": 60, "default_range": (10, 30), "step": 5},
    ],
    "chart_option": [
        {"label": "Target delta", "name": "target_delta", "type": "float",
         "lo": 0.20, "hi": 0.70, "default_range": (0.30, 0.55), "step": 0.05},
    ],
}


def _sweep_axes(strategy_name: str) -> list[dict]:
    """Return a list of sweepable axes for `strategy_name`.

    Combines hard-coded built-in axes with the plugin's int/float PARAMS.
    Plus a universal ADX axis since it applies to every strategy.
    """
    axes: list[dict] = []
    # Built-in dataclass-field axes
    for ax in _BUILTIN_SWEEP_AXES.get(strategy_name, []):
        axes.append({**ax, "kind": "field"})
    # Plugin-declared SWEEP_AXES — built-in fields the plugin re-uses.
    for ax in PLUGIN_SWEEP_AXES.get(strategy_name, []):
        axes.append({**ax, "kind": "field"})

    # Plugin-declared params (only numeric types are sweepable)
    for spec in PLUGIN_PARAMS.get(strategy_name, []):
        if spec.get("type") not in ("int", "float"):
            continue
        mn, mx = spec["min"], spec["max"]
        qtr = (mx - mn) / 4
        axes.append({
            "label": spec.get("label", spec["name"]),
            "name": spec["name"],
            "type": spec["type"],
            "lo": mn, "hi": mx,
            "default_range": (mn + qtr, mx - qtr),
            "step": spec.get("step", 1 if spec["type"] == "int" else 0.1),
            "kind": "custom",
        })

    # Universal ADX axis (applies to every strategy via the engine)
    axes.append({
        "label": "ADX gate", "name": "adx_min", "type": "float",
        "lo": 0.0, "hi": 50.0, "default_range": (15.0, 35.0), "step": 5.0,
        "kind": "field",
    })
    return axes


def _apply_sweep_value(pp: StrategyParams, axis: dict, value) -> None:
    """Apply a swept value to the right slot — dataclass field or custom_params dict."""
    cast = int if axis["type"] == "int" else float
    if axis["kind"] == "field":
        setattr(pp, axis["name"], cast(value))
    else:  # custom
        if not isinstance(pp.custom_params, dict):
            pp.custom_params = {}
        pp.custom_params[axis["name"]] = cast(value)


def _render_plugin_params(strategy_name: str) -> dict:
    """Render plugin-declared param widgets and return current values keyed by name."""
    specs = PLUGIN_PARAMS.get(strategy_name, [])
    values: dict = {}
    for spec in specs:
        key = f"plugin_{strategy_name}_{spec['name']}"
        ptype = spec.get("type", "float")
        label = spec.get("label", spec["name"])
        default = spec.get("default")
        helptxt = spec.get("help")
        try:
            if ptype == "int":
                values[spec["name"]] = st.slider(
                    label, int(spec["min"]), int(spec["max"]), int(default),
                    int(spec.get("step", 1)), key=key, help=helptxt,
                )
            elif ptype == "float":
                values[spec["name"]] = st.slider(
                    label, float(spec["min"]), float(spec["max"]), float(default),
                    float(spec.get("step", 0.1)), key=key, help=helptxt,
                )
            elif ptype == "bool":
                values[spec["name"]] = st.checkbox(
                    label, value=bool(default), key=key, help=helptxt,
                )
            elif ptype == "select":
                opts = spec["options"]
                idx = opts.index(default) if default in opts else 0
                values[spec["name"]] = st.selectbox(
                    label, opts, index=idx, key=key, help=helptxt,
                )
            elif ptype == "text":
                values[spec["name"]] = st.text_input(
                    label, value=str(default), key=key, help=helptxt,
                )
            else:
                # Unknown type — fall back to default value, no widget rendered.
                values[spec["name"]] = default
        except Exception:
            # If a spec is malformed, fall back to default rather than crashing.
            values[spec["name"]] = default
    return values

logging.basicConfig(level=logging.WARNING)

st.set_page_config(page_title="The Terminal", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

# Theme: persisted in session state, applied to <body> via JS so all CSS
# variables update at once (no re-render of components needed).
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

# AI Co-Pilot state — initialized early so sidebar toggle can flip it before
# the panel itself is rendered later in the script.
if "ai_open" not in st.session_state:
    st.session_state.ai_open = False
if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = []
if "ai_pending_save" not in st.session_state:
    st.session_state.ai_pending_save = []
if "ai_pending_orders" not in st.session_state:
    st.session_state.ai_pending_orders = []

# --------------------------------------------------------------- theme variables
# Two complete palettes. Emitted as a `:root` block on every rerun based on
# the active theme — that's what actually drives the look. Static CSS below
# only references var(--xxx).
THEME_DARK_VARS = """
  --bg-base: #0a0e1a;
  --bg-card: #131829;
  --bg-card-2: #1a2036;
  --bg-elevated: #1e2540;
  --bg-tint: rgba(99,102,241,0.06);
  --border: #232a47;
  --border-soft: #1e2540;
  --border-strong: #2d3556;
  --text: rgb(243, 245, 252);
  --text-strong: #ffffff;
  --text-dim: #94a3b8;
  --text-mute: #64748b;
  --primary: #6366f1;
  --primary-hover: #818cf8;
  --primary-soft: rgba(99,102,241,0.15);
  --gradient-primary: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
  --green: #22c55e;
  --green-soft: rgba(34,197,94,0.15);
  --red: #ef4444;
  --red-soft: rgba(239,68,68,0.15);
  --amber: #f59e0b;
  --amber-soft: rgba(245,158,11,0.15);
  --shadow-xs: 0 1px 2px rgba(0,0,0,0.30);
  --shadow-sm: 0 2px 4px rgba(0,0,0,0.35);
  --shadow-md: 0 4px 12px rgba(0,0,0,0.40);
  --shadow-lg: 0 8px 24px rgba(0,0,0,0.45);
  --shadow-glow: 0 0 0 3px rgba(99,102,241,0.18);
  --radius-sm: 6px;
  --radius-md: 10px;
  --radius-lg: 14px;
  --radius-pill: 999px;
  --font-sans: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
"""

THEME_LIGHT_VARS = """
  --bg-base: #f7f8fb;
  --bg-card: #ffffff;
  --bg-card-2: #f1f3f8;
  --bg-elevated: #e9ecf3;
  --bg-tint: rgba(80,72,229,0.05);
  --border: #d8dde8;
  --border-soft: #e7eaf2;
  --border-strong: #c4cad8;
  --text: #0f172a;
  --text-strong: #020617;
  --text-dim: #475569;
  --text-mute: #94a3b8;
  --primary: #5048e5;
  --primary-hover: #6366f1;
  --primary-soft: rgba(80,72,229,0.10);
  --gradient-primary: linear-gradient(135deg, #5048e5 0%, #7c3aed 100%);
  --green: #16a34a;
  --green-soft: rgba(22,163,74,0.10);
  --red: #dc2626;
  --red-soft: rgba(220,38,38,0.10);
  --amber: #d97706;
  --amber-soft: rgba(217,119,6,0.12);
  --shadow-xs: 0 1px 2px rgba(15,23,42,0.04);
  --shadow-sm: 0 2px 6px rgba(15,23,42,0.06);
  --shadow-md: 0 4px 16px rgba(15,23,42,0.08);
  --shadow-lg: 0 12px 32px rgba(15,23,42,0.10);
  --shadow-glow: 0 0 0 3px rgba(80,72,229,0.20);
  --radius-sm: 6px;
  --radius-md: 10px;
  --radius-lg: 14px;
  --radius-pill: 999px;
  --font-sans: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
"""

_active_vars = THEME_LIGHT_VARS if st.session_state.theme == "light" else THEME_DARK_VARS
st.markdown(f"<style>:root {{{_active_vars}}}</style>", unsafe_allow_html=True)

# --------------------------------------------------------------- CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ===== Theme tokens (runtime-injected from Python) =====
   The :root block with the active theme's variables is emitted just-in-time
   from app.py based on st.session_state.theme. This file only defines the
   non-variable styling; the values come from THEME_DARK_VARS / THEME_LIGHT_VARS. */

/* Apply base surface to the app shell */
.stApp, body { background: var(--bg-base) !important; color: var(--text); }
[data-testid="stAppViewContainer"] { background: var(--bg-base) !important; }
[data-testid="stHeader"] { background: transparent !important; }

/* Smooth theme transitions */
* { transition: background-color .12s ease, border-color .12s ease, color .12s ease; }

/* Global Inter font for text-bearing elements. Targeted selectors only —
   avoid wildcards like [class*="st-"] which would clobber Streamlit's
   Material Icons font and turn chevron icons into "_arrow_right" text. */
html, body, .stApp,
.stMarkdown, .stMarkdown p, .stMarkdown div:not([class*="icon"]):not([class*="Icon"]),
.stMarkdown span, .stMarkdown li, .stMarkdown td, .stMarkdown th,
.stText, .stCaption, .stAlert,
.stButton > button, .stTextInput input, .stNumberInput input,
.stDateInput input, .stTextArea textarea,
[data-testid="stMetric"], [data-testid="stMetricValue"],
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"],
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
.stTabs [data-baseweb="tab"] [data-testid] {
  font-family: var(--font-sans) !important;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

/* Base text rules per the spec */
body, .stApp, .stMarkdown, .stMarkdown p, .stText {
  font-size: 16px;
  font-weight: 400;
  line-height: 24px;
  color: rgb(243, 245, 252);
}

/* Headings get heavier weights but still Inter */
h1, h2, h3, h4, h5, h6 {
  font-family: var(--font-sans) !important;
  color: rgb(243, 245, 252);
  letter-spacing: -0.01em;
}

/* CRITICAL: leave icon fonts alone. Streamlit (and BaseWeb) ships icons as
   font ligatures ("_arrow_right" → ▸). Overriding font-family breaks them. */
[data-baseweb="icon"], [data-baseweb="icon"] *,
[class*="material-icons"], [class*="material-symbols"],
[class*="MaterialIcons"], [class*="MaterialSymbols"],
.material-icons, .material-symbols-rounded, .material-symbols-outlined,
.MuiSvgIcon-root, .stIcon, [class*="iconStyles"],
[role="img"] svg, span[class*="emotion"] svg {
  font-family: "Material Symbols Rounded", "Material Icons",
               "Material Symbols Outlined" !important;
}

/* Keep code, monospace blocks, and intentional terminal-style elements
   on a real monospace font. */
code, pre, kbd, samp,
.brand-glyph, .brand-title, .brand-version, .brand-status, .brand-mode,
.brand-stat-label, .brand-stat-value,
.nb-row, .nb-label, .nb-value,
.stCodeBlock, .stCode {
  font-family: var(--font-mono) !important;
}

/* Keep Streamlit's header (it hosts the sidebar toggle) but make it
   transparent and slim, and hide its non-essential children so we don't
   waste vertical space. */
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 36px !important;
  min-height: 36px !important;
  z-index: 100 !important;
}
header[data-testid="stHeader"] [data-testid="stToolbarActions"],
header[data-testid="stHeader"] .stDeployButton,
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"],
[data-testid="stDecoration"] {
  display: none !important;
}

/* Tight top padding so brand bar sits near the top edge */
.stApp { padding-top: 0 !important; }
.main .block-container, [data-testid="stMain"] .block-container,
.block-container {
  padding-top: 0.6rem !important;
  padding-bottom: 4rem !important;
  max-width: 1400px !important;
}

/* Terminal brand header — theme-aware */
.brand-bar {
  display: flex; align-items: stretch; gap: 0;
  margin-bottom: 18px; padding: 0;
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: var(--radius-md);
  overflow: hidden;
  font-family: var(--font-mono);
  position: relative;
  box-shadow: var(--shadow-xs);
}
.brand-bar::before {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background: repeating-linear-gradient(0deg,
    rgba(99,102,241,0.02) 0px,
    rgba(99,102,241,0.02) 1px,
    transparent 1px,
    transparent 3px);
}
.brand-block {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 18px;
  background: linear-gradient(180deg, rgba(245,158,11,0.12), rgba(245,158,11,0));
  border-right: 1px solid var(--border-soft);
}
.brand-glyph {
  font-family: var(--font-mono); font-weight: 800;
  color: var(--amber); font-size: 1.1rem; letter-spacing: 1px;
  text-shadow: 0 0 12px rgba(245,158,11,0.5);
}
.brand-title {
  font-family: var(--font-mono); font-weight: 700;
  font-size: 0.95rem; letter-spacing: 3px; color: var(--text-strong);
  text-transform: uppercase;
}
.brand-version {
  font-family: var(--font-mono); font-size: 0.62rem;
  color: var(--amber); letter-spacing: 1px; padding: 2px 7px;
  border: 1px solid rgba(245,158,11,0.40); border-radius: var(--radius-sm);
  background: var(--amber-soft); margin-left: 6px; font-weight: 700;
}
.brand-status {
  flex: 1; display: flex; align-items: center; gap: 26px;
  padding: 0 22px;
  font-family: var(--font-mono); font-size: 0.74rem;
  color: var(--text-dim); letter-spacing: 0.4px; text-transform: uppercase;
}
.brand-stat {
  display: flex; flex-direction: column; gap: 3px; line-height: 1;
}
.brand-stat-label { color: var(--text-mute); font-size: 0.62rem; letter-spacing: 1.2px; font-weight: 600; }
.brand-stat-value { color: var(--text-strong); font-weight: 700; font-size: 0.84rem; letter-spacing: 0.6px; }
.brand-stat-value.green { color: var(--green); }
.brand-stat-value.amber { color: var(--amber); }
.brand-stat-value.red { color: var(--red); }
.brand-stat-value.indigo { color: var(--primary); }
.brand-mode {
  display: flex; align-items: center; gap: 8px;
  padding: 0 22px; border-left: 1px solid var(--border-soft);
  font-family: var(--font-mono); font-size: 0.74rem;
  letter-spacing: 1.2px; text-transform: uppercase;
}
.brand-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--green); box-shadow: 0 0 10px var(--green);
  animation: pulse 2s ease-in-out infinite;
}
.brand-dot.dry { background: #f59e0b; box-shadow: 0 0 10px #f59e0b; }
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.6; transform: scale(0.85); }
}

/* KPI cards — sharp, dense, refined */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
.kpi {
  background: var(--bg-card);
  border: 1px solid var(--border-soft);
  border-radius: var(--radius-md);
  padding: 14px 16px;
  box-shadow: var(--shadow-xs);
  transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease;
  position: relative; overflow: hidden;
}
.kpi::after {
  content: ""; position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: var(--gradient-primary); opacity: 0; transition: opacity .15s;
}
.kpi:hover {
  border-color: var(--primary);
  transform: translateY(-1px);
  box-shadow: var(--shadow-md);
}
.kpi:hover::after { opacity: 1; }
.kpi-label {
  font-size: 0.68rem; color: var(--text-dim);
  text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600;
  margin-bottom: 8px;
}
.kpi-value {
  font-size: 1.65rem; font-weight: 700; color: var(--text-strong);
  line-height: 1.05; font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
}
.kpi-sub { font-size: 0.78rem; margin-top: 6px; color: var(--text-mute); }
.kpi-pos { color: var(--green); }
.kpi-neg { color: var(--red); }
.kpi-pill {
  display: inline-block; padding: 3px 10px; border-radius: var(--radius-pill);
  font-size: 0.7rem; font-weight: 600; margin-top: 8px;
  font-variant-numeric: tabular-nums;
}
.kpi-pill.pos { background: var(--green-soft); color: var(--green); }
.kpi-pill.neg { background: var(--red-soft); color: var(--red); }
.kpi-pill.neu { background: var(--primary-soft); color: var(--primary); }

/* Headings */
h1, h2, h3, h4, h5 { color: var(--text-strong); font-weight: 700; letter-spacing: -0.2px; }
h3, h4 { color: var(--text); font-weight: 600; }
.section-h {
  display: flex; align-items: center; gap: 10px;
  font-size: 1.02rem; font-weight: 700; color: var(--text-strong);
  margin: 14px 0 10px; letter-spacing: -0.2px;
}
.section-h::before {
  content: ""; width: 3px; height: 16px; border-radius: 2px;
  background: var(--gradient-primary);
}

/* Tabs — modern segmented control */
.stTabs [data-baseweb="tab-list"] {
  gap: 2px;
  background: var(--bg-card);
  padding: 4px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-soft);
  box-shadow: var(--shadow-xs);
}
.stTabs [data-baseweb="tab"] {
  background: transparent;
  border-radius: 7px;
  padding: 7px 14px;
  color: var(--text-dim);
  font-weight: 500;
  font-size: 0.85rem;
  transition: background .12s ease, color .12s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  background: var(--bg-tint); color: var(--text);
}
.stTabs [aria-selected="true"] {
  background: var(--gradient-primary) !important;
  color: white !important;
  box-shadow: var(--shadow-sm);
}

/* Buttons — sharper, refined */
.stButton > button {
  border-radius: var(--radius-md);
  font-weight: 500; font-size: 0.85rem;
  border: 1px solid var(--border);
  background: var(--bg-card); color: var(--text);
  padding: 7px 14px;
  transition: all .12s ease;
}
.stButton > button:hover {
  border-color: var(--primary);
  background: var(--bg-tint);
  color: var(--text-strong);
}
.stButton > button:focus-visible {
  outline: none; box-shadow: var(--shadow-glow);
}
.stButton > button[kind="primary"] {
  background: var(--gradient-primary) !important;
  border: none !important; color: white !important;
  box-shadow: var(--shadow-sm);
  font-weight: 600;
}
.stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
  box-shadow: var(--shadow-md);
}

/* Form inputs — sharper edges, better focus */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input,
[data-testid="stTextArea"] textarea {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.85rem !important;
  transition: border-color .12s ease, box-shadow .12s ease;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus,
[data-testid="stDateInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
  border-color: var(--primary) !important;
  box-shadow: var(--shadow-glow) !important;
  outline: none !important;
}
[data-testid="stSelectbox"] > div, [data-testid="stMultiSelect"] > div {
  background: var(--bg-card) !important;
  border-color: var(--border) !important;
  border-radius: var(--radius-md) !important;
}

/* Sliders — accent bar */
.stSlider [data-baseweb="slider"] [role="slider"] {
  background: white !important;
  border: 2px solid var(--primary) !important;
  box-shadow: var(--shadow-sm) !important;
}

/* Captions, labels */
[data-testid="stMarkdownContainer"] p, .stCaption { color: var(--text); }
[data-testid="stWidgetLabel"] { color: var(--text-dim) !important; font-weight: 500 !important; }

/* Expanders — sharper */
[data-testid="stExpander"] {
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-md) !important;
  background: var(--bg-card) !important;
  box-shadow: var(--shadow-xs);
}

/* Alerts — refined */
[data-testid="stAlert"] {
  border-radius: var(--radius-md) !important;
  border-width: 1px !important;
  box-shadow: var(--shadow-xs);
}

/* Dividers */
[data-testid="stHorizontalBlock"] hr, hr {
  border-color: var(--border-soft) !important;
}

/* Scrollbars — themed */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb {
  background: var(--border-strong); border-radius: var(--radius-pill);
  border: 2px solid var(--bg-base);
}
::-webkit-scrollbar-thumb:hover { background: var(--primary); }

/* Sidebar — account & broker info panel (config moved to Setup tab) */
[data-testid="stSidebar"] {
  background: var(--bg-card);
  border-right: 1px solid var(--border-soft);
}

/* Account/broker info panel styling */
.acct-panel {
  padding: 0;
}
.acct-section {
  margin-bottom: 16px;
}
.acct-label {
  font-size: 0.66rem;
  letter-spacing: 1.2px;
  text-transform: uppercase;
  color: var(--text-mute);
  margin-bottom: 6px;
  font-weight: 700;
}
.acct-row {
  display: flex; justify-content: space-between; align-items: center;
  padding: 5px 0;
  border-bottom: 1px solid rgba(99,102,241,0.06);
  font-size: 0.82rem;
}
.acct-row:last-child { border-bottom: none; }
.acct-row .k { color: var(--text-mute); }
.acct-row .v { color: var(--text-strong); font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.acct-row .v.green { color: #22c55e; }
.acct-row .v.amber { color: #f59e0b; }
.acct-row .v.red { color: #ef4444; }
.acct-dot {
  display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  margin-right: 5px; vertical-align: middle;
}
.acct-dot.green { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
.acct-dot.amber { background: #f59e0b; box-shadow: 0 0 6px #f59e0b; }
.acct-dot.red { background: #ef4444; box-shadow: 0 0 6px #ef4444; }

/* ===== AI right panel — fixed-position chat dock ===== */
/* Streamlit's st.container(key="ai_panel") gets class "st-key-ai_panel".
   We pin it to the right side and reserve room on the body so it doesn't
   overlap content. */
.st-key-ai_panel {
  position: fixed !important;
  top: 0; right: 0; bottom: 0;
  width: 420px;
  background: linear-gradient(180deg, rgba(20,22,38,0.98) 0%, rgba(13,15,28,0.98) 100%);
  border-left: 1px solid rgba(99,102,241,0.25);
  box-shadow: -8px 0 24px rgba(0,0,0,0.4);
  z-index: 1000;
  overflow-y: auto;
  padding: 12px 16px 100px 16px !important;
}
/* Push main content left so the panel doesn't overlap */
body.ai-open [data-testid="stAppViewContainer"] > .main {
  margin-right: 420px;
}
.ai-msg-user {
  background: rgba(99,102,241,0.10);
  border: 1px solid rgba(99,102,241,0.22);
  border-radius: 10px; padding: 8px 12px; margin: 6px 0;
  font-size: 0.85rem; color: var(--text-strong);
}
.ai-msg-assistant {
  background: rgba(34,197,94,0.06);
  border: 1px solid rgba(34,197,94,0.16);
  border-radius: 10px; padding: 8px 12px; margin: 6px 0;
  font-size: 0.85rem; color: var(--text);
}
.ai-panel-title {
  font-size: 1.0rem; font-weight: 800;
  background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
}
.ai-panel-sub {
  font-size: 0.68rem; color: var(--text-mute);
  letter-spacing: 1px; text-transform: uppercase; margin-bottom: 8px;
}
.ai-suggestion-chip {
  display: inline-block;
  background: rgba(99,102,241,0.08);
  border: 1px solid rgba(99,102,241,0.22);
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 0.72rem;
  margin: 2px 4px 2px 0;
  color: #a5b4fc;
}

/* (AI toggle button now lives in the left sidebar — no floating CSS needed) */
[data-testid="stSidebar"] h2 {
  font-size: 0.74rem; color: var(--text-mute);
  text-transform: uppercase; letter-spacing: 0.8px;
  margin-top: 0.25rem;
}
[data-testid="stSidebar"] h2:first-of-type {
  margin-top: 0 !important;
}

/* Tighten sidebar top so the first section sits right under the collapse button */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
[data-testid="stSidebar"] > div:first-child > div:first-child,
section[data-testid="stSidebar"] > div:first-child {
  padding-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]:first-child {
  margin-top: 0 !important;
  padding-top: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]
  [data-testid="stMarkdownContainer"]:first-child {
  margin-top: 0 !important;
}
[data-testid="stSidebarHeader"] {
  padding: 4px 8px !important;
  min-height: 0 !important;
  height: 38px !important;
  max-height: 38px !important;
}

/* Visible, branded sidebar collapse button (when sidebar is open) */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] button,
button[data-testid="baseButton-headerNoPadding"],
[data-testid="stSidebar"] [kind="headerNoPadding"] {
  background: linear-gradient(135deg, rgba(99,102,241,0.18) 0%, rgba(139,92,246,0.10) 100%) !important;
  border: 1px solid rgba(99,102,241,0.45) !important;
  border-radius: 8px !important;
  width: 30px !important;
  height: 30px !important;
  min-width: 30px !important;
  padding: 0 !important;
  transition: all .15s !important;
}
[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stSidebarCollapsedControl"] button:hover {
  background: linear-gradient(135deg, rgba(99,102,241,0.40) 0%, rgba(139,92,246,0.25) 100%) !important;
  border-color: #6366f1 !important;
  box-shadow: 0 0 12px rgba(99,102,241,0.4) !important;
}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
  fill: #a5b4fc !important;
  color: #a5b4fc !important;
  width: 18px !important;
  height: 18px !important;
}

/* Floating "open sidebar" button when sidebar is collapsed. Streamlit
   versions name this differently — cover all known variants. */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
button[kind="headerNoPadding"][title="Show sidebar"] {
  position: fixed !important;
  top: 14px !important; left: 14px !important;
  background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
  border: none !important;
  border-radius: 9px !important;
  width: 40px !important;
  height: 40px !important;
  box-shadow: 0 4px 14px rgba(99,102,241,0.45) !important;
  z-index: 9999 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  visibility: visible !important;
  opacity: 1 !important;
  cursor: pointer !important;
}
[data-testid="collapsedControl"]:hover,
[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stExpandSidebarButton"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 20px rgba(99,102,241,0.6) !important;
}
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg {
  fill: white !important;
  color: white !important;
  width: 22px !important;
  height: 22px !important;
}

/* Safety net: never let the sidebar element itself be display:none. */
[data-testid="stSidebar"][aria-expanded="false"],
[data-testid="stSidebar"][aria-expanded="true"] {
  visibility: visible !important;
}

/* Inputs */
[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stDateInput input {
  background: var(--bg-card-2) !important; border: 1px solid var(--border-soft) !important;
  border-radius: 8px !important;
}

/* Metric (st.metric) tweaks — sharper, theme-aware */
[data-testid="stMetric"] {
  background: var(--bg-card);
  padding: 14px 16px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border-soft);
  box-shadow: var(--shadow-xs);
  transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stMetric"]:hover {
  border-color: var(--border-strong);
  box-shadow: var(--shadow-sm);
}
[data-testid="stMetricLabel"] {
  color: var(--text-dim) !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.4px !important;
  text-transform: uppercase !important;
}
[data-testid="stMetricValue"] {
  color: var(--text-strong) !important;
  font-variant-numeric: tabular-nums !important;
  letter-spacing: -0.4px !important;
}

/* Tables — sharper */
.stDataFrame, [data-testid="stDataFrame"] {
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid var(--border-soft);
  box-shadow: var(--shadow-xs);
}

/* Code blocks */
.stCode, pre, code {
  background: var(--bg-card-2) !important;
  border: 1px solid var(--border-soft) !important;
  border-radius: var(--radius-sm) !important;
  color: var(--text) !important;
  font-family: var(--font-mono) !important;
}

/* Chat input — round, focus-glowing */
[data-testid="stChatInput"] textarea {
  background: var(--bg-card) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-md) !important;
  color: var(--text) !important;
}
[data-testid="stChatInput"] textarea:focus {
  border-color: var(--primary) !important;
  box-shadow: var(--shadow-glow) !important;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------- helpers
@st.cache_resource
def cached_client():
    return get_client()


@st.cache_data(show_spinner="Fetching candles from Groww...")
def cached_candles(symbol: str, exchange: str, start: datetime, end: datetime, interval: int) -> pd.DataFrame:
    g = cached_client()
    try:
        return fetch_candles(g, symbol, start, end, interval, exchange)
    except Exception as e:
        # Groww's exceptions are class-based with no message. Translate the
        # exception type into something actionable for the UI to display.
        cls_name = type(e).__name__
        msg = str(e) or "(no message)"
        hints = {
            "GrowwAPIAuthenticationException":
                "401 Unauthorized — your access token has expired. "
                "Regenerate it in Groww → Trade API and update GROWW_ACCESS_TOKEN in .env, "
                "then restart Streamlit.",
            "GrowwAPIBadRequestException":
                "400 Bad Request — likely an unsupported symbol/exchange/segment combo "
                f"(symbol={symbol!r}, exchange={exchange!r}, interval={interval}m).",
            "GrowwAPIAuthorisationException":
                "403 Forbidden — your account doesn't have access to this instrument.",
            "GrowwAPINotFoundException":
                f"404 Not Found — symbol {symbol!r} doesn't exist on {exchange}.",
            "GrowwAPIRateLimitException":
                "429 Rate Limit — too many requests. Wait 30-60s and try again.",
            "GrowwAPITimeoutException":
                "504 Timeout — Groww server slow. Retry shortly.",
        }
        hint = hints.get(cls_name, f"{cls_name}: {msg}")
        # Re-raise as a plain RuntimeError so st.cache_data won't poison the cache
        # with the original opaque exception. Caller catches and shows hint.
        raise RuntimeError(hint) from e


def fmt_money(x: float) -> str:
    if not np.isfinite(x):
        return "—"
    sign = "-" if x < 0 else ""
    return f"{sign}Rs. {abs(x):,.0f}"


def fmt_signed(x: float, suffix: str = "") -> str:
    if not np.isfinite(x):
        return "—"
    s = "+" if x >= 0 else "-"
    return f"{s}{abs(x):,.2f}{suffix}"


def kpi_card(label: str, value: str, sub: str = "", tone: str = "neu") -> str:
    pill = f'<span class="kpi-pill {tone}">{sub}</span>' if sub else ""
    return f"""
    <div class="kpi">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      {pill}
    </div>
    """


# --------------------------------------------------------------- brand bar
mode_label = "DRY RUN" if cfg.dry_run else "LIVE"
mode_class = "dry" if cfg.dry_run else ""
_now = datetime.now()
_session_token = _now.strftime("%Y%m%d-%H%M")
# Market open if weekday and 09:15-15:30 IST
_is_weekday = _now.weekday() < 5
_market_open = _is_weekday and (9, 15) <= (_now.hour, _now.minute) <= (15, 30)
_mkt_status = "OPEN" if _market_open else ("WEEKEND" if not _is_weekday else "CLOSED")
_mkt_class = "green" if _market_open else "amber"

st.markdown(f"""
<div class="brand-bar">
  <div class="brand-block">
    <span class="brand-glyph">▮▶</span>
    <div>
      <span class="brand-title">THE TERMINAL</span>
      <span class="brand-version">v0.4</span>
    </div>
  </div>
  <div class="brand-status">
    <div class="brand-stat">
      <span class="brand-stat-label">SESSION</span>
      <span class="brand-stat-value">{_session_token}</span>
    </div>
    <div class="brand-stat">
      <span class="brand-stat-label">MARKET</span>
      <span class="brand-stat-value {_mkt_class}">{_mkt_status}</span>
    </div>
    <div class="brand-stat">
      <span class="brand-stat-label">CAPITAL</span>
      <span class="brand-stat-value indigo">RS {cfg.capital:,.0f}</span>
    </div>
    <div class="brand-stat">
      <span class="brand-stat-label">DAILY CAP</span>
      <span class="brand-stat-value red">-RS {cfg.max_daily_loss:,.0f}</span>
    </div>
    <div class="brand-stat">
      <span class="brand-stat-label">BROKER</span>
      <span class="brand-stat-value">GROWW</span>
    </div>
  </div>
  <div class="brand-mode">
    <span class="brand-dot {mode_class}"></span>
    <span style="color:{'#f59e0b' if cfg.dry_run else '#22c55e'}; font-weight:700;">{mode_label}</span>
  </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------- left sidebar: account & broker panel
with st.sidebar:
    # Theme toggle row at the top
    th_l, th_r = st.columns([1, 1])
    if th_l.button(
        "Dark" + (" ●" if st.session_state.theme == "dark" else ""),
        key="theme_dark", use_container_width=True,
        type="primary" if st.session_state.theme == "dark" else "secondary",
    ):
        st.session_state.theme = "dark"
        st.rerun()
    if th_r.button(
        "Light" + (" ●" if st.session_state.theme == "light" else ""),
        key="theme_light", use_container_width=True,
        type="primary" if st.session_state.theme == "light" else "secondary",
    ):
        st.session_state.theme = "light"
        st.rerun()
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # Determine auth state without making any live API calls
    if cfg.access_token:
        auth_method = "Access Token"
        auth_dot = "green"
        auth_status = "Ready"
    elif cfg.api_key and cfg.totp_secret:
        auth_method = "API Key + TOTP"
        auth_dot = "green"
        auth_status = "Ready"
    elif cfg.api_key and cfg.api_secret:
        auth_method = "API Key + Secret"
        auth_dot = "amber"
        auth_status = "Daily approval needed"
    else:
        auth_method = "Not configured"
        auth_dot = "red"
        auth_status = "Set creds in .env"

    mode_dot = "amber" if cfg.dry_run else "green"
    mode_text = "DRY RUN" if cfg.dry_run else "LIVE"
    mode_color_class = "amber" if cfg.dry_run else "green"

    st.markdown(f"""
<div class="acct-panel">

  <div class="acct-section">
    <div class="acct-label">Account</div>
    <div class="acct-row"><span class="k">Mode</span>
      <span class="v {mode_color_class}"><span class="acct-dot {mode_dot}"></span>{mode_text}</span></div>
    <div class="acct-row"><span class="k">Capital</span>
      <span class="v">Rs.{cfg.capital:,.0f}</span></div>
    <div class="acct-row"><span class="k">Daily loss cap</span>
      <span class="v red">-Rs.{cfg.max_daily_loss:,.0f}</span></div>
    <div class="acct-row"><span class="k">Max positions</span>
      <span class="v">{cfg.max_concurrent_positions}</span></div>
  </div>

  <div class="acct-section">
    <div class="acct-label">Broker</div>
    <div class="acct-row"><span class="k">Provider</span>
      <span class="v">Groww</span></div>
    <div class="acct-row"><span class="k">Auth method</span>
      <span class="v">{auth_method}</span></div>
    <div class="acct-row"><span class="k">Status</span>
      <span class="v {auth_dot}"><span class="acct-dot {auth_dot}"></span>{auth_status}</span></div>
    <div class="acct-row"><span class="k">Exchange</span>
      <span class="v">{cfg.exchange}</span></div>
    <div class="acct-row"><span class="k">Timeframe</span>
      <span class="v">{cfg.timeframe_min}m bars</span></div>
  </div>

  <div class="acct-section">
    <div class="acct-label">Defaults</div>
    <div class="acct-row"><span class="k">Underlying</span>
      <span class="v">{cfg.underlying}</span></div>
    <div class="acct-row"><span class="k">EMA fast / slow</span>
      <span class="v">{cfg.ema_fast} / {cfg.ema_slow}</span></div>
    <div class="acct-row"><span class="k">Premium SL</span>
      <span class="v">{cfg.premium_sl_pct:.0f}%</span></div>
    <div class="acct-row"><span class="k">Trail target</span>
      <span class="v">{cfg.trail_target_pct:.0f}%</span></div>
  </div>

</div>
""", unsafe_allow_html=True)

    if not cfg.dry_run:
        st.warning("LIVE mode — orders will be placed on the broker.", icon=":material/warning:")
    else:
        st.caption("Edit .env to change credentials or switch to LIVE mode.")


# ============================ MAIN + AI COLUMNS ============================
# Marker so the splitter JS can find the exact horizontal block to enhance.
# (Anchor is a 0-height div whose closest stVerticalBlock parent contains our columns.)
st.markdown('<div id="split-pane-anchor" style="height:0;width:0;overflow:hidden"></div>',
            unsafe_allow_html=True)
main_col, ai_col = st.columns([3.6, 1.4], gap="medium")

with main_col:
    # --------------------------------------------------------------- tabs
    tab_setup, tab_builder, tab_overview, tab_chart, tab_trades, tab_optimize, tab_compare, tab_options, tab_leaderboard, tab_deploy = st.tabs([
        "Setup", "Builder", "Backtest", "Chart", "Trades", "Robustness", "Compare", "Options Chain", "History", "Deploy"
    ])

    # --------------------------------------------------------------- setup tab (was sidebar)
    with tab_setup:
        # ============================ 1. ASSET ============================
        st.markdown("## 1 · Asset")
        preset_labels = list(presets.by_label().keys())
        preset_choice = st.selectbox(
            "Quick preset",
            options=preset_labels,
            index=preset_labels.index("Index Options · NIFTY (NSE)") if "Index Options · NIFTY (NSE)" in preset_labels else 0,
            help="Auto-fills symbol, asset class, lot size, and strike step.",
        )
        chosen_preset = presets.by_label()[preset_choice]

        asset_class = st.radio(
            "Asset class",
            options=["options", "equity"],
            index=0 if (chosen_preset is None or chosen_preset.asset_class == "options") else 1,
            horizontal=True,
            format_func=lambda x: "Options (BS)" if x == "options" else "Equity Cash",
            help="Options: synthetic Black-Scholes on ATM CE/PE. Equity: direct stock buy/sell.",
        )

        default_symbol = chosen_preset.symbol if chosen_preset else cfg.underlying
        default_exch = chosen_preset.exchange if chosen_preset else cfg.exchange
        sym_c1, sym_c2 = st.columns([2, 1])
        symbol = sym_c1.text_input("Symbol", value=default_symbol)
        exchange = sym_c2.selectbox("Exch", ["NSE", "BSE", "MCX"],
                                     index=["NSE", "BSE", "MCX"].index(default_exch))

        today = date.today()
        default_start = today - timedelta(days=60)
        dc1, dc2, dc3 = st.columns([1.2, 1.2, 0.8])
        start_d = dc1.date_input("From", value=default_start, max_value=today)
        end_d = dc2.date_input("To", value=today, max_value=today)
        interval = dc3.selectbox("Bar (m)", [1, 5, 10, 60, 240, 1440], index=1)

        st.divider()

        # ============================ 2. STRATEGY ============================
        st.markdown("## 2 · Strategy")
        strategies_picked = st.multiselect(
            "Active strategies (1+)",
            options=list_strategies(),
            default=["ema_cross"],
            help="Pick multiple to compare them side-by-side.",
        )

        if strategies_picked:
            for s in strategies_picked:
                title, hint = STRATEGY_INFO.get(s, (s, ""))
                st.caption(f"**{s}** — {title}")
                if hint:
                    st.caption(f"<span style='color:#64748b'>{hint}</span>", unsafe_allow_html=True)

        # Initialize all params with sensible defaults so build_params() always has values.
        # Per-strategy panels below override only the relevant ones.
        params_ui = {
            "ema_fast": cfg.ema_fast, "ema_slow": cfg.ema_slow,
            "st_period": 10, "st_multiplier": 3.0,
            "rsi_period": 14, "rsi_oversold": 30, "rsi_overbought": 70,
            "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
            "bb_window": 20, "bb_std": 2.0,
            "inner_kind": "ema_cross", "target_delta": 0.45,
            "max_iv_rank": 80, "min_pcr": 0.5, "max_pcr": 1.8,
            "donch_period": 20, "vwap_slope_window": 5, "vwap_band_pct": 0.10,
            "orb_range_min": 15,
            "adx_period": 14, "adx_min": 0.0,
            "vol_filter_enabled": False, "vol_min_pct": 0.0, "vol_max_pct": 90.0,
            "vol_lookback": 200, "vol_use_garch": False,
            "regime_filter_enabled": False, "regime_n_states": 4, "allowed_regimes": (),
        }

        # ---- Per-strategy parameter panels (only shown for picked strategies) ----
        if "ema_cross" in strategies_picked:
            with st.expander("Tune · ema_cross", expanded=True):
                params_ui["ema_fast"] = st.slider("EMA fast", 3, 50, cfg.ema_fast, key="p_emaf")
                params_ui["ema_slow"] = st.slider("EMA slow", 5, 200, cfg.ema_slow, key="p_emas")

        if "supertrend" in strategies_picked:
            with st.expander("Tune · supertrend", expanded=True):
                params_ui["st_period"] = st.slider("ATR period", 5, 50, 10, key="p_stp")
                params_ui["st_multiplier"] = st.slider("ATR multiplier", 1.0, 6.0, 3.0, 0.5, key="p_stm")

        if "rsi_meanrev" in strategies_picked:
            with st.expander("Tune · rsi_meanrev", expanded=True):
                params_ui["rsi_period"] = st.slider("RSI period", 5, 50, 14, key="p_rsip")
                rc1, rc2 = st.columns(2)
                params_ui["rsi_oversold"] = rc1.slider("Oversold", 10, 40, 30, key="p_rsio")
                params_ui["rsi_overbought"] = rc2.slider("Overbought", 60, 90, 70, key="p_rsib")

        if "macd_cross" in strategies_picked:
            with st.expander("Tune · macd_cross", expanded=True):
                mc1, mc2 = st.columns(2)
                params_ui["macd_fast"] = mc1.slider("Fast", 5, 30, 12, key="p_macdf")
                params_ui["macd_slow"] = mc2.slider("Slow", 15, 60, 26, key="p_macds")
                params_ui["macd_signal"] = st.slider("Signal", 5, 20, 9, key="p_macdsig")

        if "bollinger_breakout" in strategies_picked:
            with st.expander("Tune · bollinger_breakout", expanded=True):
                params_ui["bb_window"] = st.slider("Window", 10, 60, 20, key="p_bbw")
                params_ui["bb_std"] = st.slider("Std deviations", 1.0, 4.0, 2.0, 0.5, key="p_bbs")

        if "donchian_breakout" in strategies_picked:
            with st.expander("Tune · donchian_breakout", expanded=True):
                params_ui["donch_period"] = st.slider("Lookback bars", 5, 60, 20, key="p_dp",
                                                        help="Breakout = close > N-bar prior high")

        if "vwap_pullback" in strategies_picked:
            with st.expander("Tune · vwap_pullback", expanded=True):
                params_ui["vwap_slope_window"] = st.slider("Slope window (bars)", 2, 30, 5, key="p_vwapw")
                params_ui["vwap_band_pct"] = st.slider("Touch tolerance %", 0.02, 0.50, 0.10, 0.02, key="p_vwapb",
                                                         help="How close to VWAP counts as a 'touch'")

        if "orb" in strategies_picked:
            with st.expander("Tune · orb", expanded=True):
                params_ui["orb_range_min"] = st.slider("Range minutes (post-open)", 5, 60, 15, 5, key="p_orb",
                                                         help="First N minutes set the breakout range")

        if "chart_option" in strategies_picked:
            with st.expander("Tune · chart_option", expanded=True):
                params_ui["inner_kind"] = st.selectbox(
                    "Inner chart strategy",
                    ["ema_cross", "supertrend", "rsi_meanrev", "macd_cross", "bollinger_breakout",
                     "donchian_breakout", "vwap_pullback", "orb"], index=0, key="p_co_inner")
                params_ui["target_delta"] = st.slider("Target delta", 0.20, 0.70, 0.45, 0.05, key="p_co_d",
                                                        help="0.30 = OTM (more leverage). 0.50 = ATM. 0.65 = ITM (safer).")
                with st.expander("Live-only filters (IV, PCR)", expanded=False):
                    params_ui["max_iv_rank"] = st.slider("Max IV rank %", 0, 100, 80, key="p_co_iv")
                    pc1, pc2 = st.columns(2)
                    params_ui["min_pcr"] = pc1.slider("PCR min", 0.0, 2.0, 0.5, 0.1, key="p_co_pmin")
                    params_ui["max_pcr"] = pc2.slider("PCR max", 0.5, 3.0, 1.8, 0.1, key="p_co_pmax")

        # ---- Custom plugin strategies — render their declared params ----
        plugin_param_values: dict[str, dict] = {}
        for s_name in strategies_picked:
            if s_name in PLUGIN_PARAMS:
                with st.expander(f"Tune · {s_name}", expanded=True):
                    st.caption(f"<span style='color:#64748b; font-size:0.78rem;'>"
                               f"Plugin-declared parameters</span>", unsafe_allow_html=True)
                    plugin_param_values[s_name] = _render_plugin_params(s_name)

        st.divider()

        # ============================ 3. UNIVERSAL FILTERS ============================
        st.markdown("## 3 · Filters")
        st.caption("Apply on top of any strategy to skip low-quality entries.")

        with st.expander("ADX trend strength", expanded=False):
            params_ui["adx_min"] = float(st.slider(
                "ADX gate (0 = disabled)", 0, 50, 0,
                help=">25 = strong trend. Skips entries when trend is too weak. Big upgrade to EMA/MACD strategies.",
                key="f_adx_min",
            ))
            params_ui["adx_period"] = int(st.slider("ADX period", 5, 30, 14, key="f_adx_p"))

        with st.expander("Time of day", expanded=False):
            time_filter_enabled = st.checkbox("Skip noisy windows", value=False, key="f_time_on",
                                               help="Skip new entries during open noise, lunch, and pre-close.")
            tc1, tc2 = st.columns(2)
            skip_first = tc1.slider("Skip first (min)", 0, 60, 15, 5, key="f_skip_first")
            skip_last = tc2.slider("Skip last (min)", 0, 60, 30, 5, key="f_skip_last")
            lc1, lc2 = st.columns(2)
            lunch_start = lc1.text_input("Lunch from", value="12:00", key="f_lunch_s")
            lunch_end = lc2.text_input("Lunch to", value="13:00", key="f_lunch_e")

        with st.expander("Volatility (GARCH or realized)", expanded=False):
            vol_filter_on = st.checkbox("Enable vol filter", value=False, key="f_vol_on",
                                         help="Skip when forecast vol percentile is outside band. Avoids IV-crush.")
            vol_use_garch = st.checkbox("Use GARCH(1,1) (slower)", value=False, key="f_vol_garch",
                                         help="Off = rolling realized vol (faster).")
            vol_band = st.slider("Vol percentile band (skip outside)", 0, 100, (0, 90), key="f_vol_band")
            vol_lookback = st.slider("Lookback (bars)", 50, 500, 200, 50, key="f_vol_lb")
            params_ui["vol_min_pct"] = float(vol_band[0])
            params_ui["vol_max_pct"] = float(vol_band[1])
            params_ui["vol_lookback"] = int(vol_lookback)
            params_ui["vol_use_garch"] = bool(vol_use_garch)
            params_ui["vol_filter_enabled"] = bool(vol_filter_on)

        with st.expander("Market regime (HMM)", expanded=False):
            regime_on = st.checkbox("Enable regime filter", value=False, key="f_reg_on",
                                     help="HMM classifies bars into bull/bear/chop/stress regimes. Only trade in allowed ones.")
            regime_n = st.selectbox("HMM states", [3, 4, 5], index=1, key="f_reg_n")
            allowed = st.multiselect(
                "Allowed regimes",
                ["bull_trend", "bear_trend", "chop", "stress"],
                default=["bull_trend", "bear_trend"],
                key="f_reg_allow",
                help="Trend strategies → bull/bear. Mean-rev → chop. Skip stress.",
            )
            params_ui["regime_filter_enabled"] = bool(regime_on)
            params_ui["regime_n_states"] = int(regime_n)
            params_ui["allowed_regimes"] = tuple(allowed)

        st.divider()

        # ============================ 4. RISK & SIZING ============================
        st.markdown("## 4 · Risk & Sizing")
        rc1, rc2 = st.columns(2)
        capital = rc1.number_input("Capital (Rs.)", 10_000, 50_000_000, int(cfg.capital), step=10_000)
        daily_loss_cap = rc2.number_input("Daily loss cap", 500, 1_000_000, int(cfg.max_daily_loss), step=500)

        default_lot = chosen_preset.lot_size if chosen_preset else 75
        default_step = chosen_preset.strike_step if (chosen_preset and chosen_preset.strike_step > 0) else 50.0
        sc1, sc2 = st.columns(2)
        lot_size = sc1.number_input(
            "Lot size" if asset_class == "options" else "Shares per trade",
            1, 100_000, int(default_lot),
        )
        if asset_class == "options":
            strike_step = sc2.number_input("Strike step", 1.0, 500.0, float(default_step), step=5.0)
        else:
            sc2.markdown('<div style="font-size:0.78rem;color:#64748b;margin-top:30px;">No strikes (equity)</div>', unsafe_allow_html=True)
            strike_step = 1.0

        sl_pct = st.slider("Premium / Stock SL %", 5.0, 80.0, cfg.premium_sl_pct, 1.0,
                            help="Stop-loss as % of entry price. Tighter = more whipsaws; looser = bigger losses.")
        risk_per_trade_pct = st.slider("Risk per trade % of capital", 0.25, 5.0, 1.0, 0.25,
                            help="Each trade's planned loss (entry × qty × SL%) is capped at this fraction of capital. "
                                 "1% on Rs.1L = Rs.1,000 max planned loss/trade. Gap risk can still exceed this.")
        max_position_pct = st.slider("Max position % of capital", 5.0, 100.0, 25.0, 5.0,
                            help="Hard ceiling on notional (entry × qty) per position. Stops a tight SL from "
                                 "inflating size when a single bar can blow through the SL. 25% = at most a "
                                 "quarter of the account in any one trade.")

        with st.expander("Trailing stop", expanded=False):
            trail_enabled = st.checkbox("Enable trailing stop", value=False, key="r_trail_on",
                                         help="Once a trade is sufficiently in profit, SL trails the peak (locks in gains).")
            trail_activate = st.slider("Activate at gain %", 5, 100, 25, 5, key="r_trail_a")
            trail_distance = st.slider("Trail distance %", 5, 60, 20, 5, key="r_trail_d")

        st.divider()

        # ============================ 5. COSTS & MODELING ============================
        st.markdown("## 5 · Costs")
        cc1, cc2 = st.columns(2)
        slippage = cc1.slider("Slippage % each side", 0.0, 5.0, 0.5, 0.1, key="c_slip",
                               help="Realistic ranges: 0.05% liquid stocks, 0.5% NIFTY weeklies, 1%+ illiquid OTM.")
        cost_per_lot = cc2.number_input("Cost / lot (round-trip)", 0.0, 1000.0, 60.0, step=5.0, key="c_cpl",
                                          help="Brokerage + STT + GST estimate per round-trip.")
        if asset_class == "options":
            iv = st.slider("Implied vol (BS pricing)", 0.05, 0.60, 0.15, 0.01, key="c_iv",
                            help="Used to synthetically price options in backtest. Real markets vary by strike.")
        else:
            iv = 0.15  # unused for equity

        # --------- Run row at the bottom of Setup tab ---------
        st.divider()
        ctrl_l, ctrl_r = st.columns([4, 1])
        with ctrl_l:
            st.caption(f"**{symbol}** · {exchange} · {interval}m bars · {start_d.strftime('%d %b')} → {end_d.strftime('%d %b %Y')}")
        with ctrl_r:
            run_clicked = st.button("Run backtest", type="primary", use_container_width=True)


    def build_params(strategy_kind: str) -> StrategyParams:
        return StrategyParams(
            kind=strategy_kind,
            ema_fast=params_ui["ema_fast"], ema_slow=params_ui["ema_slow"],
            st_period=params_ui["st_period"], st_multiplier=params_ui["st_multiplier"],
            rsi_period=params_ui["rsi_period"],
            rsi_oversold=params_ui["rsi_oversold"], rsi_overbought=params_ui["rsi_overbought"],
            macd_fast=params_ui["macd_fast"], macd_slow=params_ui["macd_slow"], macd_signal=params_ui["macd_signal"],
            bb_window=params_ui["bb_window"], bb_std=params_ui["bb_std"],
            inner_kind=params_ui["inner_kind"], target_delta=params_ui["target_delta"],
            max_iv_rank=params_ui["max_iv_rank"], min_pcr=params_ui["min_pcr"], max_pcr=params_ui["max_pcr"],
            orb_range_min=params_ui["orb_range_min"],
            adx_period=params_ui["adx_period"], adx_min=float(params_ui["adx_min"]),
            donch_period=params_ui["donch_period"],
            vwap_slope_window=params_ui["vwap_slope_window"],
            vwap_band_pct=float(params_ui["vwap_band_pct"]),
            vol_filter_enabled=params_ui.get("vol_filter_enabled", False),
            vol_min_pct=params_ui.get("vol_min_pct", 0.0),
            vol_max_pct=params_ui.get("vol_max_pct", 90.0),
            vol_lookback=params_ui.get("vol_lookback", 200),
            vol_use_garch=params_ui.get("vol_use_garch", False),
            regime_filter_enabled=params_ui.get("regime_filter_enabled", False),
            allowed_regimes=params_ui.get("allowed_regimes", ()),
            regime_n_states=params_ui.get("regime_n_states", 4),
            custom_params=plugin_param_values.get(strategy_kind, {}),
        )


    def build_bt_cfg() -> BacktestConfig:
        return BacktestConfig(
            asset_class=str(asset_class),
            capital=float(capital), daily_loss_cap=float(daily_loss_cap),
            lot_size=int(lot_size), strike_step=float(strike_step), iv=float(iv),
            slippage_pct=float(slippage), cost_per_lot=float(cost_per_lot),
            premium_sl_pct=float(sl_pct),
            risk_per_trade_pct=float(risk_per_trade_pct),
            max_position_pct=float(max_position_pct),
            trail_enabled=bool(trail_enabled),
            trail_activate_pct=float(trail_activate),
            trail_distance_pct=float(trail_distance),
            time_filter_enabled=bool(time_filter_enabled),
            skip_first_min=int(skip_first), skip_last_min=int(skip_last),
            skip_lunch_start=str(lunch_start), skip_lunch_end=str(lunch_end),
        )


    if run_clicked or st.session_state.get("first_run") is None:
        if not strategies_picked:
            st.warning("Pick at least one strategy in the Setup tab.")
            st.stop()

        try:
            df = cached_candles(symbol, exchange,
                                datetime.combine(start_d, datetime.min.time()),
                                datetime.combine(end_d, datetime.min.time()), interval)
        except RuntimeError as e:
            st.error(f"**Groww data fetch failed**\n\n{e}", icon=":material/error:")
            # Clear the cache so a retry actually retries (cached_data caches errors otherwise)
            cached_candles.clear()
            st.stop()
        if df.empty:
            st.error("No candles returned. Check date range / symbol / interval.")
            st.stop()

        st.session_state["df"] = df
        st.session_state["first_run"] = True
        runs = {}
        for kind in strategies_picked:
            params = build_params(kind)
            bt_cfg_obj = build_bt_cfg()
            result = run_backtest(df, params, bt_cfg_obj)
            stats = compute_stats(result.summary, result.equity_curve, result.daily_pnl, capital)
            runs[kind] = (result, stats)
            # Auto-save to leaderboard if the run produced trades
            if stats.trades > 0:
                try:
                    lb.save_run(
                        symbol=symbol, exchange=exchange, interval=int(interval),
                        strategy=kind, date_from=str(start_d), date_to=str(end_d),
                        stats=stats, params=params, bt_config=bt_cfg_obj,
                    )
                except Exception as e:
                    logging.warning("leaderboard save failed: %s", e)
        st.session_state["runs"] = runs

    runs = st.session_state.get("runs", {})
    df = st.session_state.get("df", pd.DataFrame())

    def render_hero_kpis():
        """KPI grid + 'More metrics' expander. Renders only when there are runs."""
        if not runs or not strategies_picked:
            return
        primary = strategies_picked[0]
        if primary not in runs:
            return
        _, s = runs[primary]
        pnl_tone = "pos" if s.net_pnl >= 0 else "neg"
        dd_tone = "neg" if s.max_drawdown < 0 else "neu"
        win_tone = "pos" if s.win_rate >= 50 else "neg"

        pnl_value_class = "kpi-pos" if s.net_pnl >= 0 else "kpi-neg"
        sharpe_value_class = "kpi-pos" if s.sharpe > 0 else "kpi-neg"

        st.markdown(f"""
        <div class="kpi-grid">
          <div class="kpi">
            <div class="kpi-label">Net P&L</div>
            <div class="kpi-value {pnl_value_class}">{fmt_money(s.net_pnl)}</div>
            <span class="kpi-pill {pnl_tone}">{s.return_on_capital_pct:+.2f}% · CAGR {s.cagr:+.1f}%</span>
          </div>
          <div class="kpi">
            <div class="kpi-label">Win Rate</div>
            <div class="kpi-value">{s.win_rate:.1f}%</div>
            <span class="kpi-pill {win_tone}">{s.wins}W / {s.losses}L · streak {s.longest_winning_streak}/{s.longest_losing_streak}</span>
          </div>
          <div class="kpi">
            <div class="kpi-label">Sharpe / Sortino</div>
            <div class="kpi-value {sharpe_value_class}">{s.sharpe:.2f} / {s.sortino:.2f}</div>
            <span class="kpi-pill neu">PF {s.profit_factor:.2f} · Calmar {s.calmar:.2f}</span>
          </div>
          <div class="kpi">
            <div class="kpi-label">Max Drawdown</div>
            <div class="kpi-value kpi-neg">{fmt_money(s.max_drawdown)}</div>
            <span class="kpi-pill {dd_tone}">{s.max_drawdown_pct:.1f}% of capital · recov {s.recovery_factor:.2f}x</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("More metrics", expanded=False):
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Omega", f"{s.omega:.2f}" if np.isfinite(s.omega) else "inf",
                        help="Gain integral / loss integral. >1 = positive expectancy.")
            mc2.metric("Tail ratio", f"{s.tail_ratio:.2f}" if np.isfinite(s.tail_ratio) else "inf",
                        help="P95 / |P5| of trade P&Ls. >1 = fat right tail (good for option buyers).")
            mc3.metric("Skew", f"{s.skew:.2f}",
                        help="Return distribution skew. Positive = home-run profile.")
            mc4.metric("Kurtosis", f"{s.kurtosis:.2f}",
                        help="Tail fatness vs normal. >0 = more extreme outliers.")
            mc5, mc6, mc7, mc8 = st.columns(4)
            mc5.metric("Time in market", f"{s.time_in_market_pct:.1f}%")
            mc6.metric("Avg hold", f"{s.avg_hold_min:.0f} min")
            mc7.metric("Avg win", fmt_money(s.avg_win))
            mc8.metric("Avg loss", fmt_money(s.avg_loss))


    # ============================================================== OVERVIEW
    def _verdict(s) -> tuple[str, str, str, str]:
        """Returns (label, color, gradient, message) for the result banner."""
        sharpe = s.sharpe
        pnl_pos = s.net_pnl > 0
        dd_pct = abs(s.max_drawdown_pct)

        if pnl_pos and sharpe >= 2.0 and dd_pct < 5.0:
            return ("Exceptional edge", "#22c55e",
                    "linear-gradient(135deg, rgba(34,197,94,0.25) 0%, rgba(245,158,11,0.10) 100%)",
                    "This is rare. Validate on a longer window — does it hold across 2008, 2020, 2024 drawdowns?")
        if pnl_pos and sharpe >= 1.0:
            return ("Solid edge", "#22c55e",
                    "linear-gradient(135deg, rgba(34,197,94,0.18) 0%, rgba(34,197,94,0.04) 100%)",
                    "Risk-adjusted returns above threshold. Run param sweep to find a stable plateau before going live.")
        if pnl_pos:
            return ("Marginal edge", "#f59e0b",
                    "linear-gradient(135deg, rgba(245,158,11,0.18) 0%, rgba(245,158,11,0.04) 100%)",
                    "Profitable but Sharpe below 1 — could be luck. Try filters (ADX, regime) and re-test.")
        if dd_pct < 10.0:
            return ("Flat / break-even", "#94a3b8",
                    "linear-gradient(135deg, rgba(148,163,184,0.18) 0%, rgba(148,163,184,0.04) 100%)",
                    "No clear edge yet. Tune parameters or try a different strategy on the same data.")
        return ("Poor — needs rework", "#ef4444",
                "linear-gradient(135deg, rgba(239,68,68,0.20) 0%, rgba(239,68,68,0.04) 100%)",
                "Strategy is bleeding capital. Don't deploy. Try filters, different timeframe, or different strategy.")


    def _build_blueprint(strategy_name: str, params: StrategyParams, bt: BacktestConfig,
                         symbol: str, exchange: str, interval: int, asset_class: str) -> dict:
        """Auto-generate a plain-English summary of the active strategy."""
        info = STRATEGY_INFO.get(strategy_name, ("", ""))
        edge_type = "trend" if strategy_name in ("ema_cross", "supertrend", "macd_cross", "donchian_breakout", "orb") \
                    else "mean-reversion" if strategy_name in ("rsi_meanrev", "vwap_pullback") \
                    else "volatility breakout" if strategy_name == "bollinger_breakout" \
                    else "structural"

        # Build entry rule string
        if strategy_name == "ema_cross":
            entry_rule = f"EMA({params.ema_fast}) crosses EMA({params.ema_slow})"
        elif strategy_name == "supertrend":
            entry_rule = f"Supertrend({params.st_period}, {params.st_multiplier}) flip"
        elif strategy_name == "rsi_meanrev":
            entry_rule = f"RSI({params.rsi_period}) < {params.rsi_oversold} (long) or > {params.rsi_overbought} (short)"
        elif strategy_name == "macd_cross":
            entry_rule = f"MACD({params.macd_fast},{params.macd_slow}) line crosses signal({params.macd_signal})"
        elif strategy_name == "bollinger_breakout":
            entry_rule = f"Close breaks Bollinger({params.bb_window}, {params.bb_std}σ) band"
        elif strategy_name == "donchian_breakout":
            entry_rule = f"Close > {params.donch_period}-bar high (long) / < {params.donch_period}-bar low (short)"
        elif strategy_name == "vwap_pullback":
            entry_rule = f"Retest of trending VWAP within {params.vwap_band_pct}% band"
        elif strategy_name == "orb":
            entry_rule = f"Break of first {params.orb_range_min}-min range high/low"
        elif strategy_name == "chart_option":
            entry_rule = f"{params.inner_kind} signal, ATM target_delta={params.target_delta}"
        else:
            entry_rule = strategy_name

        # Filter chain
        filters = []
        if params.adx_min > 0:
            filters.append(f"ADX({params.adx_period}) > {params.adx_min:.0f}")
        if bt.time_filter_enabled:
            filters.append(f"Skip first {bt.skip_first_min}m / last {bt.skip_last_min}m / lunch")
        if params.vol_filter_enabled:
            kind = "GARCH" if params.vol_use_garch else "realized"
            filters.append(f"Vol pct ({kind}) ∈ [{params.vol_min_pct:.0f}, {params.vol_max_pct:.0f}]")
        if params.regime_filter_enabled and params.allowed_regimes:
            filters.append(f"Regime ∈ {{{', '.join(params.allowed_regimes)}}}")

        # Exit rules
        exits = [f"-{bt.premium_sl_pct:.0f}% stop"]
        if bt.trail_enabled:
            exits.append(f"Trail {bt.trail_distance_pct:.0f}% after +{bt.trail_activate_pct:.0f}%")
        exits.append("opposite signal")

        return {
            "title": info[0] or strategy_name,
            "hypothesis": info[1] or "—",
            "edge_type": edge_type,
            "market": f"{symbol} · {interval}m · {exchange} · {asset_class}",
            "entry_rule": entry_rule,
            "filters": filters,
            "exits": exits,
            "risk": f"Capital Rs.{bt.capital:,.0f} · max daily loss Rs.{bt.daily_loss_cap:,.0f} · 1 pos · {bt.slippage_pct:.1f}% slippage",
        }


    with tab_overview:
        render_hero_kpis()
        if not runs:
            st.info("Configure in the **Setup** tab and click **Run backtest**.")
        else:
            primary = strategies_picked[0]
            result, s = runs[primary]
            params_obj = build_params(primary)
            bt_obj = build_bt_cfg()

            # ---- Verdict banner ----
            v_label, v_color, v_grad, v_msg = _verdict(s)
            st.markdown(f"""
            <div style="background:{v_grad}; border:1px solid {v_color}55; border-radius:14px;
                        padding:14px 20px; margin-bottom:14px; display:flex; align-items:center; gap:14px;">
              <div style="font-size:1.1rem; font-weight:700; color:{v_color}; letter-spacing:0.3px;">{v_label}</div>
              <div style="height:18px; width:1px; background:#475569;"></div>
              <div style="color:{v_color}; font-weight:600;">{s.return_on_capital_pct:+.2f}% return · Sharpe {s.sharpe:.2f} · DD {s.max_drawdown_pct:.1f}%</div>
              <div style="flex:1;"></div>
              <div style="font-size:0.83rem; color:#94a3b8;">{v_msg}</div>
            </div>
            """, unsafe_allow_html=True)

            # ---- Strategy Blueprint card ----
            bp = _build_blueprint(primary, params_obj, bt_obj, symbol, exchange, int(interval), asset_class)
            with st.expander("Blueprint — what's actually running", expanded=False):
                bc1, bc2 = st.columns([2, 1])
                with bc1:
                    st.markdown(f"""
                    <div style="font-weight:600; font-size:1.02rem; margin-bottom:4px;">{primary}</div>
                    <div style="color:#94a3b8; font-size:0.88rem; margin-bottom:14px;">{bp['title']}</div>
                    <div style="font-size:0.82rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Hypothesis</div>
                    <div style="font-size:0.92rem; color:#cbd5e1; margin-bottom:14px;">{bp['hypothesis']}</div>
                    <div style="font-size:0.82rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Entry rule</div>
                    <div style="font-family:monospace; font-size:0.88rem; color:#22c55e; margin-bottom:14px;">{bp['entry_rule']}</div>
                    <div style="font-size:0.82rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Filters</div>
                    <div style="font-family:monospace; font-size:0.86rem; color:#06b6d4; margin-bottom:14px;">
                      {('<br>'.join('· ' + f for f in bp['filters'])) or '<span style="color:#475569">— none —</span>'}
                    </div>
                    <div style="font-size:0.82rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Exits</div>
                    <div style="font-family:monospace; font-size:0.86rem; color:#ef4444;">
                      {' · '.join(bp['exits'])}
                    </div>
                    """, unsafe_allow_html=True)
                with bc2:
                    st.markdown(f"""
                    <div style="font-size:0.78rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Edge type</div>
                    <div style="display:inline-block; padding:4px 10px; border-radius:6px;
                                background:rgba(99,102,241,0.18); color:#6366f1; font-weight:600; font-size:0.82rem;
                                margin-bottom:14px;">{bp['edge_type']}</div>
                    <div style="font-size:0.78rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Market</div>
                    <div style="font-family:monospace; font-size:0.85rem; color:#e2e8f0; margin-bottom:14px;">{bp['market']}</div>
                    <div style="font-size:0.78rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px;">Risk</div>
                    <div style="font-size:0.83rem; color:#94a3b8; line-height:1.5;">{bp['risk']}</div>
                    """, unsafe_allow_html=True)

            col_chart, col_dist = st.columns([7, 3])

            with col_chart:
                ec_h1, ec_h2 = st.columns([3, 1])
                ec_h1.markdown('<div class="section-h">Equity curve</div>', unsafe_allow_html=True)
                show_benchmark = ec_h2.toggle("Benchmark", value=False, key="bench_toggle",
                                                help="Overlay buy-and-hold of the underlying for comparison.")

                with st.container(border=True):
                    if not result.equity_curve.empty:
                        eq = result.equity_curve.reset_index()

                        # Tiny stats strip mirroring the EdgeBuild "7 trades · win 57.1% · avg +487"
                        st.markdown(f"""
                        <div style="display:flex; gap:18px; font-size:0.82rem; color:#94a3b8; margin-bottom:6px;">
                          <span><b style="color:#e2e8f0;">{s.trades}</b> trades</span>
                          <span>win <b style="color:#22c55e;">{s.win_rate:.1f}%</b></span>
                          <span>avg <b style="color:#e2e8f0;">{s.avg_pnl:+,.0f}</b></span>
                          <span>final <b style="color:{'#22c55e' if s.net_pnl >= 0 else '#ef4444'};">{s.net_pnl:+,.0f}</b></span>
                        </div>
                        """, unsafe_allow_html=True)

                        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                            row_heights=[0.72, 0.28], vertical_spacing=0.06,
                                            subplot_titles=("", ""))

                        # Equity line — green-to-yellow gradient feel via two layered traces
                        eq_color = "#22c55e" if s.net_pnl >= 0 else "#ef4444"
                        glow_rgba = "rgba(34,197,94,0.20)" if s.net_pnl >= 0 else "rgba(239,68,68,0.18)"
                        fig.add_trace(go.Scatter(
                            x=eq["ts"], y=eq["equity"], name="Strategy",
                            line=dict(color=eq_color, width=2.4),
                            fill="tozeroy", fillcolor=glow_rgba,
                            hovertemplate="<b>%{x}</b><br>Equity: Rs. %{y:,.0f}<extra></extra>",
                        ), row=1, col=1)

                        # Optional buy-and-hold benchmark — equity from a single
                        # capital-sized long-only position in the underlying held
                        # for the entire period. Useful gut check.
                        if show_benchmark and not df.empty:
                            first_close = float(df["close"].iloc[0])
                            # Normalise: capital divided across underlying at start
                            units = capital / first_close if first_close > 0 else 0
                            bench = (df["close"] - first_close) * units
                            bench = bench.reindex(eq["ts"]).ffill().fillna(0)
                            fig.add_trace(go.Scatter(
                                x=eq["ts"], y=bench.values, name="Buy & Hold",
                                line=dict(color="#94a3b8", width=1.5, dash="dot"),
                                hovertemplate="<b>%{x}</b><br>B&H: Rs. %{y:,.0f}<extra></extra>",
                            ), row=1, col=1)

                        # Drawdown — magenta/pink fill per the EdgeBuild design
                        fig.add_trace(go.Scatter(
                            x=eq["ts"], y=eq["drawdown"], name="Drawdown",
                            line=dict(color="#ec4899", width=1.4),
                            fill="tozeroy", fillcolor="rgba(236,72,153,0.22)",
                            hovertemplate="<b>%{x}</b><br>DD: Rs. %{y:,.0f}<extra></extra>",
                        ), row=2, col=1)

                        fig.update_layout(
                            height=460, hovermode="x unified",
                            margin=dict(t=10, b=10, l=10, r=10),
                            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e2e8f0"),
                            legend=dict(orientation="h", y=1.08, bgcolor="rgba(0,0,0,0)"),
                        )
                        fig.update_xaxes(gridcolor="#1e2540", showspikes=True, spikethickness=1, spikecolor="#475569")
                        fig.update_yaxes(gridcolor="#1e2540")
                        st.plotly_chart(fig, use_container_width=True)

            with col_dist:
                st.markdown('<div class="section-h">Trade outcome</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    if not result.summary.empty:
                        sm = result.summary
                        longs_w = ((sm["side"] == "CE") & (sm["pnl"] > 0)).sum()
                        longs_l = ((sm["side"] == "CE") & (sm["pnl"] <= 0)).sum()
                        shorts_w = ((sm["side"] == "PE") & (sm["pnl"] > 0)).sum()
                        shorts_l = ((sm["side"] == "PE") & (sm["pnl"] <= 0)).sum()
                        fig = go.Figure(data=[go.Pie(
                            labels=["CE wins", "CE losses", "PE wins", "PE losses"],
                            values=[longs_w, longs_l, shorts_w, shorts_l],
                            hole=.6,
                            marker=dict(colors=["#22c55e", "#16a34a", "#ef4444", "#b91c1c"]),
                            textinfo="percent", textfont=dict(color="white"),
                        )])
                        fig.update_layout(
                            height=300, margin=dict(t=10, b=10, l=10, r=10),
                            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#e2e8f0"), showlegend=True,
                            legend=dict(orientation="v", yanchor="middle", y=0.5),
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        st.markdown(f"""
                        <div style="font-size:0.85rem; color:#94a3b8;">
                          <div>Best trade: <span style="color:#22c55e;">{fmt_money(s.best)}</span></div>
                          <div>Worst trade: <span style="color:#ef4444;">{fmt_money(s.worst)}</span></div>
                          <div>Avg win: {fmt_money(s.avg_win)} · Avg loss: {fmt_money(s.avg_loss)}</div>
                          <div>Expectancy: {fmt_money(s.expectancy)} / trade</div>
                        </div>
                        """, unsafe_allow_html=True)

            # Regime ribbon — only shown if regime filter was enabled
            if result.regimes is not None and not result.regimes.empty:
                st.markdown('<div class="section-h">Regime ribbon</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    regime_colors = {
                        "bull_trend": "#22c55e",
                        "bear_trend": "#ef4444",
                        "chop": "#f59e0b",
                        "stress": "#8b5cf6",
                        "unknown": "#475569",
                    }
                    fig = go.Figure()
                    # One coloured bar per bar of regime data; group consecutive same-regime
                    # bars into shapes for performance.
                    r = result.regimes.dropna()
                    if len(r) > 0:
                        seg_start = r.index[0]
                        seg_label = r.iloc[0]
                        for i in range(1, len(r)):
                            if r.iloc[i] != seg_label:
                                fig.add_vrect(
                                    x0=seg_start, x1=r.index[i],
                                    fillcolor=regime_colors.get(seg_label, "#475569"),
                                    opacity=0.5, line_width=0,
                                )
                                seg_start = r.index[i]
                                seg_label = r.iloc[i]
                        fig.add_vrect(
                            x0=seg_start, x1=r.index[-1],
                            fillcolor=regime_colors.get(seg_label, "#475569"),
                            opacity=0.5, line_width=0,
                        )
                    # Add an invisible scatter to anchor the x-axis range
                    fig.add_trace(go.Scatter(x=[r.index[0], r.index[-1]], y=[0, 1],
                                              mode="lines", line=dict(color="rgba(0,0,0,0)"),
                                              showlegend=False))
                    fig.update_layout(
                        height=80, margin=dict(t=10, b=10, l=10, r=10),
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0, 1]),
                        xaxis=dict(gridcolor="#1e2540"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Legend + counts
                    counts = r.value_counts().to_dict()
                    cols = st.columns(len(regime_colors))
                    for i, (lbl, col) in enumerate(regime_colors.items()):
                        pct = counts.get(lbl, 0) / len(r) * 100 if len(r) else 0
                        with cols[i]:
                            st.markdown(f"""
                            <div style="display:flex; align-items:center; gap:8px;">
                              <div style="width:10px;height:10px;border-radius:2px;background:{col};"></div>
                              <div style="font-size:0.8rem; color:#94a3b8;">{lbl}: {pct:.0f}%</div>
                            </div>
                            """, unsafe_allow_html=True)

            st.markdown('<div class="section-h">Daily P&L</div>', unsafe_allow_html=True)
            with st.container(border=True):
                if not result.daily_pnl.empty:
                    d = result.daily_pnl
                    colors = ["#22c55e" if v >= 0 else "#ef4444" for v in d["pnl"]]
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=d["date"], y=d["pnl"], marker_color=colors, name="Daily"))
                    fig.add_trace(go.Scatter(x=d["date"], y=d["cum_pnl"], name="Cumulative",
                                             line=dict(color="#6366f1", width=2), yaxis="y2"))
                    fig.update_layout(
                        height=300, hovermode="x unified",
                        margin=dict(t=10, b=10, l=10, r=10),
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0"),
                        yaxis=dict(gridcolor="#1e2540"),
                        yaxis2=dict(overlaying="y", side="right", showgrid=False),
                        legend=dict(orientation="h", y=1.1),
                    )
                    st.plotly_chart(fig, use_container_width=True)


    # ============================================================== BUILDER
    def _node_card(*, title: str, subtitle: str, params: list[tuple[str, str]],
                   accent: str, icon_char: str = "→") -> str:
        """Render a single 'node' card as HTML. params is a list of (label, value)."""
        rows = "\n".join(
            f'<div class="nb-row"><span class="nb-label">{lbl}</span>'
            f'<span class="nb-value">{val}</span></div>'
            for lbl, val in params
        )
        return f"""
        <div class="nb-card" style="border-color:{accent}55; box-shadow: 0 0 24px {accent}1a;">
          <div class="nb-head" style="color:{accent};">
            <span class="nb-icon" style="background:{accent}25; color:{accent};">{icon_char}</span>
            <div>
              <div class="nb-title">{title}</div>
              <div class="nb-sub">{subtitle}</div>
            </div>
          </div>
          <div class="nb-body">{rows}</div>
        </div>
        """


    def _section_title(label: str, color: str, count: int) -> str:
        return f"""
        <div class="nb-section-title" style="color:{color};">
          <span style="opacity:0.7;">▾</span> {label}
          <span class="nb-section-count">{count}</span>
        </div>
        """


    with tab_builder:
        if not runs:
            st.info("Run a backtest first to populate the Builder view.")
        else:
            primary = strategies_picked[0]
            result, s = runs[primary]
            params_obj = build_params(primary)
            bt_obj = build_bt_cfg()

            # Visual styles for the node graph. Scoped to this tab.
            st.markdown("""
            <style>
            .nb-section-title {
              font-size: 0.78rem; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase;
              margin: 0 0 10px 4px; display: flex; align-items: center; gap: 8px;
            }
            .nb-section-count {
              margin-left: auto; padding: 2px 8px; border-radius: 10px;
              font-size: 0.7rem; background: rgba(99,102,241,0.15); color: #6366f1;
            }
            .nb-card {
              background: linear-gradient(180deg, #131829 0%, #0f1422 100%);
              border: 1px solid; border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
              transition: transform .15s, box-shadow .15s;
            }
            .nb-card:hover { transform: translateY(-1px); }
            .nb-head {
              display: flex; align-items: center; gap: 10px; margin-bottom: 12px;
            }
            .nb-icon {
              width: 28px; height: 28px; border-radius: 7px; display: flex;
              align-items: center; justify-content: center; font-weight: 700; font-size: 0.95rem;
              flex-shrink: 0;
            }
            .nb-title { font-weight: 700; font-size: 0.93rem; line-height: 1.2; }
            .nb-sub { font-size: 0.78rem; color: #94a3b8; margin-top: 2px; line-height: 1.3; }
            .nb-body { display: flex; flex-direction: column; gap: 6px; }
            .nb-row {
              display: flex; justify-content: space-between; align-items: center;
              padding: 6px 10px; background: rgba(15,20,34,0.6);
              border: 1px solid #1e2540; border-radius: 6px;
              font-family: ui-monospace, monospace; font-size: 0.82rem;
            }
            .nb-label { color: #94a3b8; }
            .nb-value { color: #e2e8f0; font-weight: 600; }
            .nb-flow-arrow {
              display: flex; align-items: center; justify-content: center;
              font-size: 1.4rem; color: #475569; height: 100px;
            }
            .nb-banner {
              background: linear-gradient(135deg, rgba(99,102,241,0.1) 0%, rgba(139,92,246,0.05) 100%);
              border: 1px solid #1e2540; border-radius: 12px; padding: 14px 18px; margin-bottom: 18px;
              display: flex; align-items: center; gap: 14px;
            }
            </style>
            """, unsafe_allow_html=True)

            # Top banner with mode + run controls
            st.markdown(f"""
            <div class="nb-banner">
              <div style="font-weight:700; color:#e2e8f0;">Visual flow</div>
              <div style="height:18px; width:1px; background:#475569;"></div>
              <div style="font-size:0.85rem; color:#94a3b8;">
                Mirrors your active strategy. Edit values in the Setup tab — the flow updates live.
              </div>
              <div style="flex:1;"></div>
              <div style="font-size:0.78rem; color:#64748b;">
                <b style="color:#22c55e;">{primary}</b> · {symbol} · {interval}m · {asset_class}
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ---- 4-column layout: Entry → Filters → Exit → Risk ----
            ENTRY_COLOR = "#ec4899"   # magenta
            FILTER_COLOR = "#06b6d4"  # cyan
            EXIT_COLOR = "#f59e0b"    # amber
            RISK_COLOR = "#22c55e"    # green

            # Build entry node params per strategy kind
            if primary == "ema_cross":
                entry_node = _node_card(
                    title="EMA Crossover",
                    subtitle="Long when fast EMA crosses above slow EMA; short on opposite cross",
                    params=[("emaFast", str(params_obj.ema_fast)), ("emaSlow", str(params_obj.ema_slow))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "supertrend":
                entry_node = _node_card(
                    title="Supertrend",
                    subtitle=f"ATR-based trend channel flips long/short on close vs band",
                    params=[("period", str(params_obj.st_period)), ("multiplier", str(params_obj.st_multiplier))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "rsi_meanrev":
                entry_node = _node_card(
                    title="RSI Mean Reversion",
                    subtitle="Long when oversold, short when overbought, exit on neutral",
                    params=[("rsiPeriod", str(params_obj.rsi_period)),
                             ("oversold", str(params_obj.rsi_oversold)),
                             ("overbought", str(params_obj.rsi_overbought))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "macd_cross":
                entry_node = _node_card(
                    title="MACD Cross",
                    subtitle="MACD line crossing signal line determines direction",
                    params=[("fast", str(params_obj.macd_fast)),
                             ("slow", str(params_obj.macd_slow)),
                             ("signal", str(params_obj.macd_signal))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "bollinger_breakout":
                entry_node = _node_card(
                    title="Bollinger Breakout",
                    subtitle="Close > upper band (long) / < lower band (short)",
                    params=[("window", str(params_obj.bb_window)),
                             ("stdDev", str(params_obj.bb_std))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "donchian_breakout":
                entry_node = _node_card(
                    title="Donchian Breakout",
                    subtitle="Close exceeds prior N-bar high (long) or low (short)",
                    params=[("period", str(params_obj.donch_period))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "vwap_pullback":
                entry_node = _node_card(
                    title="VWAP Pullback",
                    subtitle="Buy retest of rising VWAP, sell retest of falling VWAP",
                    params=[("slopeWindow", str(params_obj.vwap_slope_window)),
                             ("touchBandPct", f"{params_obj.vwap_band_pct:.2f}")],
                    accent=ENTRY_COLOR,
                )
            elif primary == "orb":
                entry_node = _node_card(
                    title="Opening Range Breakout",
                    subtitle="First N minutes set the day's range; trade breakouts",
                    params=[("rangeMinutes", str(params_obj.orb_range_min))],
                    accent=ENTRY_COLOR,
                )
            elif primary == "chart_option":
                entry_node = _node_card(
                    title="Chart + Option",
                    subtitle=f"Inner: {params_obj.inner_kind} → ATM CE/PE at target delta",
                    params=[("innerKind", params_obj.inner_kind),
                             ("targetDelta", f"{params_obj.target_delta:.2f}")],
                    accent=ENTRY_COLOR,
                )
            else:
                entry_node = _node_card(
                    title=primary,
                    subtitle="(custom strategy)",
                    params=[("kind", primary)],
                    accent=ENTRY_COLOR,
                )

            # Filter nodes — collect active filters
            filter_nodes = []
            if params_obj.adx_min > 0:
                filter_nodes.append(_node_card(
                    title="ADX Trend Gate",
                    subtitle="Skip entries when trend strength is below threshold",
                    params=[("adxPeriod", str(params_obj.adx_period)),
                             ("adxMin", f"{params_obj.adx_min:.0f}")],
                    accent=FILTER_COLOR, icon_char="⊘",
                ))
            if bt_obj.time_filter_enabled:
                filter_nodes.append(_node_card(
                    title="Time Filter",
                    subtitle="Skip noisy windows around open, lunch, and close",
                    params=[("skipFirstMin", str(bt_obj.skip_first_min)),
                             ("skipLastMin", str(bt_obj.skip_last_min)),
                             ("lunch", f"{bt_obj.skip_lunch_start}-{bt_obj.skip_lunch_end}")],
                    accent=FILTER_COLOR, icon_char="⊘",
                ))
            if params_obj.vol_filter_enabled:
                kind = "GARCH" if params_obj.vol_use_garch else "realized"
                filter_nodes.append(_node_card(
                    title=f"Volatility Filter ({kind})",
                    subtitle="Skip entries when forecast vol is outside acceptable band",
                    params=[("minPct", f"{params_obj.vol_min_pct:.0f}"),
                             ("maxPct", f"{params_obj.vol_max_pct:.0f}"),
                             ("lookback", str(params_obj.vol_lookback))],
                    accent=FILTER_COLOR, icon_char="⊘",
                ))
            if params_obj.regime_filter_enabled and params_obj.allowed_regimes:
                filter_nodes.append(_node_card(
                    title="Regime Filter (HMM)",
                    subtitle="Only enter when market regime matches allowed list",
                    params=[("states", str(params_obj.regime_n_states)),
                             ("allowed", ", ".join(params_obj.allowed_regimes))],
                    accent=FILTER_COLOR, icon_char="⊘",
                ))

            # Exit nodes
            exit_nodes = [_node_card(
                title="Premium Stop Loss",
                subtitle="Hard stop when price drops by SL% from entry",
                params=[("slPct", f"{bt_obj.premium_sl_pct:.0f}%")],
                accent=EXIT_COLOR, icon_char="←",
            )]
            if bt_obj.trail_enabled:
                exit_nodes.append(_node_card(
                    title="Trailing Stop",
                    subtitle="Activates after gain target; trails high-water-mark",
                    params=[("activatePct", f"{bt_obj.trail_activate_pct:.0f}%"),
                             ("trailPct", f"{bt_obj.trail_distance_pct:.0f}%")],
                    accent=EXIT_COLOR, icon_char="←",
                ))
            exit_nodes.append(_node_card(
                title="Signal Flip",
                subtitle="Exit on opposite signal from entry strategy",
                params=[("rule", "auto")],
                accent=EXIT_COLOR, icon_char="←",
            ))
            if params_obj.regime_filter_enabled or params_obj.vol_filter_enabled:
                exit_nodes.append(_node_card(
                    title="Daily Loss Kill-switch",
                    subtitle="Halt new entries once daily loss cap is hit",
                    params=[("dailyCap", f"Rs.{bt_obj.daily_loss_cap:,.0f}")],
                    accent=EXIT_COLOR, icon_char="←",
                ))

            # Risk node
            risk_node = _node_card(
                title="Risk Management",
                subtitle="Position sizing, capital limits, and per-day kill-switch",
                params=[("capital", f"Rs.{bt_obj.capital:,.0f}"),
                         ("dailyCap", f"Rs.{bt_obj.daily_loss_cap:,.0f}"),
                         ("lotSize", str(bt_obj.lot_size)),
                         ("slippage", f"{bt_obj.slippage_pct:.2f}%"),
                         ("costPerLot", f"Rs.{bt_obj.cost_per_lot:.0f}"),
                         ("assetClass", bt_obj.asset_class)],
                accent=RISK_COLOR, icon_char="⏵",
            )

            # ---- Render the 4-column layout ----
            col_e, col_arr1, col_f, col_arr2, col_x, col_arr3, col_r = st.columns([3, 0.4, 3, 0.4, 3, 0.4, 3])

            with col_e:
                st.markdown(_section_title("Entry Conditions", ENTRY_COLOR, 1), unsafe_allow_html=True)
                st.markdown(entry_node, unsafe_allow_html=True)

            with col_arr1:
                st.markdown('<div class="nb-flow-arrow" style="margin-top:90px;">→</div>', unsafe_allow_html=True)

            with col_f:
                st.markdown(_section_title("Filters", FILTER_COLOR, len(filter_nodes)), unsafe_allow_html=True)
                if filter_nodes:
                    for n in filter_nodes:
                        st.markdown(n, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="nb-card" style="border-color:#1e2540; opacity:0.5;">
                      <div class="nb-head" style="color:#64748b;">
                        <span class="nb-icon" style="background:#1e2540; color:#64748b;">∅</span>
                        <div><div class="nb-title">No filters active</div>
                        <div class="nb-sub">Enable in sidebar → Filters</div></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            with col_arr2:
                st.markdown('<div class="nb-flow-arrow" style="margin-top:90px;">→</div>', unsafe_allow_html=True)

            with col_x:
                st.markdown(_section_title("Exit Conditions", EXIT_COLOR, len(exit_nodes)), unsafe_allow_html=True)
                for n in exit_nodes:
                    st.markdown(n, unsafe_allow_html=True)

            with col_arr3:
                st.markdown('<div class="nb-flow-arrow" style="margin-top:90px;">→</div>', unsafe_allow_html=True)

            with col_r:
                st.markdown(_section_title("Risk", RISK_COLOR, 1), unsafe_allow_html=True)
                st.markdown(risk_node, unsafe_allow_html=True)

            st.markdown(
                '<div style="text-align:center; color:#64748b; font-size:0.8rem; margin-top:18px;">'
                'Visual mirrors active config. Edit in sidebar to update.</div>',
                unsafe_allow_html=True,
            )


    # ============================================================== COMPARE
    with tab_compare:
        if len(runs) < 2:
            st.info("Pick 2+ strategies in the Setup tab to compare.")
        else:
            rows = []
            for kind, (_, s) in runs.items():
                rows.append({
                    "strategy": kind, "trades": s.trades, "win%": round(s.win_rate, 1),
                    "net P&L": round(s.net_pnl, 0),
                    "PF": round(s.profit_factor, 2) if np.isfinite(s.profit_factor) else float("inf"),
                    "Sharpe": round(s.sharpe, 2), "max DD": round(s.max_drawdown, 0),
                    "expectancy": round(s.expectancy, 0),
                })
            with st.container(border=True):
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.markdown('<div class="section-h">Equity curves overlaid</div>', unsafe_allow_html=True)
            with st.container(border=True):
                fig = go.Figure()
                palette = ["#6366f1", "#22c55e", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4"]
                for i, (kind, (r, _)) in enumerate(runs.items()):
                    if r.equity_curve.empty:
                        continue
                    eq = r.equity_curve.reset_index()
                    fig.add_trace(go.Scatter(x=eq["ts"], y=eq["equity"], name=kind,
                                             line=dict(color=palette[i % len(palette)], width=2)))
                fig.update_layout(
                    height=420, hovermode="x unified",
                    margin=dict(t=10, b=10, l=10, r=10),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#e2e8f0"),
                    yaxis=dict(title="Equity (Rs.)", gridcolor="#1e2540"),
                    xaxis=dict(gridcolor="#1e2540"),
                    legend=dict(orientation="h", y=1.08),
                )
                st.plotly_chart(fig, use_container_width=True)


    # ============================================================== OPTIMIZE
    with tab_optimize:
        st.markdown('<div class="section-h">Parameter sweep</div>', unsafe_allow_html=True)
        if df.empty:
            st.info("Run a backtest first to load data.")
        elif not strategies_picked:
            st.info("Pick a strategy in the Setup tab.")
        else:
            with st.container(border=True):
                sweep_kind = st.selectbox("Strategy to optimize", strategies_picked, key="sweep_kind")
                axes = _sweep_axes(sweep_kind)

                if len(axes) < 2:
                    st.warning(f"`{sweep_kind}` only has {len(axes)} sweepable axis. Need at least 2.")
                    run_sweep = False
                else:
                    axis_labels = [
                        f"{ax['label']} ({'plugin' if ax['kind']=='custom' else 'built-in'})"
                        for ax in axes
                    ]
                    col1, col2 = st.columns(2)
                    with col1:
                        p1_idx = st.selectbox("Axis 1 (Y)", range(len(axes)),
                                                format_func=lambda i: axis_labels[i],
                                                index=0, key="p1_axis_idx")
                        p1 = axes[p1_idx]
                        if p1["type"] == "int":
                            p1_range = st.slider(
                                f"{p1['label']} range", int(p1["lo"]), int(p1["hi"]),
                                (int(p1["default_range"][0]), int(p1["default_range"][1])),
                                int(p1["step"]), key="p1r",
                            )
                            p1_step = st.number_input(f"{p1['label']} step",
                                                       1, 50, int(p1["step"]), key="p1s")
                        else:
                            p1_range = st.slider(
                                f"{p1['label']} range", float(p1["lo"]), float(p1["hi"]),
                                (float(p1["default_range"][0]), float(p1["default_range"][1])),
                                float(p1["step"]), key="p1r",
                            )
                            p1_step = st.number_input(f"{p1['label']} step",
                                                       0.01, 5.0, float(p1["step"]),
                                                       step=float(p1["step"]), key="p1s")

                    with col2:
                        p2_idx = st.selectbox("Axis 2 (X)", range(len(axes)),
                                                format_func=lambda i: axis_labels[i],
                                                index=min(1, len(axes) - 1), key="p2_axis_idx")
                        p2 = axes[p2_idx]
                        if p2["type"] == "int":
                            p2_range = st.slider(
                                f"{p2['label']} range", int(p2["lo"]), int(p2["hi"]),
                                (int(p2["default_range"][0]), int(p2["default_range"][1])),
                                int(p2["step"]), key="p2r",
                            )
                            p2_step = st.number_input(f"{p2['label']} step",
                                                       1, 50, int(p2["step"]), key="p2s")
                        else:
                            p2_range = st.slider(
                                f"{p2['label']} range", float(p2["lo"]), float(p2["hi"]),
                                (float(p2["default_range"][0]), float(p2["default_range"][1])),
                                float(p2["step"]), key="p2r",
                            )
                            p2_step = st.number_input(f"{p2['label']} step",
                                                       0.01, 5.0, float(p2["step"]),
                                                       step=float(p2["step"]), key="p2s")

                    if p1_idx == p2_idx:
                        st.warning("Pick two different axes.")
                        run_sweep = False
                    else:
                        objective = st.selectbox("Optimize for",
                                                  ["net P&L", "Sharpe", "profit factor", "expectancy"])
                        run_sweep = st.button("Run sweep", key="sweep_btn", type="primary")

            if axes and len(axes) >= 2 and run_sweep:
                p1_vals = np.arange(p1_range[0], p1_range[1] + 1e-9, p1_step)
                p2_vals = np.arange(p2_range[0], p2_range[1] + 1e-9, p2_step)
                grid = list(itertools.product(p1_vals, p2_vals))
                st.write(f"Running {len(grid)} backtests across **{p1['label']}** × **{p2['label']}**...")
                progress = st.progress(0)

                heat = np.full((len(p1_vals), len(p2_vals)), np.nan)
                best = (-np.inf, None)
                skipped = 0
                for i, (v1, v2) in enumerate(grid):
                    pp = build_params(sweep_kind)
                    _apply_sweep_value(pp, p1, v1)
                    _apply_sweep_value(pp, p2, v2)

                    # Skip degenerate fast >= slow combos when sweeping a fast/slow pair
                    fast_names = {"ema_fast", "macd_fast"}
                    slow_names = {"ema_slow", "macd_slow"}
                    names = {p1["name"], p2["name"]}
                    if names & fast_names and names & slow_names:
                        fast_val = getattr(pp, list(fast_names & names)[0])
                        slow_val = getattr(pp, list(slow_names & names)[0])
                        if fast_val >= slow_val:
                            skipped += 1
                            progress.progress((i + 1) / len(grid))
                            continue

                    r = run_backtest(df, pp, build_bt_cfg())
                    stt = compute_stats(r.summary, r.equity_curve, r.daily_pnl, capital)
                    obj_val = {"net P&L": stt.net_pnl, "Sharpe": stt.sharpe,
                               "profit factor": stt.profit_factor if np.isfinite(stt.profit_factor) else 0,
                               "expectancy": stt.expectancy}[objective]
                    ix1 = list(p1_vals).index(v1)
                    ix2 = list(p2_vals).index(v2)
                    heat[ix1, ix2] = obj_val
                    if obj_val > best[0]:
                        best = (obj_val, (v1, v2, stt))
                    progress.progress((i + 1) / len(grid))

                with st.container(border=True):
                    fig = go.Figure(data=go.Heatmap(
                        z=heat, x=p2_vals, y=p1_vals, colorscale="RdYlGn",
                        colorbar=dict(title=objective),
                        hovertemplate=f"{p2['label']}=%{{x}}<br>{p1['label']}=%{{y}}<br>{objective}=%{{z:.2f}}<extra></extra>",
                    ))
                    fig.update_layout(
                        xaxis_title=p2["label"], yaxis_title=p1["label"], height=480,
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0"),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    if skipped:
                        st.caption(f"Skipped {skipped} degenerate combos (fast ≥ slow).")

                if best[1]:
                    v1, v2, stt = best[1]
                    fmt1 = (f"{int(v1)}" if p1["type"] == "int" else f"{v1:.2f}")
                    fmt2 = (f"{int(v2)}" if p2["type"] == "int" else f"{v2:.2f}")
                    st.success(
                        f"**Best:** {p1['label']}={fmt1}, {p2['label']}={fmt2} → {objective} = {best[0]:.2f}  ·  "
                        f"Trades {stt.trades}  ·  Win {stt.win_rate:.1f}%  ·  Net {fmt_money(stt.net_pnl)}  ·  "
                        f"Sharpe {stt.sharpe:.2f}"
                    )


    # ============================================================== TRADE LOG
    with tab_trades:
        if not runs:
            st.info("Run a backtest first.")
        else:
            which = st.selectbox("Strategy", list(runs.keys()), key="trade_which")
            result, stats_for_view = runs[which]
            if result.summary.empty:
                st.write("No trades.")
            else:
                df_show = result.summary.copy()
                df_show["entry_ts"] = pd.to_datetime(df_show["entry_ts"])
                df_show["exit_ts"] = pd.to_datetime(df_show["exit_ts"])
                df_show["hold_min"] = ((df_show["exit_ts"] - df_show["entry_ts"]).dt.total_seconds() / 60).round(1)

                # R-multiple: pnl / risk_per_trade. risk = entry_price * qty * sl_pct/100
                sl_pct = float(sl_pct) if isinstance(sl_pct, (int, float)) else 30.0
                risk_per_trade = (df_show["entry_premium"].abs() * df_show["qty"] * sl_pct / 100).replace(0, np.nan)
                df_show["R"] = (df_show["pnl"] / risk_per_trade).round(2)

                # Pretty side: arrow + word
                def _side_display(row):
                    if row["side"] == "CE":
                        return "🟢 CE"
                    if row["side"] == "PE":
                        return "🔴 PE"
                    if row["side"] == "long":
                        return "🟢 LONG"
                    if row["side"] == "short":
                        return "🔴 SHORT"
                    return row["side"]
                df_show["side_pretty"] = df_show.apply(_side_display, axis=1)

                # Exit tag: friendly name with sentiment
                EXIT_LABELS = {
                    "signal_flip": "Signal Flip",
                    "premium_sl": "Stop Loss",
                    "trail_sl": "Trail Stop",
                    "kill_switch": "Kill Switch",
                }
                df_show["exit_tag"] = df_show["reason"].map(lambda r: EXIT_LABELS.get(r, r))

                # Stats strip above the table — like EdgeBuild's "7 trades · win 57.1% · avg +487"
                won = (df_show["pnl"] > 0).sum()
                lost = (df_show["pnl"] <= 0).sum()
                avg_win = df_show.loc[df_show["pnl"] > 0, "pnl"].mean() if won else 0
                avg_loss = df_show.loc[df_show["pnl"] <= 0, "pnl"].mean() if lost else 0
                st.markdown(f"""
                <div style="display:flex; gap:14px; font-size:0.85rem; color:#94a3b8; margin-bottom:10px;">
                  <span><b style="color:#e2e8f0;">{len(df_show)}</b> trades</span>
                  <span style="color:#22c55e;">▲ {won} wins · avg {avg_win:+,.0f}</span>
                  <span style="color:#ef4444;">▼ {lost} losses · avg {avg_loss:+,.0f}</span>
                  <span>Best R: <b style="color:#22c55e;">{df_show['R'].max():.2f}</b></span>
                  <span>Worst R: <b style="color:#ef4444;">{df_show['R'].min():.2f}</b></span>
                </div>
                """, unsafe_allow_html=True)

                with st.container(border=True):
                    fc1, fc2, fc3 = st.columns(3)
                    with fc1:
                        avail_sides = list(df_show["side"].unique())
                        f_side = st.multiselect("Side", avail_sides, default=avail_sides, key="tl_side")
                    with fc2:
                        f_reason = st.multiselect("Exit reason", df_show["reason"].unique(),
                                                  default=list(df_show["reason"].unique()), key="tl_reason")
                    with fc3:
                        f_winners = st.selectbox("Outcome", ["all", "winners", "losers"], key="tl_out")

                mask = df_show["side"].isin(f_side) & df_show["reason"].isin(f_reason)
                if f_winners == "winners":
                    mask &= df_show["pnl"] > 0
                elif f_winners == "losers":
                    mask &= df_show["pnl"] <= 0
                view = df_show[mask].copy()
                for col in ("entry_premium", "exit_premium", "pnl", "strike"):
                    view[col] = view[col].round(2)

                # Reorder columns to match common trade log pattern: # · Time · Side · Entry · Exit · Size · P&L · R · Tag
                cols_order = ["entry_ts", "side_pretty", "strike", "entry_premium", "exit_premium",
                               "qty", "pnl", "R", "hold_min", "exit_tag"]
                view_display = view[cols_order]

                st.dataframe(
                    view_display, use_container_width=True, hide_index=True, height=520,
                    column_config={
                        "entry_ts": st.column_config.DatetimeColumn("Entry time", format="DD MMM HH:mm"),
                        "side_pretty": st.column_config.TextColumn("Side", width="small"),
                        "strike": st.column_config.NumberColumn("Strike", format="%.0f", width="small"),
                        "entry_premium": st.column_config.NumberColumn("Entry", format="%.2f"),
                        "exit_premium": st.column_config.NumberColumn("Exit", format="%.2f"),
                        "qty": st.column_config.NumberColumn("Size", format="%d", width="small"),
                        "pnl": st.column_config.NumberColumn("P&L", format="Rs. %.0f"),
                        "R": st.column_config.NumberColumn("R", format="%.2f", width="small",
                                                            help="P&L as multiple of risk per trade"),
                        "hold_min": st.column_config.NumberColumn("Hold (m)", format="%.0f", width="small"),
                        "exit_tag": st.column_config.TextColumn("Exit", width="small"),
                    },
                )
                st.download_button("Download CSV", view.to_csv(index=False),
                                   file_name=f"trades_{which}.csv")


    # ============================================================== PRICE + SIGNALS
    with tab_chart:
        if not runs or df.empty:
            st.info("Run a backtest first.")
        else:
            # Theme palette for the chart — keeps it readable in both modes.
            if st.session_state.theme == "light":
                ch = dict(
                    paper="rgba(0,0,0,0)", plot="rgba(0,0,0,0)",
                    grid="rgba(15,23,42,0.06)", axis="rgba(15,23,42,0.20)",
                    text="#0f172a", subtle="#64748b",
                    up="#16a34a", down="#dc2626",
                    vol_up="rgba(22,163,74,0.45)", vol_down="rgba(220,38,38,0.45)",
                    ema_fast="#5048e5", ema_slow="#d97706",
                    st_line="#7c3aed", vwap="#d97706",
                    bb="#94a3b8", donch="#0891b2", rsi="#0891b2",
                    macd_line="#5048e5", macd_signal="#d97706",
                    signal_long="rgba(22,163,74,0.10)", signal_short="rgba(220,38,38,0.10)",
                    marker_outline="white",
                )
            else:
                ch = dict(
                    paper="rgba(0,0,0,0)", plot="rgba(0,0,0,0)",
                    grid="rgba(99,102,241,0.10)", axis="rgba(148,163,184,0.30)",
                    text="#e2e8f0", subtle="#94a3b8",
                    up="#22c55e", down="#ef4444",
                    vol_up="rgba(34,197,94,0.55)", vol_down="rgba(239,68,68,0.55)",
                    ema_fast="#818cf8", ema_slow="#fbbf24",
                    st_line="#a78bfa", vwap="#fbbf24",
                    bb="#94a3b8", donch="#22d3ee", rsi="#22d3ee",
                    macd_line="#818cf8", macd_signal="#fbbf24",
                    signal_long="rgba(34,197,94,0.08)", signal_short="rgba(239,68,68,0.08)",
                    marker_outline="rgba(15,23,42,0.85)",
                )

            cs1, cs2 = st.columns([3, 1])
            with cs1:
                which = st.selectbox("Strategy", list(runs.keys()), key="chart_which",
                                      label_visibility="collapsed")
            with cs2:
                show_volume = st.toggle("Volume", value=True, key="chart_vol_toggle")

            result, _ = runs[which]
            sig = result.signals.copy()
            has_volume = show_volume and "volume" in sig.columns and sig["volume"].sum() > 0

            # Decide which lower-pane indicator to show
            lower_kind = "rsi" if "rsi" in sig.columns else \
                         "macd" if "macd" in sig.columns else \
                         "adx" if "adx" in sig.columns and sig["adx"].notna().any() else \
                         "signal"

            # Build subplots: price (top, big), [volume], indicator (bottom)
            if has_volume:
                rows, heights = 3, [0.62, 0.16, 0.22]
                sub_titles = (None, None, None)
            else:
                rows, heights = 2, [0.74, 0.26]
                sub_titles = (None, None)
            fig = make_subplots(rows=rows, cols=1, shared_xaxes=True,
                                row_heights=heights, vertical_spacing=0.025,
                                subplot_titles=sub_titles)

            # ---- Price candles ----
            fig.add_trace(go.Candlestick(
                x=sig.index, open=sig["open"], high=sig["high"], low=sig["low"], close=sig["close"],
                name="Price", showlegend=False,
                increasing_line_color=ch["up"], decreasing_line_color=ch["down"],
                increasing_fillcolor=ch["up"], decreasing_fillcolor=ch["down"],
                line=dict(width=1),
            ), row=1, col=1)

            # ---- Position-state shading: tints background based on signal ----
            # Build run-length-encoded long/short bands so we don't add 6000 shapes.
            s_arr = sig["signal"].fillna(0).astype(int).values
            ts_idx = sig.index
            bands = []  # (start_ts, end_ts, sign)
            i = 0
            while i < len(s_arr):
                if s_arr[i] == 0:
                    i += 1; continue
                sign = s_arr[i]
                j = i
                while j < len(s_arr) and s_arr[j] == sign:
                    j += 1
                bands.append((ts_idx[i], ts_idx[min(j, len(ts_idx)-1)], sign))
                i = j
            for x0, x1, sgn in bands:
                fig.add_vrect(x0=x0, x1=x1,
                              fillcolor=ch["signal_long"] if sgn == 1 else ch["signal_short"],
                              line_width=0, layer="below", row=1, col=1)

            # ---- Indicator overlays on price ----
            if "ema_fast" in sig.columns:
                fig.add_trace(go.Scatter(x=sig.index, y=sig["ema_fast"], name="EMA fast",
                                         line=dict(color=ch["ema_fast"], width=1.4),
                                         hovertemplate="EMA fast: %{y:.2f}<extra></extra>"),
                              row=1, col=1)
                fig.add_trace(go.Scatter(x=sig.index, y=sig["ema_slow"], name="EMA slow",
                                         line=dict(color=ch["ema_slow"], width=1.4),
                                         hovertemplate="EMA slow: %{y:.2f}<extra></extra>"),
                              row=1, col=1)
            if "st" in sig.columns:
                fig.add_trace(go.Scatter(x=sig.index, y=sig["st"], name="Supertrend",
                                         line=dict(color=ch["st_line"], width=1.6),
                                         hovertemplate="ST: %{y:.2f}<extra></extra>"),
                              row=1, col=1)
            if "bb_upper" in sig.columns:
                fig.add_trace(go.Scatter(x=sig.index, y=sig["bb_upper"], name="BB upper",
                                         line=dict(color=ch["bb"], width=1, dash="dot"),
                                         hovertemplate="BB↑: %{y:.2f}<extra></extra>"),
                              row=1, col=1)
                fig.add_trace(go.Scatter(x=sig.index, y=sig["bb_lower"], name="BB lower",
                                         line=dict(color=ch["bb"], width=1, dash="dot"),
                                         fill="tonexty", fillcolor="rgba(148,163,184,0.05)",
                                         hovertemplate="BB↓: %{y:.2f}<extra></extra>"),
                              row=1, col=1)
            if "donch_upper" in sig.columns:
                fig.add_trace(go.Scatter(x=sig.index, y=sig["donch_upper"], name="Donch ↑",
                                         line=dict(color=ch["donch"], width=1, dash="dot")),
                              row=1, col=1)
                fig.add_trace(go.Scatter(x=sig.index, y=sig["donch_lower"], name="Donch ↓",
                                         line=dict(color=ch["donch"], width=1, dash="dot")),
                              row=1, col=1)
            if "vwap" in sig.columns:
                fig.add_trace(go.Scatter(x=sig.index, y=sig["vwap"], name="VWAP",
                                         line=dict(color=ch["vwap"], width=1.6)),
                              row=1, col=1)

            # ---- Trade entry/exit markers with rich hover ----
            if not result.summary.empty:
                t = result.summary
                longs = t[t["side"] == "CE"] if "side" in t else t.iloc[0:0]
                shorts = t[t["side"] == "PE"] if "side" in t else t.iloc[0:0]
                if not longs.empty:
                    xs, ys, hov = [], [], []
                    for _, r in longs.iterrows():
                        if r["entry_ts"] in sig.index:
                            xs.append(r["entry_ts"])
                            ys.append(sig.loc[r["entry_ts"], "low"] * 0.998)
                            hov.append(f"<b>LONG</b><br>{r['entry_ts']}<br>"
                                       f"Strike: {r.get('strike','')}<br>"
                                       f"Qty: {r.get('qty','')}<br>"
                                       f"P&L: Rs.{r.get('pnl',0):,.0f}")
                    fig.add_trace(go.Scatter(
                        x=xs, y=ys, mode="markers", name="Long entry",
                        marker=dict(symbol="triangle-up", color=ch["up"], size=12,
                                    line=dict(color=ch["marker_outline"], width=1.5)),
                        hovertext=hov, hovertemplate="%{hovertext}<extra></extra>",
                    ), row=1, col=1)
                if not shorts.empty:
                    xs, ys, hov = [], [], []
                    for _, r in shorts.iterrows():
                        if r["entry_ts"] in sig.index:
                            xs.append(r["entry_ts"])
                            ys.append(sig.loc[r["entry_ts"], "high"] * 1.002)
                            hov.append(f"<b>SHORT</b><br>{r['entry_ts']}<br>"
                                       f"Strike: {r.get('strike','')}<br>"
                                       f"Qty: {r.get('qty','')}<br>"
                                       f"P&L: Rs.{r.get('pnl',0):,.0f}")
                    fig.add_trace(go.Scatter(
                        x=xs, y=ys, mode="markers", name="Short entry",
                        marker=dict(symbol="triangle-down", color=ch["down"], size=12,
                                    line=dict(color=ch["marker_outline"], width=1.5)),
                        hovertext=hov, hovertemplate="%{hovertext}<extra></extra>",
                    ), row=1, col=1)

            # ---- Volume row ----
            if has_volume:
                up_mask = sig["close"] >= sig["open"]
                colors = [ch["vol_up"] if u else ch["vol_down"] for u in up_mask]
                fig.add_trace(go.Bar(
                    x=sig.index, y=sig["volume"], name="Volume",
                    marker=dict(color=colors, line=dict(width=0)),
                    showlegend=False,
                    hovertemplate="Vol: %{y:,.0f}<extra></extra>",
                ), row=2, col=1)

            # ---- Indicator row ----
            ind_row = 3 if has_volume else 2
            if lower_kind == "rsi":
                fig.add_trace(go.Scatter(x=sig.index, y=sig["rsi"], name="RSI",
                                         line=dict(color=ch["rsi"], width=1.5)),
                              row=ind_row, col=1)
                fig.add_hline(y=70, line=dict(color=ch["down"], dash="dot", width=1),
                              row=ind_row, col=1)
                fig.add_hline(y=30, line=dict(color=ch["up"], dash="dot", width=1),
                              row=ind_row, col=1)
                fig.add_hline(y=50, line=dict(color=ch["subtle"], dash="dot", width=0.5),
                              row=ind_row, col=1)
            elif lower_kind == "macd":
                fig.add_trace(go.Scatter(x=sig.index, y=sig["macd"], name="MACD",
                                         line=dict(color=ch["macd_line"], width=1.4)),
                              row=ind_row, col=1)
                fig.add_trace(go.Scatter(x=sig.index, y=sig["macd_signal"], name="Signal",
                                         line=dict(color=ch["macd_signal"], width=1.4)),
                              row=ind_row, col=1)
                if "macd_hist" in sig.columns:
                    hist_colors = [ch["up"] if v >= 0 else ch["down"] for v in sig["macd_hist"]]
                    fig.add_trace(go.Bar(x=sig.index, y=sig["macd_hist"], name="Hist",
                                         marker=dict(color=hist_colors, line=dict(width=0)),
                                         opacity=0.55, showlegend=False),
                                  row=ind_row, col=1)
            elif lower_kind == "adx":
                fig.add_trace(go.Scatter(x=sig.index, y=sig["adx"], name="ADX",
                                         line=dict(color=ch["macd_line"], width=1.5)),
                              row=ind_row, col=1)
                fig.add_hline(y=25, line=dict(color=ch["subtle"], dash="dot", width=1),
                              row=ind_row, col=1)
            else:
                # Plain signal as a stepped line so it's readable, not bar-vomit
                fig.add_trace(go.Scatter(x=sig.index, y=sig["signal"], name="Signal",
                                         line=dict(color=ch["macd_line"], width=1.4, shape="hv"),
                                         fill="tozeroy", fillcolor="rgba(99,102,241,0.10)",
                                         showlegend=False),
                              row=ind_row, col=1)

            # ---- Layout / styling ----
            fig.update_layout(
                height=720,
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
                margin=dict(t=42, b=20, l=10, r=10),
                paper_bgcolor=ch["paper"], plot_bgcolor=ch["plot"],
                font=dict(color=ch["text"], family="Inter, system-ui, sans-serif", size=12),
                legend=dict(
                    orientation="h", y=1.06, x=0, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)",
                    font=dict(size=11),
                ),
                dragmode="pan",
            )
            fig.update_xaxes(
                gridcolor=ch["grid"], zeroline=False, showspikes=True,
                spikecolor=ch["axis"], spikethickness=1, spikedash="dot", spikemode="across",
                tickfont=dict(color=ch["subtle"], size=10),
                linecolor=ch["axis"], linewidth=1,
            )
            fig.update_yaxes(
                gridcolor=ch["grid"], zeroline=False,
                tickfont=dict(color=ch["subtle"], size=10),
                linecolor=ch["axis"], linewidth=1,
                tickformat=",~",
            )
            # Range selector for quick zoom on bottom x-axis
            fig.update_xaxes(rangeselector=dict(
                buttons=[
                    dict(count=1, label="1D", step="day", stepmode="backward"),
                    dict(count=5, label="5D", step="day", stepmode="backward"),
                    dict(count=1, label="1M", step="month", stepmode="backward"),
                    dict(step="all", label="All"),
                ],
                bgcolor=ch["paper"],
                activecolor=ch["ema_fast"],
                font=dict(color=ch["text"], size=10),
                x=0.5, y=1.06, yanchor="bottom",
            ), row=1, col=1)

            with st.container(border=True):
                st.plotly_chart(fig, use_container_width=True, config={
                    "displayModeBar": True, "displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    "scrollZoom": True,
                })


    # ============================================================== OPTION ANALYTICS
    with tab_options:
        st.markdown('<div class="section-h">Live option chain</div>', unsafe_allow_html=True)
        st.caption("Pulled real-time from Groww. Chain history isn't exposed by the API.")

        with st.container(border=True):
            col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
            with col1:
                expiry_input = st.text_input(
                    "Expiry (YYYY-MM-DD)",
                    value=(date.today() + timedelta(days=(3 - date.today().weekday()) % 7 or 7)).isoformat(),
                    key="opt_expiry",
                )
            with col2:
                oc_underlying = st.text_input("Underlying", value=symbol, key="opt_underlying")
            with col3:
                oc_exchange = st.selectbox("Exchange", ["NSE", "BSE"], index=0, key="opt_exch")
            with col4:
                fetch_clicked = st.button("Fetch", key="opt_fetch", type="primary", use_container_width=True)

        if fetch_clicked:
            try:
                g = cached_client()
                chain = get_option_chain(g, oc_underlying, expiry_input, exchange=oc_exchange)
                st.session_state["chain"] = chain
                st.session_state["chain_stats"] = chain_stats(chain)
            except Exception as e:
                st.error(f"Fetch failed: {e}")

        cs = st.session_state.get("chain_stats")
        if cs is None:
            st.info("Click **Fetch** to load the option chain.")
        elif cs.df.empty:
            st.warning("Chain returned but had no strikes parsed.")
        else:
            # KPI strip for chain
            pcr_tone = "kpi-pos" if cs.pcr < 1 else "kpi-neg"
            skew_tone = "kpi-pos" if cs.iv_skew < 0 else "kpi-neg"
            st.markdown(f"""
            <div class="kpi-grid" style="grid-template-columns: repeat(5, 1fr);">
              <div class="kpi"><div class="kpi-label">Spot</div><div class="kpi-value">{cs.spot:,.2f}</div></div>
              <div class="kpi"><div class="kpi-label">PCR (OI)</div><div class="kpi-value {pcr_tone}">{cs.pcr:.2f}</div>
                <span class="kpi-pill neu">{'Bullish' if cs.pcr<1 else 'Bearish'} positioning</span></div>
              <div class="kpi"><div class="kpi-label">Max Pain</div><div class="kpi-value">{cs.max_pain:,.0f}</div>
                <span class="kpi-pill neu">{(cs.max_pain - cs.spot):+.0f} from spot</span></div>
              <div class="kpi"><div class="kpi-label">ATM CE IV</div><div class="kpi-value">{cs.atm_ce_iv*100:.1f}%</div></div>
              <div class="kpi"><div class="kpi-label">IV Skew</div><div class="kpi-value {skew_tone}">{cs.iv_skew*100:+.2f}%</div>
                <span class="kpi-pill neu">PE − CE</span></div>
            </div>
            """, unsafe_allow_html=True)

            oi_df = cs.df[["strike", "ce_oi", "pe_oi"]].copy()
            oi_df = oi_df[(oi_df["strike"] >= cs.spot * 0.92) & (oi_df["strike"] <= cs.spot * 1.08)]

            col_oi, col_iv = st.columns(2)
            with col_oi:
                st.markdown('<div class="section-h">Open interest</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=oi_df["strike"], y=oi_df["ce_oi"], name="CE OI", marker_color="#22c55e"))
                    fig.add_trace(go.Bar(x=oi_df["strike"], y=-oi_df["pe_oi"], name="PE OI", marker_color="#ef4444"))
                    fig.add_vline(x=cs.spot, line=dict(color="#e2e8f0", dash="dash"), annotation_text="Spot")
                    fig.add_vline(x=cs.max_pain, line=dict(color="#f59e0b", dash="dot"), annotation_text="Max pain")
                    fig.update_layout(
                        barmode="overlay", height=380, hovermode="x unified",
                        margin=dict(t=30, b=10, l=10, r=10),
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0"),
                        yaxis_title="OI (PE shown negative)", yaxis=dict(gridcolor="#1e2540"),
                        xaxis=dict(gridcolor="#1e2540"),
                        legend=dict(orientation="h", y=1.08),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            with col_iv:
                st.markdown('<div class="section-h">IV smile</div>', unsafe_allow_html=True)
                with st.container(border=True):
                    iv_df = cs.df[["strike", "ce_iv", "pe_iv"]].copy()
                    iv_df = iv_df[(iv_df["strike"] >= cs.spot * 0.90) & (iv_df["strike"] <= cs.spot * 1.10)]
                    fig2 = go.Figure()
                    fig2.add_trace(go.Scatter(x=iv_df["strike"], y=iv_df["ce_iv"] * 100, name="CE IV %",
                                              mode="lines+markers", line=dict(color="#22c55e", width=2)))
                    fig2.add_trace(go.Scatter(x=iv_df["strike"], y=iv_df["pe_iv"] * 100, name="PE IV %",
                                              mode="lines+markers", line=dict(color="#ef4444", width=2)))
                    fig2.add_vline(x=cs.spot, line=dict(color="#e2e8f0", dash="dash"))
                    fig2.update_layout(
                        height=380, margin=dict(t=10, b=10, l=10, r=10),
                        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e2e8f0"),
                        yaxis=dict(title="IV (%)", gridcolor="#1e2540"),
                        xaxis=dict(gridcolor="#1e2540"),
                        legend=dict(orientation="h", y=1.05),
                    )
                    st.plotly_chart(fig2, use_container_width=True)

            with st.expander("Full chain (raw)"):
                st.dataframe(cs.df, use_container_width=True, hide_index=True, height=400)


    # ============================================================== LEADERBOARD
    with tab_leaderboard:
        st.markdown('<div class="section-h">All backtests (auto-saved)</div>', unsafe_allow_html=True)
        st.caption("Every run is persisted to data_cache/leaderboard.db. Sort by any column.")

        fc1, fc2, fc3 = st.columns([2, 2, 1])
        with fc1:
            f_sym = st.text_input("Filter symbol", value="", placeholder="leave empty for all", key="lb_sym")
        with fc2:
            f_strat = st.selectbox("Filter strategy", ["(all)"] + list_strategies(), key="lb_strat")
        with fc3:
            f_limit = st.number_input("Limit", 10, 1000, 200, step=10, key="lb_limit")

        runs_df = lb.list_runs(
            symbol=f_sym or None,
            strategy=None if f_strat == "(all)" else f_strat,
            limit=int(f_limit),
        )

        if runs_df.empty:
            st.info("No runs saved yet. Click **Run backtest** above to populate the leaderboard.")
        else:
            display = runs_df[[
                "id", "ts", "symbol", "strategy", "interval", "trades", "win_rate",
                "net_pnl", "sharpe", "sortino", "calmar", "profit_factor",
                "max_drawdown", "cagr", "date_from", "date_to", "notes",
            ]].copy()
            display["ts"] = pd.to_datetime(display["ts"]).dt.strftime("%Y-%m-%d %H:%M")
            for col in ("net_pnl", "max_drawdown"):
                display[col] = display[col].round(0)
            for col in ("win_rate", "sharpe", "sortino", "calmar", "profit_factor", "cagr"):
                display[col] = display[col].round(2)

            st.dataframe(
                display, use_container_width=True, hide_index=True, height=420,
                column_config={
                    "id": st.column_config.NumberColumn("ID", format="%d", width="small"),
                    "net_pnl": st.column_config.NumberColumn("Net P&L", format="Rs. %.0f"),
                    "max_drawdown": st.column_config.NumberColumn("Max DD", format="Rs. %.0f"),
                    "win_rate": st.column_config.NumberColumn("Win %", format="%.1f"),
                    "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                    "sortino": st.column_config.NumberColumn("Sortino", format="%.2f"),
                    "calmar": st.column_config.NumberColumn("Calmar", format="%.2f"),
                    "profit_factor": st.column_config.NumberColumn("PF", format="%.2f"),
                    "cagr": st.column_config.NumberColumn("CAGR %", format="%.1f"),
                },
            )

            st.markdown('<div class="section-h">Inspect / reload a run</div>', unsafe_allow_html=True)
            rc1, rc2, rc3 = st.columns([1, 1, 4])
            with rc1:
                inspect_id = st.number_input("Run ID", 1, 999_999, int(runs_df.iloc[0]["id"]), key="lb_pick")
            with rc2:
                action = st.selectbox("Action", ["View config", "Reload into sidebar", "Delete"], key="lb_action")
            with rc3:
                do_action = st.button("Apply", key="lb_apply", use_container_width=False)

            if do_action:
                run_data = lb.load_run(int(inspect_id))
                if not run_data:
                    st.error(f"No run with id={inspect_id}")
                elif action == "Delete":
                    lb.delete_run(int(inspect_id))
                    st.success(f"Deleted run {inspect_id}. Refresh page.")
                elif action == "View config":
                    with st.container(border=True):
                        st.markdown(f"**Run #{run_data['id']}** — {run_data['symbol']} · {run_data['strategy']} · {run_data['ts']}")
                        rcol1, rcol2 = st.columns(2)
                        with rcol1:
                            st.caption("Strategy params")
                            st.json(run_data["params"])
                        with rcol2:
                            st.caption("Backtest config")
                            st.json(run_data["config"])
                elif action == "Reload into sidebar":
                    # Push config back into session_state so widgets pick it up on rerun.
                    p = run_data["params"]
                    c = run_data["config"]
                    # Streamlit widget keys live in the slider's default value, but
                    # session_state can also drive defaults if we use explicit keys.
                    # For now, we surface the values for the user to set manually.
                    st.info(f"Reload preview — copy these into the sidebar (full auto-reload would require widget keys; manual for now):")
                    st.code(f"Strategy: {run_data['strategy']}\nSymbol: {run_data['symbol']}\nInterval: {run_data['interval']}\n"
                            f"Date range: {run_data['date_from']} -> {run_data['date_to']}\n\n"
                            f"params: {json.dumps(p, indent=2)}\n\nbacktest config: {json.dumps(c, indent=2)}",
                            language="json")


    # ============================================================== DEPLOY
    with tab_deploy:
        st.markdown('<div class="section-h">Deploy checklist</div>', unsafe_allow_html=True)
        st.caption("All 8 gates must pass before live trading is armed.")

        dc1, dc2, dc3 = st.columns([2, 2, 2])
        with dc1:
            d_strategy = st.selectbox("Strategy", list_strategies(),
                                       index=list_strategies().index(strategies_picked[0]) if strategies_picked else 0,
                                       key="dep_strat")
        with dc2:
            d_symbol = st.text_input("Symbol", value=symbol, key="dep_sym")
        with dc3:
            user_confirmed = st.checkbox("I confirm — go live", value=False, key="dep_confirm",
                                          help="Final manual confirmation before arming live mode.")

        gates = deploy.check_gates(d_symbol, d_strategy, user_confirmed=user_confirmed)
        all_green = deploy.all_passed(gates)

        # Status hero
        overall_color = "#22c55e" if all_green else "#f59e0b"
        overall_text = "READY FOR LIVE" if all_green else "NOT READY"
        n_passed = sum(1 for g in gates if g.passed)
        st.markdown(f"""
        <div style="background:linear-gradient(135deg, {overall_color}22 0%, {overall_color}05 100%);
                    border:1px solid {overall_color}; border-radius:14px; padding:18px 22px; margin-bottom:18px;">
          <div style="display:flex; align-items:center; gap:14px;">
            <div style="font-size:1.6rem; font-weight:700; color:{overall_color};">{overall_text}</div>
            <div style="color:#94a3b8;">{n_passed}/{len(gates)} gates passed</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Render each gate as a card row
        for g in gates:
            icon = "✅" if g.passed else "⛔"
            color = "#22c55e" if g.passed else "#ef4444"
            st.markdown(f"""
            <div style="background:#131829; border:1px solid #1e2540; border-left:3px solid {color};
                        border-radius:10px; padding:12px 16px; margin-bottom:8px;">
              <div style="display:flex; align-items:center; gap:12px;">
                <div style="font-size:1.3rem;">{icon}</div>
                <div style="flex:1;">
                  <div style="font-weight:600; color:#e2e8f0;">{g.name}</div>
                  <div style="font-size:0.85rem; color:#94a3b8;">{g.description}</div>
                </div>
                <div style="font-size:0.85rem; color:#64748b; text-align:right;">{g.detail}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-h">Kill switch</div>', unsafe_allow_html=True)
        armed = deploy._kill_switch_exists()
        kc1, kc2 = st.columns([1, 1])
        with kc1:
            if armed:
                st.error("🚨 KILL SWITCH IS ARMED — live runner will halt on next bar.")
                if st.button("Disarm kill switch", type="secondary", use_container_width=True):
                    deploy.disarm_kill_switch()
                    st.success("Kill switch cleared. Refresh.")
            else:
                st.success("Kill switch is clear. Live runner will trade normally.")
                st.markdown("""
                <style>div[data-testid="column"]:has(button[kind="primary"][aria-label="ARM KILL SWITCH"]) button {
                  background: #ef4444 !important; color: white !important; font-weight: 700 !important;
                  border: none !important; box-shadow: 0 4px 12px rgba(239,68,68,0.4) !important;
                }</style>
                """, unsafe_allow_html=True)
                if st.button("ARM KILL SWITCH", type="primary", use_container_width=True, key="arm_ks"):
                    deploy.arm_kill_switch(reason="dashboard")
                    st.warning("Kill switch armed. Live runner will square-off and halt.")
        with kc2:
            st.markdown(f"""
            <div style="background:#131829; border:1px solid #1e2540; border-radius:10px;
                        padding:14px 18px; height:100%;">
              <div style="font-size:0.78rem; color:#64748b; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:6px;">
                Kill switch flag path
              </div>
              <div style="font-family:monospace; font-size:0.85rem; color:#94a3b8; word-break:break-all;">
                {deploy.KILL_SWITCH}
              </div>
              <div style="margin-top:10px; font-size:0.8rem; color:#64748b;">
                Live runner polls this file each bar. If present, it squares off any open position and stops.
              </div>
            </div>
            """, unsafe_allow_html=True)



with ai_col:
    # ============================================================== AI COPILOT (right column — native Streamlit layout)
    # Lives inside `with ai_col:` so layout is real, not faked with CSS.

    st.markdown("""
    <style>
      /* Style the AI column — give it a panel feel with sticky sidebar look */
      [data-testid="stColumn"]:nth-of-type(2) {
        background: var(--bg-card) !important;
        border-left: 1px solid var(--border-soft) !important;
        border-radius: var(--radius-md) !important;
        padding: 14px 14px 18px 14px !important;
        min-height: 80vh;
      }
      /* Header row (gradient title) */
      .ai-header {
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid var(--border-soft);
      }
      .ai-header-title {
        font-size: 1.05rem; font-weight: 800;
        background: var(--gradient-primary);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.2px;
      }
      .ai-header-sub {
        font-size: 0.66rem; color: var(--text-mute);
        letter-spacing: 1px; text-transform: uppercase;
        margin-top: 3px;
      }
      /* Tight quick-action buttons in the AI column */
      [data-testid="stColumn"]:nth-of-type(2) [data-testid="stButton"] button {
        font-size: 0.76rem !important;
        padding: 5px 8px !important;
        border-radius: var(--radius-md) !important;
        min-height: 32px !important;
      }
    </style>
    """, unsafe_allow_html=True)


    def _build_backtest_snapshot() -> str:
        if not runs or not strategies_picked:
            return ""
        primary = strategies_picked[0]
        if primary not in runs:
            return ""
        _, s = runs[primary]
        return (
            f"- Strategy: **{primary}**\n"
            f"- Trades: {s.trades} ({s.wins}W / {s.losses}L · win {s.win_rate:.1f}%)\n"
            f"- Net P&L: Rs.{s.net_pnl:,.0f} ({s.return_on_capital_pct:+.1f}% on capital)\n"
            f"- Sharpe / Sortino: {s.sharpe:.2f} / {s.sortino:.2f}\n"
            f"- Profit factor: {s.profit_factor:.2f}   |   Expectancy: Rs.{s.expectancy:,.0f}/trade\n"
            f"- Max drawdown: Rs.{s.max_drawdown:,.0f} ({s.max_drawdown_pct:.1f}% of capital)\n"
            f"- Best trade: Rs.{s.best:,.0f}   Worst: Rs.{s.worst:,.0f}\n"
            f"- Avg hold: {s.avg_hold_min:.0f}m   Time in market: {s.time_in_market_pct:.1f}%"
        )


    def _build_market_snapshot() -> str:
        if df is None or df.empty:
            return ""
        last = df.tail(10)
        rows = [
            f"  {ts.strftime('%Y-%m-%d %H:%M')}   O:{r['open']:.2f} H:{r['high']:.2f} L:{r['low']:.2f} C:{r['close']:.2f}"
            for ts, r in last.iterrows()
        ]
        spot = df["close"].iloc[-1]
        chg_1d = df["close"].iloc[-1] - df["close"].iloc[max(0, len(df) - 75)]
        chg_pct = chg_1d / df["close"].iloc[max(0, len(df) - 75)] * 100
        return (
            f"- Spot: **{spot:.2f}**   1-session change: {chg_1d:+.2f} ({chg_pct:+.2f}%)\n"
            f"- Bars loaded: {len(df):,}   Range: {df.index.min()} → {df.index.max()}\n"
            f"- Last 10 bars:\n" + "\n".join(rows)
        )


    # AI panel — always rendered, pinned to right side via CSS
    with st.container(key="ai_panel"):
        st.markdown(
            '<div class="ai-header">'
            '<div class="ai-header-title">AI Strategy Co-Pilot</div>'
            '<div class="ai-header-sub">Chat · Analyze · Build · Execute</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Quick-action chips for common asks
        with st.container():
            qa_cols = st.columns(2)
            with qa_cols[0]:
                if st.button("Analyze last backtest", key="ai_qa_analyze",
                             use_container_width=True):
                    st.session_state.ai_messages.append({
                        "role": "user",
                        "content": "Analyze the latest backtest results. What's working, what isn't, and what would you change?"
                    })
                    st.rerun()
            with qa_cols[1]:
                if st.button("Suggest a strategy", key="ai_qa_suggest",
                             use_container_width=True):
                    st.session_state.ai_messages.append({
                        "role": "user",
                        "content": f"Suggest a new strategy plugin for {symbol} on {interval}m bars. "
                                   f"Justify the edge in 2-3 sentences, then output a complete plugin file."
                    })
                    st.rerun()
            qa2 = st.columns(2)
            with qa2[0]:
                if st.button("Read the market", key="ai_qa_market",
                             use_container_width=True):
                    st.session_state.ai_messages.append({
                        "role": "user",
                        "content": "Read the current market state from the recent bars. "
                                   "Trend? Vol regime? What kind of strategy fits right now?"
                    })
                    st.rerun()
            with qa2[1]:
                if st.button("Reset chat", key="ai_qa_reset",
                             use_container_width=True):
                    st.session_state.ai_messages = []
                    st.session_state.ai_pending_save = []
                    st.session_state.ai_pending_orders = []
                    st.rerun()

        st.divider()

        # --- Chat history ---
        for msg in st.session_state.ai_messages:
            role = msg["role"]
            content = msg["content"]
            cls = "ai-msg-user" if role == "user" else "ai-msg-assistant"
            with st.chat_message("user" if role == "user" else "assistant"):
                st.markdown(content)

        # --- Pending action cards (Save plugin / Place order) ---
        for i, (filename, code) in enumerate(list(st.session_state.ai_pending_save)):
            with st.container(border=True):
                st.markdown(f"**Plugin suggested:** `{filename}`")
                with st.expander("View code", expanded=False):
                    st.code(code, language="python")
                cs1, cs2 = st.columns(2)
                if cs1.button("Save & reload", key=f"ai_save_{i}", type="primary",
                              use_container_width=True):
                    ok, msg_txt = ai.save_plugin(filename, code)
                    if ok:
                        st.success(f"Saved {filename}. Restart Streamlit to load it.")
                    else:
                        st.error(msg_txt)
                    st.session_state.ai_pending_save.pop(i)
                    st.rerun()
                if cs2.button("Discard", key=f"ai_discard_{i}",
                              use_container_width=True):
                    st.session_state.ai_pending_save.pop(i)
                    st.rerun()

        for i, o in enumerate(list(st.session_state.ai_pending_orders)):
            with st.container(border=True):
                st.markdown(f"**Order suggested:** {ai.order_summary(o)}")
                if cfg.dry_run:
                    st.caption("DRY RUN — Place will log only, no broker submission.")
                else:
                    st.warning("LIVE mode — clicking Place WILL submit a real market order.",
                               icon=":material/warning:")
                co1, co2 = st.columns(2)
                if co1.button("Place order", key=f"ai_order_{i}", type="primary",
                              use_container_width=True):
                    try:
                        groww = get_client() if not cfg.dry_run else None
                    except Exception as e:
                        groww = None
                        st.error(f"broker connect failed: {e}")
                    ok, msg_txt = ai.execute_order(o, groww, cfg.dry_run)
                    if ok:
                        st.success(msg_txt)
                    else:
                        st.error(msg_txt)
                    st.session_state.ai_pending_orders.pop(i)
                    st.rerun()
                if co2.button("Discard", key=f"ai_discard_o_{i}",
                              use_container_width=True):
                    st.session_state.ai_pending_orders.pop(i)
                    st.rerun()

        # --- New message input ---
        prompt = st.chat_input("Ask Claude — strategies, market, orders...")
        if prompt:
            st.session_state.ai_messages.append({"role": "user", "content": prompt})
            st.rerun()

        # --- Generate response if last message is a user one ---
        msgs = st.session_state.ai_messages
        if msgs and msgs[-1]["role"] == "user":
            system = ai.make_system_prompt(
                symbol=symbol, exchange=exchange, asset_class=asset_class,
                interval=int(interval),
                date_window=f"{start_d} → {end_d}",
                capital=float(capital), daily_loss_cap=float(daily_loss_cap),
                risk_per_trade=float(risk_per_trade_pct),
                max_position=float(max_position_pct),
                active_strategies=list(strategies_picked),
                dry_run=cfg.dry_run,
                backtest_snapshot=_build_backtest_snapshot(),
                market_snapshot=_build_market_snapshot(),
            )

            with st.chat_message("assistant"):
                placeholder = st.empty()
                acc = ""
                for chunk in ai.chat_stream(
                    messages=msgs,
                    model=cfg.anthropic_model,
                    api_key=cfg.anthropic_api_key,
                    system=system,
                ):
                    acc += chunk
                    placeholder.markdown(acc)

            st.session_state.ai_messages.append({"role": "assistant", "content": acc})

            # Extract artifacts and queue them
            strats, orders = ai.extract_artifacts(acc)
            for s_a in strats:
                st.session_state.ai_pending_save.append((s_a.filename, s_a.code))
            for o_a in orders:
                st.session_state.ai_pending_orders.append(o_a)
            if strats or orders:
                st.rerun()


# ============================================================== SPLITTER (resizable gutter)
# Inject a tiny iframe whose script reaches into window.parent.document and
# turns the main+ai column block into a draggable split pane. Persists the
# user's preferred ratio in localStorage so it survives Streamlit reruns.
import streamlit.components.v1 as _stc  # noqa: E402
_stc.html(
    """
<script>
(function() {
  const D = window.parent.document;
  const RATIO_KEY = "terminal_ai_panel_ratio";
  const MIN_RATIO = 0.18;  // AI col can't go below 18%
  const MAX_RATIO = 0.55;  // ...or above 55%

  function findSplitBlock() {
    const anchor = D.getElementById("split-pane-anchor");
    if (!anchor) return null;
    // The columns block is the next stHorizontalBlock at the same nesting level.
    // Walk up to the anchor's stElementContainer, then find the next sibling
    // that contains a stHorizontalBlock with exactly 2 stColumn children.
    let parent = anchor.closest('[data-testid="stVerticalBlock"]')
                 || anchor.closest('[data-testid="stMain"]') || D.body;
    const blocks = parent.querySelectorAll('[data-testid="stHorizontalBlock"]');
    for (const b of blocks) {
      // Direct column children only — skip nested ones.
      const directCols = Array.from(b.children).filter(c =>
        c.matches('[data-testid="stColumn"]') ||
        c.querySelector(':scope > [data-testid="stColumn"]')
      );
      const cols = b.querySelectorAll(':scope > [data-testid="stColumn"]');
      if (cols.length === 2) return { block: b, cols: Array.from(cols) };
    }
    return null;
  }

  function applyRatio(found, ratio) {
    if (!found) return;
    const [left, right] = found.cols;
    left.style.flex = `${(1 - ratio).toFixed(4)} 1 0%`;
    left.style.width = "auto";
    right.style.flex = `${ratio.toFixed(4)} 1 0%`;
    right.style.width = "auto";
  }

  function installGutter(found) {
    if (!found) return;
    const { block, cols } = found;
    if (block.dataset.splitterReady === "1") return;
    block.dataset.splitterReady = "1";

    const gutter = D.createElement("div");
    gutter.className = "terminal-gutter";
    gutter.title = "Drag to resize";
    gutter.style.cssText = `
      flex: 0 0 8px;
      width: 8px;
      cursor: col-resize;
      background: rgba(99,102,241,0.15);
      border-left: 1px solid rgba(99,102,241,0.20);
      border-right: 1px solid rgba(99,102,241,0.20);
      transition: background .12s ease;
      align-self: stretch;
      position: relative;
      z-index: 5;
    `;
    const grip = D.createElement("div");
    grip.style.cssText = `
      position: absolute;
      top: 50%; left: 50%; transform: translate(-50%, -50%);
      width: 2px; height: 28px; border-radius: 2px;
      background: rgba(99,102,241,0.55);
    `;
    gutter.appendChild(grip);

    gutter.addEventListener("mouseenter", () => {
      gutter.style.background = "rgba(99,102,241,0.35)";
      grip.style.background = "rgba(255,255,255,0.85)";
    });
    gutter.addEventListener("mouseleave", () => {
      gutter.style.background = "rgba(99,102,241,0.15)";
      grip.style.background = "rgba(99,102,241,0.55)";
    });

    block.insertBefore(gutter, cols[1]);

    let dragging = false;
    gutter.addEventListener("mousedown", (e) => {
      dragging = true;
      e.preventDefault();
      D.body.style.userSelect = "none";
      D.body.style.cursor = "col-resize";
    });
    D.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const rect = block.getBoundingClientRect();
      const x = e.clientX - rect.left;
      let ratio = 1 - (x / rect.width);
      ratio = Math.max(MIN_RATIO, Math.min(MAX_RATIO, ratio));
      localStorage.setItem(RATIO_KEY, ratio.toString());
      applyRatio({ block, cols }, ratio);
    });
    D.addEventListener("mouseup", () => {
      if (!dragging) return;
      dragging = false;
      D.body.style.userSelect = "";
      D.body.style.cursor = "";
    });
  }

  function refresh() {
    const found = findSplitBlock();
    if (!found) return;
    const ratio = parseFloat(localStorage.getItem(RATIO_KEY) || "0.28");
    applyRatio(found, ratio);
    installGutter(found);
  }

  // Initial run + rerun on DOM changes (Streamlit re-renders frequently)
  setTimeout(refresh, 50);
  setTimeout(refresh, 250);
  setTimeout(refresh, 800);
  const obs = new MutationObserver(() => refresh());
  obs.observe(D.body, { childList: true, subtree: true });
})();
</script>
""",
    height=0,
)
