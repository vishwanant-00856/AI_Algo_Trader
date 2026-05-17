"""Example custom strategy: EMA trend + RSI confirmation.

Long when fast EMA is above slow EMA AND RSI is *not* overbought (avoids
buying into tops). Short when fast EMA is below slow EMA AND RSI is *not*
oversold. Filters out the worst EMA crosses that happen near extremes.

This plugin demonstrates two extension points:
  1. Reusing existing StrategyParams fields (ema_fast, ema_slow, rsi_period).
  2. Declaring its OWN sliders via the PARAMS list — these appear
     dynamically in the dashboard sidebar when the strategy is selected,
     and get passed in via params.custom_params.

Copy this file as a template for your own custom strategies.
"""
from __future__ import annotations
import pandas as pd

from indicators import ema, rsi


# Plugin-declared sliders. Rendered automatically when this strategy is picked.
# Supported types: int, float, bool, select, text.
PARAMS = [
    {
        "name": "rsi_long_max",
        "label": "Max RSI for long entry",
        "type": "int",
        "default": 70, "min": 40, "max": 90, "step": 1,
        "help": "Skip long entries when RSI is above this threshold "
                "(avoids buying near overbought tops).",
    },
    {
        "name": "rsi_short_min",
        "label": "Min RSI for short entry",
        "type": "int",
        "default": 30, "min": 10, "max": 60, "step": 1,
        "help": "Skip short entries when RSI is below this (avoids selling oversold).",
    },
    {
        "name": "require_volume_uptick",
        "label": "Require volume uptick on entry",
        "type": "bool",
        "default": False,
        "help": "Only enter if current bar's volume > 20-bar average. "
                "Best for stocks/futures; ignored on index where volume is 0.",
    },
]

# Make the built-in EMA + RSI period fields sweepable too. Same shape as the
# entries in app.py's `_BUILTIN_SWEEP_AXES`. Only int/float fields here —
# `_apply_sweep_value` handles them as `kind="field"` automatically.
SWEEP_AXES = [
    {"label": "EMA fast", "name": "ema_fast", "type": "int",
     "lo": 3, "hi": 50, "default_range": (5, 15), "step": 2},
    {"label": "EMA slow", "name": "ema_slow", "type": "int",
     "lo": 5, "hi": 100, "default_range": (15, 40), "step": 5},
    {"label": "RSI period", "name": "rsi_period", "type": "int",
     "lo": 5, "hi": 30, "default_range": (8, 20), "step": 2},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    f = ema(out["close"], params.ema_fast)
    s = ema(out["close"], params.ema_slow)
    r = rsi(out["close"], params.rsi_period)

    # Pull plugin-declared params from the dict, with safe fallbacks.
    rsi_long_max = params.custom_params.get("rsi_long_max", 70)
    rsi_short_min = params.custom_params.get("rsi_short_min", 30)
    require_vol = params.custom_params.get("require_volume_uptick", False)

    long_ok  = (f > s) & (r < rsi_long_max)
    short_ok = (f < s) & (r > rsi_short_min)

    if require_vol and out["volume"].sum() > 0:
        avg_vol = out["volume"].rolling(20).mean()
        vol_ok = out["volume"] > avg_vol
        long_ok &= vol_ok
        short_ok &= vol_ok

    sig = pd.Series(0, index=out.index, dtype=int)
    sig[long_ok] = 1
    sig[short_ok] = -1

    # Expose computed indicators so the Chart tab can overlay them.
    out["ema_fast"] = f
    out["ema_slow"] = s
    out["rsi"] = r
    out["signal"] = sig
    return out


def register(registry: dict, info: dict) -> None:
    """Called once at import. Add this strategy to the global registry."""
    registry["ema_rsi_confluence"] = _signal
    info["ema_rsi_confluence"] = (
        "Confluence: EMA trend + RSI guard",
        "Long when EMA fast > slow AND RSI under threshold. Skips bad crosses near extremes.",
    )
