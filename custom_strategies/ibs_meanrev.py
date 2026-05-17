"""Internal Bar Strength (IBS) Mean-Reversion — Kakushadze & Serur §4.4.

For each bar:
    IBS = (close - low) / (high - low)

IBS ranges from 0 (closed right at the low) to 1 (closed at the high). The
paper's premise: a bar that closes near its low (low IBS) is "cheap" and
tends to bounce; a bar that closes near its high (high IBS) is "rich" and
tends to fade.

Strategy: long when IBS of the prior bar is < `long_threshold` (default
0.2). Short when IBS > `short_threshold` (default 0.8). Exit when IBS
returns to the mid-band (default 0.4-0.6) — the bar has neither extreme
buying nor selling pressure left.

Works well for indices in choppy / sideways markets. Bleeds in strong
trends — pair with an ADX filter (`adx_max`) to skip trend regimes.

Originally proposed for daily ETF bars [Pagonidis, 2014]; works on
intraday Indian indices too because index spot doesn't gap at the open
the way single stocks do.
"""
from __future__ import annotations

import pandas as pd

from indicators import adx


PARAMS = [
    {
        "name": "long_threshold",
        "label": "Long entry IBS max",
        "type": "float",
        "default": 0.20, "min": 0.05, "max": 0.45, "step": 0.05,
        "help": "Go long when prior bar's IBS is BELOW this (closed near the low).",
    },
    {
        "name": "short_threshold",
        "label": "Short entry IBS min",
        "type": "float",
        "default": 0.80, "min": 0.55, "max": 0.95, "step": 0.05,
        "help": "Go short when prior bar's IBS is ABOVE this (closed near the high).",
    },
    {
        "name": "exit_low",
        "label": "Exit band low",
        "type": "float",
        "default": 0.40, "min": 0.25, "max": 0.50, "step": 0.05,
        "help": "Exit longs once IBS rises above this (back to neutral).",
    },
    {
        "name": "exit_high",
        "label": "Exit band high",
        "type": "float",
        "default": 0.60, "min": 0.50, "max": 0.75, "step": 0.05,
        "help": "Exit shorts once IBS falls below this.",
    },
    {
        "name": "adx_max",
        "label": "Max ADX (skip strong trends)",
        "type": "float",
        "default": 0.0, "min": 0.0, "max": 50.0, "step": 1.0,
        "help": "Skip signals when ADX > this. 0 = filter off. 25 = avoid strong trends.",
    },
]

SWEEP_AXES = [
    {"label": "Long threshold",  "name": "long_threshold",  "type": "float",
     "lo": 0.05, "hi": 0.45, "default_range": (0.15, 0.30), "step": 0.05, "kind": "custom"},
    {"label": "Short threshold", "name": "short_threshold", "type": "float",
     "lo": 0.55, "hi": 0.95, "default_range": (0.70, 0.85), "step": 0.05, "kind": "custom"},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    long_th  = float(params.custom_params.get("long_threshold",  0.20))
    short_th = float(params.custom_params.get("short_threshold", 0.80))
    exit_lo  = float(params.custom_params.get("exit_low",        0.40))
    exit_hi  = float(params.custom_params.get("exit_high",       0.60))
    adx_max  = float(params.custom_params.get("adx_max",         0.0))

    # IBS computation — vectorized. Guard against zero-range bars
    # (high == low; e.g. circuit-limit days) which would otherwise divide by zero.
    rng = (out["high"] - out["low"]).replace(0, pd.NA)
    ibs = ((out["close"] - out["low"]) / rng).fillna(0.5)   # neutral when range is 0
    ibs = ibs.clip(0.0, 1.0)
    out["ibs"] = ibs

    # Prior-bar IBS is what fires the signal (we trade on the open of the
    # next bar after observing today's close).
    prev = ibs.shift(1)

    long_entry  = prev < long_th
    short_entry = prev > short_th

    # Optional ADX filter — skip entries in strong trends
    if adx_max > 0:
        adx_period = int(getattr(params, "adx_period", 14))
        a = adx(out, period=adx_period)
        out["adx"] = a
        trend_ok = a < adx_max
        long_entry  &= trend_ok
        short_entry &= trend_ok

    # Hold state with band-based exits.
    state = pd.Series(0, index=out.index, dtype=int)
    s = 0
    for i in range(len(out)):
        ibs_i = ibs.iloc[i]
        if s == 0:
            if bool(long_entry.iloc[i]):
                s = 1
            elif bool(short_entry.iloc[i]):
                s = -1
        elif s == 1 and ibs_i > exit_lo:
            s = 0
        elif s == -1 and ibs_i < exit_hi:
            s = 0
        state.iloc[i] = s

    out["signal"] = state
    return out


def register(registry: dict, info: dict) -> None:
    registry["ibs_meanrev"] = _signal
    info["ibs_meanrev"] = (
        "IBS Mean-Reversion (§4.4)",
        "Fade extreme close-position bars. Long when close-near-low, short when "
        "close-near-high. Best in range-bound markets — pair with ADX filter.",
    )
