"""Pivot Points (Support & Resistance) — Kakushadze & Serur §3.14.

Daily Pivot, Resistance, and Support levels derived from the PRIOR
trading session's high/low/close:

    Pivot (P) = (PH + PL + PC) / 3
    R1        = 2P - PL
    S1        = 2P - PH

Signal: long when the current intraday close is above P, exit at R1
(or stop out at S1). Short when below P, exit at S1 (or stop out at R1).
This is the classic Indian intraday pivot playbook — anchored to the
prior session, recomputed each new trading day.

Variation (toggle below): use the previous BAR's HLC instead of the
previous SESSION's HLC. Bar-anchored pivots fire many more signals (one
per bar) and behave more like a Donchian-style breakout. Session-anchored
pivots fire at most a few times per session and are what the paper
intends.
"""
from __future__ import annotations

import pandas as pd


PARAMS = [
    {
        "name": "anchor",
        "label": "Pivot anchor",
        "type": "select",
        "default": "session",
        "options": ["session", "bar"],
        "help": "session = recompute pivot once per trading day from prior session's "
                "OHLC (paper default). bar = recompute every bar from previous bar's "
                "OHLC (more sensitive, more trades).",
    },
    {
        "name": "use_r2_s2",
        "label": "Use second-level R2/S2 as exits",
        "type": "bool",
        "default": False,
        "help": "Exit at R2/S2 (further out) instead of R1/S1. Bigger targets, "
                "fewer winning trades but larger when they win. "
                "R2 = P + (PH - PL); S2 = P - (PH - PL).",
    },
    {
        "name": "buffer_pct",
        "label": "Pivot crossover buffer (%)",
        "type": "float",
        "default": 0.05, "min": 0.0, "max": 0.50, "step": 0.05,
        "help": "Require close to be at least this %% beyond the pivot before "
                "firing. Filters out micro-touches at the pivot line. "
                "0.05 = 0.05%% (12 points on NIFTY at 24000).",
    },
]


def _compute_session_levels(df: pd.DataFrame) -> pd.DataFrame:
    """For each bar, return the previous session's pivot levels.

    Implementation: for each unique date in df, look at the prior date's
    high/low/close and propagate those levels forward to every bar of the
    current date. Vectorized — no Python loop over bars.
    """
    if df.empty:
        return pd.DataFrame(index=df.index,
                             columns=["pivot", "r1", "s1", "r2", "s2"], dtype=float)

    # Group by date
    dates = pd.Series(df.index.date, index=df.index, name="_date")
    daily_high  = df.groupby(dates)["high"].max()
    daily_low   = df.groupby(dates)["low"].min()
    daily_close = df.groupby(dates)["close"].last()

    # Prior-session OHLC (shift by 1 day)
    prev_high  = daily_high.shift(1)
    prev_low   = daily_low.shift(1)
    prev_close = daily_close.shift(1)

    p  = (prev_high + prev_low + prev_close) / 3.0
    r1 = 2 * p - prev_low
    s1 = 2 * p - prev_high
    rng = (prev_high - prev_low)
    r2 = p + rng
    s2 = p - rng

    # Map back to bars via the date key
    out = pd.DataFrame(index=df.index)
    out["pivot"] = dates.map(p)
    out["r1"]    = dates.map(r1)
    out["s1"]    = dates.map(s1)
    out["r2"]    = dates.map(r2)
    out["s2"]    = dates.map(s2)
    return out


def _compute_bar_levels(df: pd.DataFrame) -> pd.DataFrame:
    """For each bar, return pivot levels derived from the PREVIOUS bar's HLC.
    Much more sensitive than session-anchored — fires ~hourly on 5m bars."""
    p  = (df["high"].shift(1) + df["low"].shift(1) + df["close"].shift(1)) / 3.0
    r1 = 2 * p - df["low"].shift(1)
    s1 = 2 * p - df["high"].shift(1)
    rng = df["high"].shift(1) - df["low"].shift(1)
    r2 = p + rng
    s2 = p - rng
    return pd.DataFrame({"pivot": p, "r1": r1, "s1": s1, "r2": r2, "s2": s2},
                         index=df.index)


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    anchor      = str(params.custom_params.get("anchor", "session")).lower()
    use_far     = bool(params.custom_params.get("use_r2_s2", False))
    buffer_pct  = float(params.custom_params.get("buffer_pct", 0.05)) / 100.0

    levels = (_compute_session_levels(out) if anchor == "session"
                else _compute_bar_levels(out))
    out["pivot"] = levels["pivot"]
    out["r1"]    = levels["r1"]
    out["s1"]    = levels["s1"]
    out["r2"]    = levels["r2"]
    out["s2"]    = levels["s2"]

    p  = levels["pivot"]
    r  = levels["r2"] if use_far else levels["r1"]
    s  = levels["s2"] if use_far else levels["s1"]

    buf = out["close"] * buffer_pct  # absolute buffer derived from price level

    # State machine: long above pivot (target R), short below pivot (target S).
    # Exit when price crosses the target OR pivot (we stop at the line).
    state = pd.Series(0, index=out.index, dtype=int)
    cur = 0
    for i in range(len(out)):
        close_i = out["close"].iloc[i]
        p_i = p.iloc[i]; r_i = r.iloc[i]; s_i = s.iloc[i]
        b_i = buf.iloc[i] if not pd.isna(buf.iloc[i]) else 0
        if pd.isna(p_i):
            state.iloc[i] = 0
            continue
        if cur == 0:
            if close_i > p_i + b_i:
                cur = 1
            elif close_i < p_i - b_i:
                cur = -1
        elif cur == 1:
            # Exit if price hit resistance target OR fell back through pivot
            if not pd.isna(r_i) and close_i >= r_i:
                cur = 0
            elif close_i < p_i - b_i:
                cur = 0
        else:  # cur == -1
            if not pd.isna(s_i) and close_i <= s_i:
                cur = 0
            elif close_i > p_i + b_i:
                cur = 0
        state.iloc[i] = cur

    out["signal"] = state
    return out


def register(registry: dict, info: dict) -> None:
    registry["pivot_points"] = _signal
    info["pivot_points"] = (
        "Pivot Points S/R (§3.14)",
        "Classic Indian intraday: Pivot = (H+L+C)/3 from prior session. "
        "Long above Pivot, exit at R1. Short below, exit at S1.",
    )
