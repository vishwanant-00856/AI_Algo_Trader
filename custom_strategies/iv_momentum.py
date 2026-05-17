"""Implied-Volatility Momentum (price-derived proxy) — Kakushadze & Serur §3.5.

Paper's premise: stocks with larger increases in CALL implied volatility
over the previous month tend to OUTPERFORM; larger increases in PUT
implied volatility tend to UNDERPERFORM. Conceptually this captures
where speculative demand is concentrated — rising call IV = upside
demand; rising put IV = downside hedging.

We can't pull historical option-chain IV from Groww (the API exposes the
current chain only, not a time series), so this plugin uses a fully
price-derived proxy that captures the same intuition:

    bull_vol[t] = mean(high - low) over the last N bars where close > open
    bear_vol[t] = mean(high - low) over the last N bars where close < open
    skew[t]     = (bull_vol - bear_vol) / (bull_vol + bear_vol)   in [-1, 1]
    momentum[t] = skew[t] - skew[t - M]

    long  when momentum > +threshold   (bullish volatility rising faster — call-IV proxy)
    short when momentum < -threshold   (bearish volatility rising faster — put-IV proxy)

This stays self-contained: works identically in backtest and live, no
extra API calls, no IV cache to maintain.

The accuracy vs. true IV momentum is partial — price-action skew is a
genuine but lossy proxy for option-side activity. Treat the signals as
"this is what the paper's IV momentum WOULD say if we had the IV data
to compute it". Strong-vol-skew bars often precede directional follow-
through, which is the effect the paper documents.
"""
from __future__ import annotations

import pandas as pd


PARAMS = [
    {
        "name": "vol_window",
        "label": "Vol window N (bars)",
        "type": "int",
        "default": 30, "min": 10, "max": 120, "step": 5,
        "help": "Bars used to estimate bull-vol and bear-vol. "
                "On 5m, 30 bars ≈ 2.5 hours.",
    },
    {
        "name": "momentum_lag",
        "label": "Momentum lookback M (bars)",
        "type": "int",
        "default": 20, "min": 5, "max": 60, "step": 5,
        "help": "Compare today's vol-skew to M bars ago. Higher = slower, "
                "more confirmed signal. Lower = more responsive.",
    },
    {
        "name": "threshold",
        "label": "Momentum threshold",
        "type": "float",
        "default": 0.15, "min": 0.05, "max": 0.50, "step": 0.05,
        "help": "Skew-momentum magnitude required to fire a signal. "
                "Higher = more selective; fewer but cleaner trades.",
    },
    {
        "name": "use_body_range",
        "label": "Use body range instead of full HL",
        "type": "bool",
        "default": False,
        "help": "Body range = |close - open|. Full HL includes wicks. "
                "Body range is stricter (filters out indecision wicks).",
    },
]

SWEEP_AXES = [
    {"label": "Vol window N",   "name": "vol_window",     "type": "int",
     "lo": 10, "hi": 120, "default_range": (20, 50),  "step": 5,  "kind": "custom"},
    {"label": "Momentum lag M", "name": "momentum_lag",   "type": "int",
     "lo": 5,  "hi": 60,  "default_range": (10, 30),  "step": 5,  "kind": "custom"},
    {"label": "Threshold",      "name": "threshold",      "type": "float",
     "lo": 0.05, "hi": 0.50, "default_range": (0.10, 0.25), "step": 0.05, "kind": "custom"},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    N         = int(params.custom_params.get("vol_window",   30))
    M         = int(params.custom_params.get("momentum_lag", 20))
    threshold = float(params.custom_params.get("threshold",  0.15))
    body_mode = bool(params.custom_params.get("use_body_range", False))

    if body_mode:
        bar_range = (out["close"] - out["open"]).abs()
    else:
        bar_range = out["high"] - out["low"]

    up_mask   = out["close"] > out["open"]
    down_mask = out["close"] < out["open"]

    # Separately track rolling vol of up-bars vs down-bars.
    # `.where(mask, 0)` zeros out the wrong-direction bars so their range
    # doesn't contaminate the rolling mean of the other direction.
    bull_vol = bar_range.where(up_mask,   0.0).rolling(N).mean()
    bear_vol = bar_range.where(down_mask, 0.0).rolling(N).mean()

    # Volatility-skew score in [-1, 1]:
    # +1 = all upside vol, -1 = all downside vol, 0 = balanced.
    denom = (bull_vol + bear_vol).replace(0, pd.NA)
    skew = ((bull_vol - bear_vol) / denom).fillna(0.0)

    # Momentum of the skew — change vs. M bars ago.
    skew_mom = skew - skew.shift(M)

    sig = pd.Series(0, index=out.index, dtype=int)
    sig[skew_mom >  threshold] =  1   # call-IV proxy momentum positive → long
    sig[skew_mom < -threshold] = -1   # put-IV proxy momentum positive → short

    # Expose computed series so the Chart tab can overlay them.
    out["iv_bull_vol"] = bull_vol
    out["iv_bear_vol"] = bear_vol
    out["iv_skew"]     = skew
    out["iv_skew_mom"] = skew_mom
    out["signal"]      = sig
    return out


def register(registry: dict, info: dict) -> None:
    registry["iv_momentum"] = _signal
    info["iv_momentum"] = (
        "IV Momentum proxy (§3.5)",
        "Price-derived proxy for option IV momentum. Long when bullish-bar "
        "vol is accelerating; short when bearish-bar vol is accelerating.",
    )
