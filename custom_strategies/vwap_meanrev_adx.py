# strategy: vwap_meanrev_adx.py
"""VWAP mean-reversion with ADX trend filter and RSI confirmation."""
from __future__ import annotations
import pandas as pd
from indicators import vwap, adx, rsi

PARAMS = [
    {
        "name": "adx_threshold",
        "label": "ADX Threshold (range filter)",
        "type": "float",
        "default": 25.0,
        "min": 15.0,
        "max": 40.0,
        "step": 1.0,
        "help": "Only trade when ADX is below this — filters out strong trends",
    },
    {
        "name": "rsi_long_max",
        "label": "RSI Long Entry Max",
        "type": "float",
        "default": 45.0,
        "min": 30.0,
        "max": 55.0,
        "step": 1.0,
        "help": "Enter long only when RSI is below this (confirms oversold dip)",
    },
    {
        "name": "rsi_short_min",
        "label": "RSI Short Entry Min",
        "type": "float",
        "default": 55.0,
        "min": 45.0,
        "max": 70.0,
        "step": 1.0,
        "help": "Enter short only when RSI is above this (confirms overbought pop)",
    },
]

SWEEP_AXES = [
    {
        "label": "ADX Period",
        "name": "adx_period",
        "type": "int",
        "lo": 7,
        "hi": 28,
        "default_range": (10, 20),
        "step": 2,
    },
    {
        "label": "RSI Period",
        "name": "rsi_period",
        "type": "int",
        "lo": 5,
        "hi": 21,
        "default_range": (7, 14),
        "step": 2,
    },
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()

    # ── Indicator computation ────────────────────────────────────────────────
    adx_period = getattr(params, "adx_period", 14)
    rsi_period = getattr(params, "rsi_period", 14)

    adx_threshold = params.custom_params.get("adx_threshold", 25.0)
    rsi_long_max  = params.custom_params.get("rsi_long_max",  45.0)
    rsi_short_min = params.custom_params.get("rsi_short_min", 55.0)

    out["_vwap"]  = vwap(out)
    out["_rsi"]   = rsi(out["close"], period=rsi_period)
    out["_adx"]   = adx(out, period=adx_period)

    # ── VWAP cross flags ─────────────────────────────────────────────────────
    above_vwap      = out["close"] > out["_vwap"]
    cross_up         = above_vwap & ~above_vwap.shift(1).fillna(False)   # just crossed above
    cross_down       = ~above_vwap & above_vwap.shift(1).fillna(True)    # just crossed below

    # ── Filter conditions ────────────────────────────────────────────────────
    range_regime     = out["_adx"] < adx_threshold
    rsi_long_ok      = out["_rsi"] < rsi_long_max
    rsi_short_ok     = out["_rsi"] > rsi_short_min

    # ── Signal assembly ──────────────────────────────────────────────────────
    sig = pd.Series(0, index=out.index, dtype=int)

    sig[cross_up   & range_regime & rsi_long_ok]  =  1   # long  → buy CE
    sig[cross_down & range_regime & rsi_short_ok] = -1   # short → buy PE

    out["signal"] = sig
    return out


def register(registry: dict, info: dict) -> None:
    registry["vwap_meanrev_adx"] = _signal
    info["vwap_meanrev_adx"] = (
        "VWAP MeanRev+ADX",
        "Fade VWAP deviations in range-bound sessions; ADX+RSI gated",
    )