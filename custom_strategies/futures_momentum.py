"""Vol-Scaled Futures Trend-Following — Kakushadze & Serur §10.4.

The paper's signal definition for futures momentum:

    σ_T  = realized volatility over the last T bars
    R_T  = cumulative return over the last T bars (close/close-T - 1)
    raw  = sign(R_T) / σ_T
    sig  = tanh(R_T / κ)        # smoothed version, paper's footnote

The tanh smoothing matters: with plain `sign(R_T)` the signal flips
chatter near zero (R_T = +0.0001 → +1, R_T = -0.0001 → -1, on consecutive
bars). `tanh(R_T / κ)` is monotonically increasing through zero, so the
signal grows continuously with the return magnitude and only fully
saturates at +1/-1 when |R_T| >> κ.

We threshold the smoothed signal at ±0.5 to produce the final +1 / -1 / 0
discrete signal that our backtest engine expects. So small moves stay
flat; only meaningful trends fire.

Works on intraday index futures (NIFTYFUT / BANKNIFTYFUT) and equity
futures. Useful as a complement to the EMA cross — the EMA cross fires
on lots of micro-trends; this one only fires when trend strength is real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from volatility import realized_vol


PARAMS = [
    {
        "name": "lookback",
        "label": "Lookback (bars)",
        "type": "int",
        "default": 40, "min": 10, "max": 240, "step": 5,
        "help": "Bars for both the return and the volatility window. "
                "On 5m, 40 bars ≈ half a session.",
    },
    {
        "name": "kappa_mult",
        "label": "Smoothing κ (× σ_T)",
        "type": "float",
        "default": 1.0, "min": 0.25, "max": 3.0, "step": 0.25,
        "help": "Width of the tanh smoother. Higher = more 'gradient', less "
                "extreme signal until move is big. 1.0 = saturate at ±σ_T.",
    },
    {
        "name": "threshold",
        "label": "Signal threshold",
        "type": "float",
        "default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05,
        "help": "Convert tanh-smoothed continuous signal to ±1/0 at this cutoff. "
                "Lower = more sensitive (more trades); higher = stricter.",
    },
    {
        "name": "min_vol_floor_pct",
        "label": "Min vol floor (% of mean price)",
        "type": "float",
        "default": 0.05, "min": 0.01, "max": 1.0, "step": 0.01,
        "help": "Guard against division-by-near-zero σ during ultra-quiet bars. "
                "Floors σ_T at this %% of mean price.",
    },
]

SWEEP_AXES = [
    {"label": "Lookback",  "name": "lookback",  "type": "int",
     "lo": 10, "hi": 240, "default_range": (20, 80), "step": 10, "kind": "custom"},
    {"label": "Threshold", "name": "threshold", "type": "float",
     "lo": 0.1, "hi": 0.9, "default_range": (0.3, 0.7), "step": 0.05, "kind": "custom"},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    T          = int(params.custom_params.get("lookback", 40))
    kappa_mult = float(params.custom_params.get("kappa_mult", 1.0))
    threshold  = float(params.custom_params.get("threshold", 0.5))
    vol_floor  = float(params.custom_params.get("min_vol_floor_pct", 0.05)) / 100.0

    close = out["close"]

    # T-bar cumulative return
    r_t = close / close.shift(T) - 1.0

    # T-bar realized vol (uses our existing volatility.py helper).
    # realized_vol returns annualized stdev of log returns; we want the
    # raw stdev of price returns over the same window for unit-matching.
    log_ret = np.log(close / close.shift(1))
    sigma_t = log_ret.rolling(T).std()

    # Floor sigma to avoid division explosions
    mean_p = close.rolling(T).mean()
    sigma_floor = (mean_p * vol_floor) / mean_p  # already a fraction; equals vol_floor
    sigma_t = sigma_t.where(sigma_t > sigma_floor, sigma_floor)

    kappa = sigma_t * kappa_mult

    # tanh-smoothed continuous signal in [-1, +1]
    raw = (r_t / kappa).replace([np.inf, -np.inf], np.nan)
    smooth = np.tanh(raw.fillna(0.0))

    # Discretize to ±1/0 at threshold
    sig = pd.Series(0, index=out.index, dtype=int)
    sig[smooth >= threshold]  = 1
    sig[smooth <= -threshold] = -1

    # Expose the smoothed score for charting / debugging
    out["mom_score"]   = smooth
    out["mom_sigma"]   = sigma_t
    out["mom_return"]  = r_t
    out["signal"]      = sig
    return out


def register(registry: dict, info: dict) -> None:
    registry["futures_momentum"] = _signal
    info["futures_momentum"] = (
        "Futures Momentum, vol-scaled (§10.4)",
        "Trend signal = tanh(return / σ). Trades only when trend strength is "
        "high relative to volatility. Good for index futures.",
    )
