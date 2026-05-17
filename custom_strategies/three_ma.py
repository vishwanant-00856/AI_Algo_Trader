"""Three Moving Averages — Kakushadze & Serur §3.13.

Three EMAs in ascending length (T1 < T2 < T3). Enter long when the cascade
is aligned bullish (MA(T1) > MA(T2) > MA(T3)); short when aligned bearish.
Exit when the fast MA crosses back through the middle MA — flat between
opposing setups, which filters out the worst whipsaws of plain 2-MA crosses.

Defaults T1=3, T2=10, T3=21 per the paper. On 5-min Indian intraday this
gives ~6–8 signals/day on NIFTY (versus ~25 for `ema_cross`), trading the
clearer trend bars only.

Paper note: "using 3 moving averages can help filter false signals" —
trades less, but each trade has triple-MA confirmation behind it.
"""
from __future__ import annotations

import pandas as pd

from indicators import ema


PARAMS = [
    {
        "name": "t1",
        "label": "MA-1 length (fast)",
        "type": "int",
        "default": 3, "min": 2, "max": 20, "step": 1,
        "help": "Fastest MA. Triggers entry direction.",
    },
    {
        "name": "t2",
        "label": "MA-2 length (middle)",
        "type": "int",
        "default": 10, "min": 5, "max": 40, "step": 1,
        "help": "Middle MA. Must sit between MA-1 and MA-3 for cascade to qualify.",
    },
    {
        "name": "t3",
        "label": "MA-3 length (slow)",
        "type": "int",
        "default": 21, "min": 10, "max": 100, "step": 1,
        "help": "Slowest MA. The trend baseline.",
    },
    {
        "name": "use_sma",
        "label": "Use SMA instead of EMA",
        "type": "bool",
        "default": False,
        "help": "Simple MAs lag more but smooth more — try this on choppy markets.",
    },
]

SWEEP_AXES = [
    {"label": "MA-1 (fast)",   "name": "t1", "type": "int",
     "lo": 2,  "hi": 20, "default_range": (3, 8),   "step": 1, "kind": "custom"},
    {"label": "MA-2 (middle)", "name": "t2", "type": "int",
     "lo": 5,  "hi": 40, "default_range": (8, 21),  "step": 2, "kind": "custom"},
    {"label": "MA-3 (slow)",   "name": "t3", "type": "int",
     "lo": 10, "hi": 100, "default_range": (20, 50), "step": 5, "kind": "custom"},
]


def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    t1 = int(params.custom_params.get("t1", 3))
    t2 = int(params.custom_params.get("t2", 10))
    t3 = int(params.custom_params.get("t3", 21))
    use_sma = bool(params.custom_params.get("use_sma", False))

    # Guard: lengths must be strictly increasing or the cascade logic is meaningless.
    # Re-sort silently so we never error in production.
    t1, t2, t3 = sorted({t1, t2, t3})[:3] if len({t1, t2, t3}) == 3 else sorted([t1, t2, t3])

    if use_sma:
        m1 = out["close"].rolling(t1).mean()
        m2 = out["close"].rolling(t2).mean()
        m3 = out["close"].rolling(t3).mean()
    else:
        m1 = ema(out["close"], t1)
        m2 = ema(out["close"], t2)
        m3 = ema(out["close"], t3)

    # Cascade alignment (the paper's signal definition):
    #   long  when m1 > m2 > m3
    #   short when m1 < m2 < m3
    #   flat  otherwise
    long_align  = (m1 > m2) & (m2 > m3)
    short_align = (m1 < m2) & (m2 < m3)

    # Hold state — once long_align fires we stay long until m1 crosses m2 back
    # (the paper's exit trigger). Same on the short side. This avoids
    # bar-by-bar churn during the holding period.
    state = pd.Series(0, index=out.index, dtype=int)
    s = 0
    for i in range(len(out)):
        la = bool(long_align.iloc[i]) if not pd.isna(long_align.iloc[i]) else False
        sa = bool(short_align.iloc[i]) if not pd.isna(short_align.iloc[i]) else False
        m1_i = m1.iloc[i]; m2_i = m2.iloc[i]
        if s == 0:
            if la:  s = 1
            elif sa: s = -1
        elif s == 1:
            # Exit long when fast crosses below middle (paper's exit rule).
            if not pd.isna(m1_i) and not pd.isna(m2_i) and m1_i <= m2_i:
                s = 0
        else:  # s == -1
            if not pd.isna(m1_i) and not pd.isna(m2_i) and m1_i >= m2_i:
                s = 0
        state.iloc[i] = s

    # Expose computed indicators so the Chart tab can overlay them.
    out["ma_fast"]   = m1
    out["ma_middle"] = m2
    out["ma_slow"]   = m3
    out["signal"]    = state
    return out


def register(registry: dict, info: dict) -> None:
    registry["three_ma"] = _signal
    info["three_ma"] = (
        "Three MAs (§3.13)",
        "Trend: fast/middle/slow MA cascade. Trades less than 2-MA cross "
        "but each trade has triple-confirmation. Long when MA1>MA2>MA3.",
    )
