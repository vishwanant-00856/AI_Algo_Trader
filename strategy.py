"""Pure signal generation. Same code drives backtest and live.

A `signal` is the *intended position* on the underlying as of a bar's close:
  +1 = long  (buy CE in live), -1 = short (buy PE), 0 = flat.

Add new strategies by extending `STRATEGY_REGISTRY` — each entry maps a name
to a signal-generation callable taking (ohlcv_df, params) -> Series of signals.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from indicators import ema, rsi, macd, bollinger, supertrend, adx as adx_ind, vwap, donchian


@dataclass
class StrategyParams:
    kind: str = "ema_cross"
    # EMA crossover
    ema_fast: int = 9
    ema_slow: int = 21
    # Supertrend
    st_period: int = 10
    st_multiplier: float = 3.0
    # RSI mean reversion
    rsi_period: int = 14
    rsi_oversold: int = 30
    rsi_overbought: int = 70
    # MACD
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    # Bollinger breakout
    bb_window: int = 20
    bb_std: float = 2.0
    # chart_option (wraps another strategy + applies option-data layer)
    inner_kind: str = "ema_cross"      # underlying chart signal
    target_delta: float = 0.45          # strike-by-delta selection
    max_iv_rank: float = 80.0           # skip live entries above this IV rank
    min_pcr: float = 0.5                # PCR sanity band
    max_pcr: float = 1.8
    # ORB (Opening Range Breakout)
    orb_range_min: int = 15
    # VWAP pullback
    vwap_slope_window: int = 5     # bars used to measure VWAP slope
    vwap_band_pct: float = 0.10    # "touched VWAP" tolerance, % of price
    # Donchian breakout
    donch_period: int = 20
    # ADX trend-strength gate (0 disables). Applied universally to all strategies.
    adx_period: int = 14
    adx_min: float = 0.0
    # Volatility filter (applied in backtest engine, not in signal generation).
    # Skip new entries when the volatility percentile rank falls outside
    # [vol_min_pct, vol_max_pct] of the recent `vol_lookback` bars.
    vol_filter_enabled: bool = False
    vol_min_pct: float = 0.0          # 0 disables lower gate
    vol_max_pct: float = 90.0         # skip when above (avoid IV crush after spike)
    vol_lookback: int = 200
    vol_use_garch: bool = False        # else use realized vol (faster)
    # Regime filter — only enter when the HMM-classified regime is in the
    # allowed list. Empty list = no filter.
    regime_filter_enabled: bool = False
    allowed_regimes: tuple = ()        # subset of: bull_trend, bear_trend, chop, stress
    regime_n_states: int = 4
    # Plugin-defined parameters. Plugins can declare their own sliders in a
    # PARAMS list; their current values land here keyed by param name.
    # Access in plugin signal functions via params.custom_params.get("foo", default).
    custom_params: dict = field(default_factory=dict)
    # Phase-3 (paper Chapter 2): which option recipe to execute when a
    # signal fires. Defaults to "naked_atm" (legacy single-leg). Other
    # values from option_strategies.RECIPES override the open-position
    # behavior to a multi-leg structure. See option_strategies.py.
    option_recipe: str = "naked_atm"


def _ema_cross(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    f = ema(df["close"], p.ema_fast)
    s = ema(df["close"], p.ema_slow)
    sig = (f > s).astype(int) - (f < s).astype(int)
    out = df.copy()
    out["ema_fast"] = f
    out["ema_slow"] = s
    out["signal"] = sig
    return out


def _supertrend(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    out = supertrend(df, p.st_period, p.st_multiplier)
    out["signal"] = out["st_dir"]
    return out


def _rsi_meanrev(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Mean reversion: long when RSI is oversold, short when overbought.

    Holds the position until RSI crosses back to neutral (50). This generates
    fewer trades than EMA cross and tends to be more reliable in range-bound
    markets but bleeds in trends.
    """
    r = rsi(df["close"], p.rsi_period)
    sig = pd.Series(0, index=df.index, dtype=int)
    state = 0
    for i, val in enumerate(r):
        if state == 0:
            if val < p.rsi_oversold:
                state = 1
            elif val > p.rsi_overbought:
                state = -1
        elif state == 1 and val > 50:
            state = 0
        elif state == -1 and val < 50:
            state = 0
        sig.iloc[i] = state
    out = df.copy()
    out["rsi"] = r
    out["signal"] = sig
    return out


def _macd_cross(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    m = macd(df["close"], p.macd_fast, p.macd_slow, p.macd_signal)
    sig = (m["macd"] > m["signal"]).astype(int) - (m["macd"] < m["signal"]).astype(int)
    out = df.copy()
    out["macd"] = m["macd"]
    out["macd_signal"] = m["signal"]
    out["macd_hist"] = m["hist"]
    out["signal"] = sig
    return out


def _bollinger_breakout(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Breakout: long on close > upper band, short on close < lower band.
    Exits when price returns to the mid-band.
    """
    b = bollinger(df["close"], p.bb_window, p.bb_std)
    sig = pd.Series(0, index=df.index, dtype=int)
    state = 0
    for i in range(len(df)):
        c = df["close"].iloc[i]
        u, m, l = b["bb_upper"].iloc[i], b["bb_mid"].iloc[i], b["bb_lower"].iloc[i]
        if pd.isna(u):
            sig.iloc[i] = 0
            continue
        if state == 0:
            if c > u:
                state = 1
            elif c < l:
                state = -1
        elif state == 1 and c < m:
            state = 0
        elif state == -1 and c > m:
            state = 0
        sig.iloc[i] = state
    out = df.copy()
    out["bb_upper"] = b["bb_upper"]
    out["bb_mid"] = b["bb_mid"]
    out["bb_lower"] = b["bb_lower"]
    out["signal"] = sig
    return out


def _vwap_pullback(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Buy CE on retest of rising VWAP, buy PE on retest of falling VWAP.

    Logic:
      VWAP rising  -> wait for price to pull back to VWAP -> long on bounce.
      VWAP falling -> wait for price to rally to VWAP -> short on rejection.
      Hold until VWAP slope reverses or price closes far past VWAP on the
      opposite side (3x band).
    """
    out = df.copy()
    v = vwap(df)
    out["vwap"] = v
    slope = v - v.shift(p.vwap_slope_window)
    band = v * p.vwap_band_pct / 100  # tolerance for "touched VWAP"

    sig = pd.Series(0, index=df.index, dtype=int)
    state = 0
    primed_long = False    # price came down to VWAP from above (uptrend)
    primed_short = False   # price came up to VWAP from below (downtrend)

    for i in range(len(df)):
        c = float(df["close"].iloc[i])
        h = float(df["high"].iloc[i])
        l = float(df["low"].iloc[i])
        vw = v.iloc[i]
        sl = slope.iloc[i]
        b = band.iloc[i] if pd.notna(band.iloc[i]) else 0
        if pd.isna(vw) or pd.isna(sl):
            sig.iloc[i] = state
            continue

        rising = sl > 0
        falling = sl < 0

        # Re-arm priming based on current trend
        if rising and l <= vw + b:
            primed_long = True
        if falling and h >= vw - b:
            primed_short = True

        if state == 0:
            if rising and primed_long and c > vw:
                state = 1
                primed_long = False
            elif falling and primed_short and c < vw:
                state = -1
                primed_short = False
        elif state == 1:
            # Exit long when slope flips OR price closes well below VWAP
            if not rising or c < vw - 3 * b:
                state = 0
        elif state == -1:
            if not falling or c > vw + 3 * b:
                state = 0

        sig.iloc[i] = state

    out["signal"] = sig
    return out


def _donchian_breakout(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Turtle-style breakout. Long when close exceeds the prior N-bar high,
    short when close pierces the prior N-bar low. Exits when price returns
    to the channel midpoint.
    """
    d = donchian(df, p.donch_period)
    out = df.copy()
    out["donch_upper"] = d["donch_upper"]
    out["donch_lower"] = d["donch_lower"]
    out["donch_mid"] = d["donch_mid"]

    sig = pd.Series(0, index=df.index, dtype=int)
    state = 0
    for i in range(len(df)):
        c = float(df["close"].iloc[i])
        u, m, lw = d["donch_upper"].iloc[i], d["donch_mid"].iloc[i], d["donch_lower"].iloc[i]
        if pd.isna(u):
            sig.iloc[i] = 0
            continue
        if state == 0:
            if c > u:
                state = 1
            elif c < lw:
                state = -1
        elif state == 1 and c < m:
            state = 0
        elif state == -1 and c > m:
            state = 0
        sig.iloc[i] = state
    out["signal"] = sig
    return out


def _orb(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Opening Range Breakout. For each session, mark high/low of the first
    `orb_range_min` minutes; signal +1 on close > range_high, -1 on close <
    range_low. Position is held until opposite breakout or session end.

    Designed for intraday index trading (NIFTY/BANKNIFTY/SENSEX).
    """
    out = df.copy()
    out["orb_high"] = np.nan
    out["orb_low"] = np.nan
    out["signal"] = 0

    # Group by session (date). The first bar of the session sets the clock;
    # range ends `orb_range_min` minutes after that bar's timestamp.
    if df.empty:
        return out

    dates = pd.Series(df.index.date, index=df.index)
    for dt, day_idx in dates.groupby(dates).groups.items():
        day = df.loc[day_idx]
        if len(day) < 2:
            continue
        range_end = day.index[0] + pd.Timedelta(minutes=p.orb_range_min)
        range_bars = day[day.index < range_end]
        if range_bars.empty:
            continue
        rh = float(range_bars["high"].max())
        rl = float(range_bars["low"].min())
        out.loc[day_idx, "orb_high"] = rh
        out.loc[day_idx, "orb_low"] = rl

        state = 0
        for ts, row in day.iterrows():
            if ts < range_end:
                out.at[ts, "signal"] = 0
                continue
            close = float(row["close"])
            if state == 0:
                if close > rh:
                    state = 1
                elif close < rl:
                    state = -1
            elif state == 1 and close < rl:
                state = -1
            elif state == -1 and close > rh:
                state = 1
            out.at[ts, "signal"] = state
    return out


def _chart_option(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Wrapper: takes another chart strategy's signal as-is. The option-data
    layer (delta-based strike pick, IV/PCR gates) is applied at execution time
    in the backtest engine and live executor — this function just forwards.
    """
    inner = StrategyParams(**{**p.__dict__, "kind": p.inner_kind})
    fn = STRATEGY_REGISTRY.get(p.inner_kind)
    if fn is None or p.inner_kind == "chart_option":
        raise ValueError(f"chart_option needs a valid inner_kind (got {p.inner_kind!r})")
    return fn(df, inner)


STRATEGY_REGISTRY: dict[str, Callable[[pd.DataFrame, StrategyParams], pd.DataFrame]] = {
    "ema_cross": _ema_cross,
    "supertrend": _supertrend,
    "rsi_meanrev": _rsi_meanrev,
    "macd_cross": _macd_cross,
    "bollinger_breakout": _bollinger_breakout,
    "donchian_breakout": _donchian_breakout,
    "vwap_pullback": _vwap_pullback,
    "orb": _orb,
    "chart_option": _chart_option,
}

# Short title + hint shown next to each strategy in the dashboard sidebar.
# Plugins can add their own entries via the register() function.
STRATEGY_INFO: dict[str, tuple[str, str]] = {
    "ema_cross": ("Trend: fast EMA crosses slow EMA",
                  "Many false signals on chop. Pair with ADX > 25 for cleaner entries."),
    "supertrend": ("Trend: ATR-based directional channel",
                   "Slow to flip; whipsaw-resistant. Good with trend-following only."),
    "rsi_meanrev": ("Mean reversion: RSI extremes",
                    "Range-bound markets only. Bleeds in trends — use chop regime gate."),
    "macd_cross": ("Trend: MACD line vs signal line",
                   "Smoother than EMA, slower entries. Good for higher timeframes."),
    "bollinger_breakout": ("Volatility breakout: close above/below bands",
                           "Catches expansion moves. Whipsaws in low-vol periods."),
    "donchian_breakout": ("Trend: N-bar high/low breakout (Turtle-style)",
                          "Simple and robust. Best on trending instruments."),
    "vwap_pullback": ("Mean reversion: retest of rising/falling VWAP",
                      "Captures institutional flow. Needs real volume — futures > index."),
    "orb": ("Intraday: Opening Range Breakout (first N min high/low)",
            "Classic NIFTY intraday. Pairs well with time + ADX filters."),
    "chart_option": ("Wrapper: any chart strategy + delta-based strike + IV/PCR gates",
                     "Use 'inner_kind' to pick the underlying signal. Lower delta = more leverage."),
}

# Auto-discover and load any user-written strategy plugins.
# This must happen AFTER STRATEGY_REGISTRY and STRATEGY_INFO are defined,
# so plugins can write into them without circular import problems.
try:
    from custom_strategies import load_all as _load_custom_strategies
    from custom_strategies import PLUGIN_PARAMS, PLUGIN_SWEEP_AXES
    _loaded_plugins = _load_custom_strategies(STRATEGY_REGISTRY, STRATEGY_INFO)
except ImportError:
    _loaded_plugins = []
    PLUGIN_PARAMS: dict[str, list] = {}
    PLUGIN_SWEEP_AXES: dict[str, list] = {}


def list_strategies() -> list[str]:
    return list(STRATEGY_REGISTRY.keys())


def generate_signals(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    fn = STRATEGY_REGISTRY.get(p.kind)
    if fn is None:
        raise ValueError(f"unknown strategy: {p.kind!r}. Available: {list_strategies()}")
    out = fn(df, p)

    # Universal warm-up: zero out signals until indicators stabilize.
    warmup = max(p.ema_slow, p.st_period, p.rsi_period, p.macd_slow, p.bb_window,
                 p.adx_period, p.donch_period, p.vwap_slope_window) + 1
    out.loc[out.index[:warmup], "signal"] = 0

    # ADX trend-strength gate: only trade when trend is strong enough.
    if p.adx_min > 0:
        out["adx"] = adx_ind(out, p.adx_period)
        out.loc[out["adx"] < p.adx_min, "signal"] = 0
    else:
        out["adx"] = adx_ind(out, p.adx_period)

    out["signal"] = out["signal"].astype(int)
    return out


def detect_transitions(signals: pd.Series) -> pd.Series:
    """Non-zero values mark a position change to the value shown."""
    prev = signals.shift(1).fillna(0).astype(int)
    return signals.where(signals != prev, 0).astype(int)
