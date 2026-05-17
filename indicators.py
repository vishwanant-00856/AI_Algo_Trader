"""Pure indicator functions on OHLCV DataFrames. No I/O."""
from __future__ import annotations
import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = ema(series, fast) - ema(series, slow)
    sig = ema(macd_line, signal)
    return pd.DataFrame({"macd": macd_line, "signal": sig, "hist": macd_line - sig})


def bollinger(series: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    mid = sma(series, window)
    std = series.rolling(window).std()
    return pd.DataFrame({"bb_mid": mid, "bb_upper": mid + n_std * std, "bb_lower": mid - n_std * std})


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index. Values < 20 = no trend, > 25 = strong trend."""
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_s = tr.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_s
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP — resets each trading day. Falls back to a
    typical-price expanding mean when volume is degenerate (e.g., NIFTY index
    where volume is 0). The fallback is essentially a TWAP, which still gives
    a usable mean-reversion anchor.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3
    days = pd.Series(df.index.date, index=df.index)
    grp = (days != days.shift(1)).cumsum()

    if df["volume"].sum() == 0:
        return typical.groupby(grp).expanding().mean().reset_index(level=0, drop=True)

    pv = typical * df["volume"]
    cum_pv = pv.groupby(grp).cumsum()
    cum_v = df["volume"].groupby(grp).cumsum().replace(0, np.nan)
    out = (cum_pv / cum_v).fillna(method="ffill")
    # If any session had zero volume, backfill with TWAP for those bars.
    twap = typical.groupby(grp).expanding().mean().reset_index(level=0, drop=True)
    return out.fillna(twap)


def donchian(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Donchian channel: highest high / lowest low over `period` bars,
    excluding the current bar (use shift(1) so signals are forward-only).
    """
    upper = df["high"].shift(1).rolling(period).max()
    lower = df["low"].shift(1).rolling(period).min()
    mid = (upper + lower) / 2
    return pd.DataFrame({"donch_upper": upper, "donch_lower": lower, "donch_mid": mid})


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Returns df with 'st' (line) and 'st_dir' (+1 long / -1 short) columns."""
    hl2 = (df["high"] + df["low"]) / 2
    a = atr(df, period)
    upper = hl2 + multiplier * a
    lower = hl2 - multiplier * a

    final_upper = upper.copy()
    final_lower = lower.copy()
    fu = final_upper.values
    fl = final_lower.values
    close = df["close"].values
    dirn = np.zeros(len(df))
    line = np.zeros(len(df))

    dirn[0] = 1
    line[0] = fl[0]
    for i in range(1, len(df)):
        if close[i] > fu[i - 1]:
            dirn[i] = 1
        elif close[i] < fl[i - 1]:
            dirn[i] = -1
        else:
            dirn[i] = dirn[i - 1]
            if dirn[i] == 1 and fl[i] < fl[i - 1]:
                fl[i] = fl[i - 1]
            if dirn[i] == -1 and fu[i] > fu[i - 1]:
                fu[i] = fu[i - 1]
        line[i] = fl[i] if dirn[i] == 1 else fu[i]

    out = df.copy()
    out["st"] = line
    out["st_dir"] = dirn.astype(int)
    return out
