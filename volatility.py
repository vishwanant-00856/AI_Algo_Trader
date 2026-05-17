"""Volatility forecasting and regime filtering.

Two paths to a per-bar volatility estimate:
  1. GARCH(1,1) — fits arch model to log returns, returns conditional vol.
     Slightly more responsive to volatility clustering. Slow to fit; we cache
     the in-sample conditional volatility and use that as a proxy for
     1-step-ahead forecasts (good enough for filter use).
  2. Rolling realized vol — log-return rolling std × sqrt(annualization).
     Fallback when arch isn't installed or fit fails. Often nearly as good
     for filter purposes.

The "vol percentile" turns a vol series into a 0-100 rank within a recent
lookback window — robust to absolute scale shifts across symbols and periods.
"""
from __future__ import annotations
import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).fillna(0)


def realized_vol(close: pd.Series, window: int = 20, annualize: bool = False) -> pd.Series:
    """Rolling std of log returns. Set annualize=False for raw bar-level vol."""
    rets = log_returns(close)
    rv = rets.rolling(window).std()
    if annualize:
        rv = rv * np.sqrt(252 * (1 if window <= 24 else 1))
    return rv.bfill().fillna(0)


def garch_conditional_vol(close: pd.Series, p: int = 1, q: int = 1,
                          mean_model: str = "Zero") -> pd.Series:
    """Fit GARCH(p, q) on log returns; return conditional vol (in-sample).

    Falls back to realized_vol if arch isn't installed or the fit fails.
    Returns are scaled by 100 for numerical stability per arch convention.
    """
    if not HAS_ARCH:
        log.warning("arch not installed; falling back to realized_vol")
        return realized_vol(close, window=20)

    rets = log_returns(close).dropna() * 100
    if len(rets) < 50:
        return realized_vol(close, window=20)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = arch_model(rets, mean=mean_model, vol="GARCH", p=p, q=q,
                               rescale=False)
            res = model.fit(disp="off", show_warning=False)
        cond_vol = res.conditional_volatility / 100  # back to original scale
        # Re-align to original close index (returns dropped first NaN)
        out = pd.Series(np.nan, index=close.index)
        out.loc[cond_vol.index] = cond_vol.values
        return out.bfill().ffill().fillna(0)
    except Exception as e:
        log.warning("GARCH fit failed (%s); falling back to realized_vol", e)
        return realized_vol(close, window=20)


def vol_percentile(vol: pd.Series, lookback: int = 200) -> pd.Series:
    """Rolling percentile rank in [0, 100] over a `lookback` window.

    e.g., 95 means "today's vol is at the 95th percentile of the last
    `lookback` bars" — i.e., abnormally high.
    """
    def rank_pct(window: np.ndarray) -> float:
        if len(window) < 2 or np.isnan(window[-1]):
            return np.nan
        valid = window[~np.isnan(window)]
        if len(valid) < 2:
            return np.nan
        rank = (valid < window[-1]).sum() / len(valid)
        return float(rank * 100)

    return vol.rolling(lookback, min_periods=20).apply(rank_pct, raw=True).fillna(50.0)
