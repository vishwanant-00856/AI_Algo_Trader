"""Black-Scholes pricing for synthetic option P&L during backtest.

Real option premiums aren't reliably available for deep history via Groww,
so we approximate the option leg by repricing it bar-by-bar against the
underlying using a fixed implied volatility. Override `iv` per backtest run.
"""
from __future__ import annotations
import math
from datetime import datetime

from scipy.stats import norm


def _years_to_expiry(now: datetime, expiry: datetime) -> float:
    seconds = max((expiry - now).total_seconds(), 0.0)
    return seconds / (365.25 * 24 * 3600)


def bs_price(spot: float, strike: float, t_years: float, iv: float, side: str, r: float = 0.065) -> float:
    """side: 'CE' or 'PE'. iv as decimal (0.15 = 15%). r is risk-free rate."""
    if t_years <= 0 or iv <= 0:
        intrinsic = max(spot - strike, 0) if side == "CE" else max(strike - spot, 0)
        return float(intrinsic)
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    d2 = d1 - iv * math.sqrt(t_years)
    if side == "CE":
        return spot * norm.cdf(d1) - strike * math.exp(-r * t_years) * norm.cdf(d2)
    return strike * math.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def bs_delta(spot: float, strike: float, t_years: float, iv: float, side: str, r: float = 0.065) -> float:
    """Returns delta in [0,1] for CE, [-1,0] for PE — convention: signed delta."""
    if t_years <= 0 or iv <= 0:
        if side == "CE":
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    if side == "CE":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1)


def round_to_strike(spot: float, step: float) -> float:
    return round(spot / step) * step


def strike_for_delta(spot: float, t_years: float, iv: float, side: str, target_delta: float,
                     step: float = 50.0, r: float = 0.065) -> float:
    """Return the strike whose BS delta is closest to target_delta.

    For CE, target_delta is positive (0.0-1.0). For PE, pass positive value
    (e.g. 0.3) — we'll match against |delta|. Search range: ±20 strike steps
    around spot, which spans the entire usable delta curve for weekly options.
    """
    target = abs(target_delta)
    best_strike, best_diff = round_to_strike(spot, step), float("inf")
    for k in range(-20, 21):
        strike = round_to_strike(spot, step) + k * step
        if strike <= 0:
            continue
        d = abs(bs_delta(spot, strike, t_years, iv, side, r))
        diff = abs(d - target)
        if diff < best_diff:
            best_diff = diff
            best_strike = strike
    return best_strike
