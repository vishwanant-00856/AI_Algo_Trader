"""Performance statistics for backtest results.

All field comments use realistic interpretation rules:
  Sharpe     > 1.0 = decent, > 2 = great (annualized).
  Sortino    > Sharpe (almost always); penalizes downside only.
  Calmar     CAGR / |MaxDD| — risk-adjusted return.
  Profit fac > 1.5 = workable, > 2 = strong.
  Omega      > 1 = positive expectancy at threshold.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps


@dataclass
class PerfStats:
    # Counts & basic
    trades: int
    wins: int
    losses: int
    win_rate: float
    net_pnl: float
    avg_pnl: float
    best: float
    worst: float
    # Distribution shape
    profit_factor: float
    expectancy: float
    avg_win: float
    avg_loss: float
    skew: float
    kurtosis: float
    tail_ratio: float
    # Risk
    max_drawdown: float
    max_drawdown_pct: float
    # Risk-adjusted
    sharpe: float
    sortino: float
    calmar: float
    omega: float
    recovery_factor: float
    # Returns
    cagr: float
    return_on_capital_pct: float
    # Activity
    avg_hold_min: float
    time_in_market_pct: float
    expectancy_per_day_rs: float
    longest_losing_streak: int
    longest_winning_streak: int


def _streak(pnl: pd.Series, win: bool) -> int:
    if pnl.empty:
        return 0
    flags = (pnl > 0) if win else (pnl <= 0)
    longest = current = 0
    for f in flags:
        if f:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def _empty_stats() -> PerfStats:
    return PerfStats(
        trades=0, wins=0, losses=0,
        win_rate=0.0, net_pnl=0.0, avg_pnl=0.0, best=0.0, worst=0.0,
        profit_factor=0.0, expectancy=0.0, avg_win=0.0, avg_loss=0.0,
        skew=0.0, kurtosis=0.0, tail_ratio=0.0,
        max_drawdown=0.0, max_drawdown_pct=0.0,
        sharpe=0.0, sortino=0.0, calmar=0.0, omega=0.0,
        recovery_factor=0.0, cagr=0.0, return_on_capital_pct=0.0,
        avg_hold_min=0.0, time_in_market_pct=0.0, expectancy_per_day_rs=0.0,
        longest_losing_streak=0, longest_winning_streak=0,
    )


def compute(summary: pd.DataFrame, equity: pd.DataFrame, daily: pd.DataFrame, capital: float) -> PerfStats:
    if summary.empty:
        return _empty_stats()

    pnl = summary["pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_profit = wins.sum()
    gross_loss = -losses.sum()
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    win_rate = len(wins) / len(summary)
    expectancy = avg_win * win_rate + avg_loss * (1 - win_rate)

    # Distribution shape (only meaningful with enough samples)
    skew = float(sps.skew(pnl)) if len(pnl) >= 3 else 0.0
    kurt = float(sps.kurtosis(pnl)) if len(pnl) >= 4 else 0.0

    # Tail ratio: 95th percentile / |5th percentile|. Higher = fat right tail.
    if len(pnl) >= 10:
        p95 = float(np.percentile(pnl, 95))
        p5 = float(np.percentile(pnl, 5))
        tail_ratio = abs(p95 / p5) if p5 < 0 else float("inf")
    else:
        tail_ratio = float("nan")

    # Drawdown from equity curve. Peak-relative pct can blow up when equity
    # crosses zero, so we normalize against capital instead — more meaningful
    # for "how much of my account did I drawdown".
    if not equity.empty:
        peak = equity["equity"].cummax()
        dd = equity["equity"] - peak
        max_dd = float(dd.min())
        max_dd_pct = float(max_dd / capital * 100) if capital > 0 else 0.0
    else:
        max_dd = 0.0
        max_dd_pct = 0.0

    # Sharpe (annualized) from daily returns
    if not daily.empty and len(daily) > 1:
        rets = daily["pnl"] / capital
        sharpe = float((rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0)
        # Sortino: only penalize negative returns
        downside = rets[rets < 0]
        d_std = downside.std() if len(downside) > 1 else 0
        sortino = float((rets.mean() / d_std * np.sqrt(252)) if d_std and d_std > 0 else 0.0)
    else:
        sharpe = 0.0
        sortino = 0.0

    # Holding time
    s2 = summary.copy()
    s2["entry_ts"] = pd.to_datetime(s2["entry_ts"])
    s2["exit_ts"] = pd.to_datetime(s2["exit_ts"])
    hold = (s2["exit_ts"] - s2["entry_ts"]).dt.total_seconds() / 60
    avg_hold = float(hold.mean()) if not hold.empty else 0.0

    # Time in market: total holding seconds / total backtest seconds
    if not equity.empty:
        total_secs = (equity.index[-1] - equity.index[0]).total_seconds()
        in_market = float((s2["exit_ts"] - s2["entry_ts"]).dt.total_seconds().sum())
        tim_pct = (in_market / total_secs * 100) if total_secs > 0 else 0.0
    else:
        tim_pct = 0.0

    n_days = len(daily) if not daily.empty else 1
    expect_per_day = float(pnl.sum() / n_days)

    # CAGR: annualize total return based on calendar span of equity curve
    if not equity.empty and capital > 0:
        span_years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
        total_return = pnl.sum() / capital
        # Avoid pow on negative bases — clamp at -99% before exponentiation
        base = max(1 + total_return, 0.01)
        cagr = float((base ** (1 / span_years) - 1) * 100)
    else:
        cagr = 0.0

    # Calmar: CAGR / |MaxDD%|
    calmar = float(cagr / abs(max_dd_pct)) if max_dd_pct != 0 else 0.0

    # Omega ratio at threshold = 0: ratio of gain integral to loss integral
    if len(pnl) > 1:
        gains = pnl[pnl > 0].sum()
        losses_abs = -pnl[pnl < 0].sum()
        omega = float(gains / losses_abs) if losses_abs > 0 else float("inf")
    else:
        omega = 0.0

    # Recovery factor: how much return relative to worst drawdown
    recovery_factor = float(pnl.sum() / abs(max_dd)) if max_dd != 0 else 0.0

    return PerfStats(
        trades=len(summary),
        wins=int(len(wins)),
        losses=int(len(losses)),
        win_rate=float(win_rate * 100),
        net_pnl=float(pnl.sum()),
        avg_pnl=float(pnl.mean()),
        best=float(pnl.max()),
        worst=float(pnl.min()),
        profit_factor=float(pf),
        expectancy=float(expectancy),
        avg_win=avg_win,
        avg_loss=avg_loss,
        skew=skew,
        kurtosis=kurt,
        tail_ratio=tail_ratio,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        omega=omega,
        recovery_factor=recovery_factor,
        cagr=cagr,
        return_on_capital_pct=float(pnl.sum() / capital * 100),
        avg_hold_min=avg_hold,
        time_in_market_pct=tim_pct,
        expectancy_per_day_rs=expect_per_day,
        longest_losing_streak=_streak(pnl, win=False),
        longest_winning_streak=_streak(pnl, win=True),
    )
