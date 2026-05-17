"""Strategy Confidence Score — a 0-100 gate for retail deployment.

Composite score built from six robustness signals:
  - Sharpe ratio              25 pts  (risk-adjusted edge)
  - Max drawdown vs capital   20 pts  (worst-case stamina)
  - Profit factor             15 pts  (gross_win / gross_loss)
  - Win rate (trap-aware)     10 pts  (penalizes high-WR + low-PF traps)
  - Trade count               10 pts  (sample size — needed for trust)
  - Parameter stability       20 pts  (optional, run on demand)

Without stability the max is 80; the 70% deploy threshold scales to 56.
With stability included, the threshold is 70/100.

Why the components matter for a retail Indian options trader:
  - Most retail backtests look great on paper because the user picked
    favourable params after seeing results. Sharpe alone is gameable.
  - PF + win-rate cross-check exposes "many small wins, few huge losses"
    which is the classic mean-reversion-without-stop trap.
  - Sample size matters because 20-trade backtests are overwhelmingly
    luck-driven. A retail account can't afford to "find out" with capital.
  - Stability sweep is the real overfitting detector — if the strategy
    only works at ema_fast=9 and dies at 7 or 11, you got lucky.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import pandas as pd

from metrics import PerfStats


@dataclass
class ComponentScore:
    name: str
    points: float
    max_points: float
    raw_label: str          # formatted display value, e.g. "1.42"
    verdict: str            # one-line plain-English assessment
    passing: bool           # True if this component is "healthy" (>= 60% of its max)


@dataclass
class ConfidenceScore:
    total: float
    max_total: float
    components: list[ComponentScore]
    gate_open: bool
    threshold: float
    summary_verdict: str
    stability_measured: bool

    @property
    def percent(self) -> float:
        return (self.total / self.max_total * 100.0) if self.max_total > 0 else 0.0


# --------------------------------------------------------------------------- helpers
def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _passing(points: float, max_pts: float) -> bool:
    return max_pts > 0 and (points / max_pts) >= 0.6


# --------------------------------------------------------------------------- component scorers
def _score_sharpe(s: float) -> tuple[float, str]:
    """0-25 pts. Tuned for retail: full credit at Sharpe 1.5 (genuinely good
    for after-cost retail strategies). 2.5+ flagged as suspicious."""
    if s >= 2.5:
        # Beyond 2.5 we start subtracting — too good is suspicious
        points = max(20, 25 - (s - 2.5) * 5)
    else:
        points = _clamp(s / 1.5, 0, 1) * 25
    if s <= 0:
        verdict = "No risk-adjusted edge — returns are random or negative"
    elif s < 0.5:
        verdict = "Marginal Sharpe — barely beats randomness"
    elif s < 1.0:
        verdict = "Below the standard quant threshold of 1.0"
    elif s < 1.5:
        verdict = "Decent Sharpe — solid retail territory"
    elif s < 2.5:
        verdict = "Strong Sharpe — likely real edge"
    else:
        verdict = "Suspiciously high — verify it's not curve-fit"
    return points, verdict


def _score_drawdown(max_dd_pct: float) -> tuple[float, str]:
    """0-20 pts. <10% of capital = full; >50% = zero."""
    points = (1 - _clamp(max_dd_pct / 50, 0, 1)) * 20
    if max_dd_pct < 10:
        verdict = "Tight drawdown — easy to recover from"
    elif max_dd_pct < 25:
        verdict = "Manageable drawdown for a retail account"
    elif max_dd_pct < 50:
        verdict = "High drawdown — emotionally hard to sit through live"
    else:
        verdict = "ACCOUNT-KILLER drawdown — DO NOT deploy"
    return points, verdict


def _score_profit_factor(pf: float) -> tuple[float, str]:
    """0-15 pts. Retail-tuned: full credit at PF 2.0 (solid). <1.0 = zero."""
    points = _clamp((pf - 1) / 1.0, 0, 1) * 15
    if pf < 1.0:
        verdict = "Losing — gross losses exceed gross wins"
    elif pf < 1.3:
        verdict = "Marginal — costs eat most of the edge"
    elif pf < 1.7:
        verdict = "Solid — clear positive expectancy"
    elif pf < 2.5:
        verdict = "Strong — comfortable margin over breakeven"
    else:
        verdict = "Very strong — verify it's matched by sample size"
    return points, verdict


def _score_win_rate(win_rate: float, profit_factor: float) -> tuple[float, str]:
    """0-10 pts. Penalizes the classic "high WR, tiny PF" mean-rev trap."""
    base = _clamp((win_rate - 30) / 35, 0, 1) * 10
    if win_rate > 65 and profit_factor < 1.3:
        # Trader trap: many small wins, occasional huge losses
        base *= 0.5
        verdict = (f"⚠ {win_rate:.0f}% wins but PF {profit_factor:.2f} — "
                    "small frequent wins, big rare losses (classic mean-rev trap)")
    elif win_rate < 30:
        verdict = f"Low win rate ({win_rate:.0f}%) — hard to hold psychologically"
    elif win_rate < 50:
        verdict = f"{win_rate:.0f}% — needs strong R-multiple to compensate"
    else:
        verdict = f"{win_rate:.0f}% — comfortable hit rate"
    return base, verdict


def _score_trade_count(n: int) -> tuple[float, str]:
    """0-10 pts. Need ~100 for full statistical confidence."""
    if n < 10:
        return 0.0, f"Only {n} trades — far too few to trust any conclusion"
    points = _clamp((n - 20) / 80, 0, 1) * 10
    if n < 30:
        verdict = f"{n} trades — small sample, assume luck-driven"
    elif n < 100:
        verdict = f"{n} trades — workable; extend backtest window for confidence"
    else:
        verdict = f"{n} trades — strong statistical confidence"
    return points, verdict


def _score_stability(stability: float) -> tuple[float, str]:
    """0-20 pts. Compares Sharpe across nearby param values."""
    points = _clamp(stability, 0, 1) * 20
    if stability >= 0.8:
        verdict = "Highly stable across param variants — likely real edge"
    elif stability >= 0.5:
        verdict = "Moderately stable — minor sensitivity to params"
    elif stability >= 0.2:
        verdict = "Sensitive to params — risk of overfitting"
    else:
        verdict = ("⚠ Highly sensitive — strategy collapses on small "
                    "param tweaks (almost certainly overfit)")
    return points, verdict


# --------------------------------------------------------------------------- public API
def compute_score(stats: PerfStats, capital: float, *,
                   stability: float | None = None) -> ConfidenceScore:
    """Build the full ConfidenceScore object from PerfStats.

    Args:
        stats: result of metrics.compute(...)
        capital: starting capital in Rs (currently unused; reserved for
                 future per-rupee normalization)
        stability: 0-1 score from compute_stability(); pass None if not run.
    """
    components: list[ComponentScore] = []

    pts, verdict = _score_sharpe(stats.sharpe)
    components.append(ComponentScore(
        "Sharpe ratio", pts, 25, f"{stats.sharpe:.2f}", verdict, _passing(pts, 25)
    ))

    pts, verdict = _score_drawdown(stats.max_drawdown_pct)
    components.append(ComponentScore(
        "Max drawdown", pts, 20, f"{stats.max_drawdown_pct:.1f}% of capital",
        verdict, _passing(pts, 20)
    ))

    pts, verdict = _score_profit_factor(stats.profit_factor)
    components.append(ComponentScore(
        "Profit factor", pts, 15, f"{stats.profit_factor:.2f}",
        verdict, _passing(pts, 15)
    ))

    pts, verdict = _score_win_rate(stats.win_rate, stats.profit_factor)
    components.append(ComponentScore(
        "Win rate", pts, 10, f"{stats.win_rate:.1f}%", verdict, _passing(pts, 10)
    ))

    pts, verdict = _score_trade_count(stats.trades)
    components.append(ComponentScore(
        "Sample size", pts, 10, f"{stats.trades:,} trades",
        verdict, _passing(pts, 10)
    ))

    if stability is not None:
        pts, verdict = _score_stability(stability)
        components.append(ComponentScore(
            "Param stability", pts, 20, f"{stability * 100:.0f}% consistency",
            verdict, _passing(pts, 20)
        ))

    total = sum(c.points for c in components)
    max_total = sum(c.max_points for c in components)
    threshold = 0.7 * max_total                 # 70% of available points
    gate_open = total >= threshold

    pct = (total / max_total * 100.0) if max_total > 0 else 0.0
    if pct >= 85:
        summary = "READY — strategy passes all major checks"
    elif pct >= 70:
        summary = "DEPLOYABLE — sound strategy; consider conservative sizing"
    elif pct >= 55:
        summary = "BORDERLINE — fix the failing components before deploying"
    elif pct >= 40:
        summary = "WEAK — significant issues; needs rework"
    else:
        summary = "DO NOT DEPLOY — multiple critical failures"

    return ConfidenceScore(
        total=total, max_total=max_total,
        components=components,
        gate_open=gate_open, threshold=threshold,
        summary_verdict=summary,
        stability_measured=(stability is not None),
    )


def compute_stability(df: pd.DataFrame, base_params: Any,
                       base_bt_cfg: Any, capital: float) -> float | None:
    """Mini-sweep ±25% on the strategy's dominant integer param.

    Returns a 0-1 stability score (higher = Sharpe is consistent across
    nearby param values). Returns None if the strategy has no obvious
    dominant integer param to sweep.

    Stability is the inverse of Sharpe's coefficient of variation across
    three nearby values: base, base-Δ, base+Δ. CV of 0.2 ≈ stable;
    CV of 1.5+ ≈ unstable. Linear scaling between.
    """
    import statistics as _st
    from strategy import StrategyParams
    from backtest import BacktestConfig, run_backtest
    from metrics import compute as compute_stats

    kind = base_params.kind
    # Map each strategy to its dominant integer param.
    sweep_attr_by_kind = {
        "ema_cross": "ema_fast",
        "ema_rsi_confluence": "ema_fast",
        "supertrend": "st_period",
        "rsi_meanrev": "rsi_period",
        "macd_cross": "macd_fast",
        "bollinger_breakout": "bb_window",
        "donchian_breakout": "donch_period",
        "vwap_pullback": "vwap_slope_window",
        "orb": "orb_range_min",
    }
    sweep_attr = sweep_attr_by_kind.get(kind)
    if sweep_attr is None:
        return None

    base_val = getattr(base_params, sweep_attr, None)
    if not isinstance(base_val, int) or base_val < 3:
        return None

    delta = max(1, int(base_val * 0.25))
    test_values = [max(2, base_val - delta), base_val, base_val + delta]
    sharpes: list[float] = []

    for v in test_values:
        try:
            p = StrategyParams(**{**base_params.__dict__, sweep_attr: v})
            r = run_backtest(df, p, base_bt_cfg)
            s = compute_stats(r.summary, r.equity_curve, r.daily_pnl, capital)
            sharpes.append(s.sharpe)
        except Exception:
            return 0.0

    if len(sharpes) < 2:
        return 0.0
    if any(s < -0.5 for s in sharpes):
        return 0.0  # at least one variant collapsed

    mean_s = _st.mean(sharpes)
    if mean_s <= 0:
        return 0.0
    cv = _st.stdev(sharpes) / abs(mean_s)
    # CV ≤ 0.2 → 1.0 (highly stable); CV ≥ 1.5 → 0.0 (unstable)
    return _clamp(1 - cv / 1.5, 0.0, 1.0)
