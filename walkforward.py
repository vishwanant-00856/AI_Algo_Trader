"""Walk-Forward Optimization — the gold-standard overfit detector.

Most retail backtests pick params after seeing the full result, then claim
those params will work going forward. They almost never do. Walk-forward
validation prevents this lie:

  Window 1 (IS)  Window 2 (OOS)
  [optimize]  →  [test those params; record forward P&L]
                  Window 2 (IS)   Window 3 (OOS)
                  [optimize]    →  [test forward]
                                    ...

Each "out-of-sample" test uses params optimized on data the engine had
not seen. Stitching the OOS slices together gives the realistic equity
curve a retail trader would have actually achieved if they had re-tuned
periodically. The gap between IS and OOS performance is the overfit tax.

Verdict logic (built into the run):
  - OOS Sharpe ≥ 80% of IS Sharpe → strategy generalizes; deploy
  - 50-80%                        → moderate overfit; widen window
  - 20-50%                        → significant overfit; rework
  - < 20%                         → strategy collapses OOS; do not deploy

Usage:

    from walkforward import WalkForwardConfig, run_walk_forward
    wf = WalkForwardConfig(
        sweep_param="ema_fast", sweep_lo=5, sweep_hi=20, sweep_step=2,
        is_window_bars=2000, oos_window_bars=500,
    )
    result = run_walk_forward(df, base_params, base_bt_cfg, wf)
    print(result.verdict)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backtest import BacktestConfig, run_backtest
from metrics import compute as compute_stats
from strategy import StrategyParams


@dataclass
class WalkForwardConfig:
    """Knobs for one walk-forward run."""
    sweep_param: str           # "ema_fast", "ema_slow", "rsi_period", etc.
    sweep_values: list[float]  # explicit list of values to try in IS phase
    is_window_bars: int = 2000   # bars in each IS window
    oos_window_bars: int = 500   # bars in each OOS window after the IS
    select_metric: str = "sharpe"  # "sharpe" | "net_pnl" — what to optimize on


@dataclass
class WindowResult:
    """One window's IS-optimize + OOS-test outcome."""
    idx: int                    # window number (0-based)
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    best_param_value: float     # winner from the IS sweep
    is_sharpe: float
    is_net_pnl: float
    is_trades: int
    oos_sharpe: float
    oos_net_pnl: float
    oos_trades: int
    oos_equity: pd.DataFrame    # equity curve for this OOS slice (timestamp index, 'equity' col)


@dataclass
class WalkForwardResult:
    """Full walk-forward run output."""
    config: WalkForwardConfig
    windows: list[WindowResult]
    is_total_pnl: float
    oos_total_pnl: float
    is_avg_sharpe: float
    oos_avg_sharpe: float
    degradation_pct: float       # (OOS / IS - 1) × 100; negative = degraded
    is_equity_curve: pd.DataFrame   # stitched IS slices
    oos_equity_curve: pd.DataFrame  # stitched OOS slices
    verdict: str                  # plain-English summary

    @property
    def n_windows(self) -> int:
        return len(self.windows)


# --------------------------------------------------------------------------- internals
def _make_param_variant(base: StrategyParams, attr: str, value: Any) -> StrategyParams:
    """Clone base StrategyParams with one attribute overridden."""
    cur = getattr(base, attr, None)
    if cur is None:
        return base
    coerced = type(cur)(value) if cur is not None else value
    return StrategyParams(**{**base.__dict__, attr: coerced})


def _slice_df(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Inclusive-start, exclusive-end slice by integer index."""
    end = min(end, len(df))
    if start >= end:
        return df.iloc[0:0]
    return df.iloc[start:end].copy()


def _select_best(results: list[dict], metric: str) -> dict:
    """Pick the row with the highest metric. Ties broken by trade count."""
    if not results:
        return {}
    sorted_r = sorted(results, key=lambda r: (r.get(metric, -1e9),
                                                r.get("trades", 0)), reverse=True)
    return sorted_r[0]


def _verdict_text(degradation_pct: float, oos_avg_sharpe: float,
                    is_avg_sharpe: float, n_windows: int) -> str:
    """Plain-English assessment of the walk-forward result."""
    if n_windows < 2:
        return ("⚠ Too few windows to draw conclusions. Extend the backtest "
                "window or shrink IS/OOS sizes.")
    if oos_avg_sharpe <= 0:
        return ("Strategy is unprofitable out-of-sample. Whatever edge "
                "appeared in-sample doesn't survive forward — almost "
                "certainly overfit. DO NOT deploy.")
    if is_avg_sharpe <= 0:
        return ("In-sample Sharpe is non-positive — even with hindsight "
                "tuning the strategy doesn't work. Skip this configuration.")

    ratio = oos_avg_sharpe / is_avg_sharpe if is_avg_sharpe > 0 else 0
    if ratio >= 0.8:
        return (f"Strategy holds up: OOS Sharpe is {ratio*100:.0f}% of IS "
                f"({oos_avg_sharpe:.2f} vs {is_avg_sharpe:.2f}). The edge "
                "generalizes — safe to consider for deployment.")
    if ratio >= 0.5:
        return (f"Moderate degradation: OOS keeps {ratio*100:.0f}% of IS edge "
                f"(Sharpe {oos_avg_sharpe:.2f} vs {is_avg_sharpe:.2f}). Some "
                "overfit, but real edge remains. Use conservative sizing.")
    if ratio >= 0.2:
        return (f"Significant overfit: OOS Sharpe is only {ratio*100:.0f}% of "
                f"IS ({oos_avg_sharpe:.2f} vs {is_avg_sharpe:.2f}). Most of "
                "the apparent edge was curve-fit. Rework before deploying.")
    return (f"Strategy collapses OOS: Sharpe drops {(1-ratio)*100:.0f}% "
             f"({is_avg_sharpe:.2f} → {oos_avg_sharpe:.2f}). Almost entirely "
             "overfit — DO NOT deploy.")


# --------------------------------------------------------------------------- public API
def run_walk_forward(
    df: pd.DataFrame,
    base_params: StrategyParams,
    base_bt_cfg: BacktestConfig,
    wf: WalkForwardConfig,
    *,
    progress_cb=None,
) -> WalkForwardResult:
    """Execute walk-forward validation.

    Args:
        df : full OHLCV DataFrame indexed by timestamp.
        base_params : StrategyParams for the active strategy.
        base_bt_cfg : BacktestConfig (capital, costs, etc.).
        wf : WalkForwardConfig with window sizes + sweep range.
        progress_cb : optional callable(window_idx, total_windows, phase_str)
                       for UI progress reporting.

    Returns: WalkForwardResult with stitched IS/OOS curves + per-window
    breakdown + plain-English verdict. Never raises — degraded windows
    are silently dropped.
    """
    n = len(df)
    is_w = wf.is_window_bars
    oos_w = wf.oos_window_bars
    if is_w < 50 or oos_w < 20 or n < (is_w + oos_w):
        # Not enough data — return an empty result
        return WalkForwardResult(
            config=wf, windows=[],
            is_total_pnl=0.0, oos_total_pnl=0.0,
            is_avg_sharpe=0.0, oos_avg_sharpe=0.0,
            degradation_pct=0.0,
            is_equity_curve=pd.DataFrame(columns=["equity"]),
            oos_equity_curve=pd.DataFrame(columns=["equity"]),
            verdict=(f"Not enough bars for walk-forward "
                      f"({n} bars, need {is_w + oos_w}+). "
                      "Use a longer backtest window."),
        )

    # Step size = oos_w (consecutive OOS slices stitch into one curve)
    starts: list[int] = []
    cursor = 0
    while cursor + is_w + oos_w <= n:
        starts.append(cursor)
        cursor += oos_w

    windows: list[WindowResult] = []
    is_curves: list[pd.DataFrame] = []
    oos_curves: list[pd.DataFrame] = []
    is_cum = 0.0
    oos_cum = 0.0

    total_w = len(starts)
    for w_idx, s_is in enumerate(starts):
        if progress_cb:
            try: progress_cb(w_idx, total_w, "optimizing")
            except Exception: pass

        e_is = s_is + is_w
        s_oos = e_is
        e_oos = e_is + oos_w
        is_df = _slice_df(df, s_is, e_is)
        oos_df = _slice_df(df, s_oos, e_oos)
        if is_df.empty or oos_df.empty:
            continue

        # ---- IS phase: sweep + pick best ----
        is_results = []
        for v in wf.sweep_values:
            try:
                p = _make_param_variant(base_params, wf.sweep_param, v)
                r = run_backtest(is_df, p, base_bt_cfg)
                stats = compute_stats(r.summary, r.equity_curve, r.daily_pnl,
                                       base_bt_cfg.capital)
                is_results.append({
                    "value": v, "sharpe": stats.sharpe,
                    "net_pnl": stats.net_pnl, "trades": stats.trades,
                    "equity_curve": r.equity_curve,
                    "params": p,
                })
            except Exception:
                continue

        if not is_results:
            continue
        best = _select_best(is_results, wf.select_metric)

        if progress_cb:
            try: progress_cb(w_idx, total_w, "testing OOS")
            except Exception: pass

        # ---- OOS phase: backtest the winning params on the next slice ----
        try:
            oos_r = run_backtest(oos_df, best["params"], base_bt_cfg)
            oos_stats = compute_stats(oos_r.summary, oos_r.equity_curve,
                                        oos_r.daily_pnl, base_bt_cfg.capital)
        except Exception:
            continue

        # Capture and shift equity curves so they accumulate across windows
        is_eq = best["equity_curve"][["equity"]].copy() if not best["equity_curve"].empty else pd.DataFrame(columns=["equity"])
        oos_eq = oos_r.equity_curve[["equity"]].copy() if not oos_r.equity_curve.empty else pd.DataFrame(columns=["equity"])

        # Shift each curve so it continues from the running cumulative total
        if not is_eq.empty:
            is_eq["equity"] = is_eq["equity"] + is_cum
            is_curves.append(is_eq)
            is_cum = float(is_eq["equity"].iloc[-1])
        if not oos_eq.empty:
            oos_eq["equity"] = oos_eq["equity"] + oos_cum
            oos_curves.append(oos_eq)
            oos_cum = float(oos_eq["equity"].iloc[-1])

        windows.append(WindowResult(
            idx=w_idx,
            is_start=is_df.index[0], is_end=is_df.index[-1],
            oos_start=oos_df.index[0], oos_end=oos_df.index[-1],
            best_param_value=float(best["value"]),
            is_sharpe=float(best["sharpe"]),
            is_net_pnl=float(best["net_pnl"]),
            is_trades=int(best["trades"]),
            oos_sharpe=float(oos_stats.sharpe),
            oos_net_pnl=float(oos_stats.net_pnl),
            oos_trades=int(oos_stats.trades),
            oos_equity=oos_eq,
        ))

    if not windows:
        return WalkForwardResult(
            config=wf, windows=[],
            is_total_pnl=0.0, oos_total_pnl=0.0,
            is_avg_sharpe=0.0, oos_avg_sharpe=0.0,
            degradation_pct=0.0,
            is_equity_curve=pd.DataFrame(columns=["equity"]),
            oos_equity_curve=pd.DataFrame(columns=["equity"]),
            verdict="No window completed successfully — try smaller windows.",
        )

    is_total = sum(w.is_net_pnl for w in windows)
    oos_total = sum(w.oos_net_pnl for w in windows)
    is_avg_sharpe = float(np.mean([w.is_sharpe for w in windows]))
    oos_avg_sharpe = float(np.mean([w.oos_sharpe for w in windows]))
    degradation = ((oos_avg_sharpe / is_avg_sharpe - 1.0) * 100.0
                    if is_avg_sharpe > 0 else 0.0)

    is_curve = pd.concat(is_curves) if is_curves else pd.DataFrame(columns=["equity"])
    oos_curve = pd.concat(oos_curves) if oos_curves else pd.DataFrame(columns=["equity"])

    return WalkForwardResult(
        config=wf, windows=windows,
        is_total_pnl=is_total, oos_total_pnl=oos_total,
        is_avg_sharpe=is_avg_sharpe, oos_avg_sharpe=oos_avg_sharpe,
        degradation_pct=degradation,
        is_equity_curve=is_curve, oos_equity_curve=oos_curve,
        verdict=_verdict_text(degradation, oos_avg_sharpe, is_avg_sharpe,
                                len(windows)),
    )


def suggest_default_config(df: pd.DataFrame, base_params: StrategyParams) -> WalkForwardConfig:
    """Sensible defaults: pick the strategy's dominant int param + bar windows.

    For a 60-day 5-min backtest (~22 trading days × 75 bars = ~1650 bars/window),
    targets ~3-5 windows by default."""
    n = len(df)
    sweep_attr_by_kind = {
        "ema_cross": "ema_fast",
        "ema_rsi_confluence": "ema_fast",
        "supertrend": "st_period",
        "rsi_meanrev": "rsi_period",
        "macd_cross": "macd_fast",
        "bollinger_breakout": "bb_window",
        "donchian_breakout": "donch_period",
    }
    sweep_param = sweep_attr_by_kind.get(base_params.kind, "ema_fast")
    base_val = getattr(base_params, sweep_param, 9)

    # Build sweep range: ±50% around base in 5 steps
    base_int = int(base_val) if isinstance(base_val, (int, float)) else 9
    base_int = max(3, base_int)
    lo = max(2, int(base_int * 0.6))
    hi = max(lo + 2, int(base_int * 1.5))
    step = max(1, (hi - lo) // 4)
    sweep_values = list(range(lo, hi + 1, step))

    # Window sizes: aim for ~5 walk-forward windows
    is_window = max(500, n // 5)        # ~20% of data per IS window
    oos_window = max(150, n // 15)      # ~7% of data per OOS step

    return WalkForwardConfig(
        sweep_param=sweep_param,
        sweep_values=sweep_values,
        is_window_bars=is_window,
        oos_window_bars=oos_window,
    )
