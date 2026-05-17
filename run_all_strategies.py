"""One-shot: backtest every registered strategy on NIFTY 5m candles
from 2026-01-01 → today, with capital 100k and daily loss cap 5k.

Writes a markdown report next to this file.
"""
from __future__ import annotations
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from auth import get_client
from data import fetch_candles
from strategy import StrategyParams, STRATEGY_REGISTRY
from backtest import BacktestConfig, run_backtest
from metrics import compute as perf_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("run_all")

START = datetime(2026, 1, 1, 9, 15)
END = datetime(2026, 5, 2, 15, 30)
SYMBOL = "NIFTY"
EXCHANGE = "NSE"
INTERVAL = 5

# Realism knobs (small, conservative)
SLIPPAGE_PCT = 0.05
COST_PER_LOT = 25.0
IV = 0.15
LOT = 75
STEP = 50.0

REPORT = Path(__file__).parent / "BACKTEST_REPORT.md"
TRADE_DIR = Path(__file__).parent / "logs" / "all_strategies"
TRADE_DIR.mkdir(parents=True, exist_ok=True)


def fetch():
    log.info("connecting to Groww...")
    g = get_client()
    log.info("fetching %s %s %dm candles %s..%s", SYMBOL, EXCHANGE, INTERVAL, START, END)
    df = fetch_candles(g, SYMBOL, START, END, INTERVAL, EXCHANGE)
    log.info("got %d candles", len(df))
    return df


def run_one(name: str, df: pd.DataFrame) -> dict:
    p = StrategyParams(kind=name)
    bt = BacktestConfig(
        asset_class="options",
        capital=100_000, daily_loss_cap=5_000,
        lot_size=LOT, strike_step=STEP, iv=IV,
        slippage_pct=SLIPPAGE_PCT, cost_per_lot=COST_PER_LOT,
        premium_sl_pct=30.0,
    )
    res = run_backtest(df, p, bt)
    s = res.summary
    if s.empty:
        return {"strategy": name, "trades": 0, "net_pnl": 0.0, "win_rate": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
                "max_drawdown": 0.0, "sharpe": 0.0, "expectancy": 0.0,
                "best": 0.0, "worst": 0.0}
    s.to_csv(TRADE_DIR / f"{name}_trades.csv", index=False)
    stats = perf_stats(s, res.equity_curve, res.daily_pnl, capital=100_000)
    wins = s[s["pnl"] > 0]["pnl"]
    losses = s[s["pnl"] <= 0]["pnl"]
    return {
        "strategy": name,
        "trades": len(s),
        "net_pnl": float(s["pnl"].sum()),
        "win_rate": float((s["pnl"] > 0).mean() * 100),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(stats.profit_factor),
        "max_drawdown": float(stats.max_drawdown),
        "sharpe": float(stats.sharpe),
        "expectancy": float(stats.expectancy),
        "best": float(s["pnl"].max()),
        "worst": float(s["pnl"].min()),
    }


def main():
    df = fetch()
    if df.empty:
        log.error("no candles — abort"); sys.exit(1)
    df.to_csv(TRADE_DIR / "_nifty_candles.csv")

    rows = []
    skip = {"chart_option"}  # wrapper, needs inner_kind
    for name in sorted(STRATEGY_REGISTRY.keys()):
        if name in skip: continue
        log.info("=== %s ===", name)
        try:
            rows.append(run_one(name, df))
        except Exception as e:
            log.exception("%s failed: %s", name, e)
            rows.append({"strategy": name, "trades": 0, "net_pnl": 0.0, "win_rate": 0.0,
                         "avg_win": 0.0, "avg_loss": 0.0, "profit_factor": 0.0,
                         "max_drawdown": 0.0, "sharpe": 0.0, "expectancy": 0.0,
                         "best": 0.0, "worst": 0.0})

    out = pd.DataFrame(rows).sort_values("net_pnl", ascending=False)
    out.to_csv(TRADE_DIR / "_summary.csv", index=False)

    bars = len(df)
    days = df.index.normalize().nunique()
    md = []
    md.append(f"# Strategy Backtest Report — NIFTY")
    md.append("")
    md.append(f"- **Window**: {df.index.min()} → {df.index.max()}  ")
    md.append(f"- **Bars**: {bars:,} ({INTERVAL}m, {days} sessions)  ")
    md.append(f"- **Capital**: Rs.1,00,000   **Daily loss cap**: Rs.5,000  ")
    md.append(f"- **Lot**: {LOT}   **Strike step**: {STEP}   **IV**: {IV}  ")
    md.append(f"- **Slippage**: {SLIPPAGE_PCT}% per side   **Cost**: Rs.{COST_PER_LOT}/lot RT")
    md.append(f"- **Premium SL**: 30%   **Asset class**: options (synthetic BS-priced ATM CE/PE)")
    md.append("")
    md.append("## Ranking by Net P&L")
    md.append("")
    md.append("| # | Strategy | Trades | Net P&L | Win % | Avg Win | Avg Loss | PF | Sharpe | MaxDD | Expectancy | Best | Worst |")
    md.append("|---|----------|--------|---------|-------|---------|----------|----|--------|-------|------------|------|-------|")
    for i, r in enumerate(out.to_dict("records"), 1):
        md.append(
            f"| {i} | `{r['strategy']}` | {r['trades']} | "
            f"Rs.{r['net_pnl']:,.0f} | {r['win_rate']:.1f}% | "
            f"Rs.{r['avg_win']:,.0f} | Rs.{r['avg_loss']:,.0f} | "
            f"{r['profit_factor']:.2f} | {r['sharpe']:.2f} | "
            f"Rs.{r['max_drawdown']:,.0f} | Rs.{r['expectancy']:,.0f} | "
            f"Rs.{r['best']:,.0f} | Rs.{r['worst']:,.0f} |"
        )
    md.append("")
    md.append("## Notes")
    md.append("")
    md.append("- All strategies use default `StrategyParams` — no per-strategy tuning.")
    md.append("- Universal filters off (ADX, vol, regime, time-of-day, trail).")
    md.append("- Option premium is **synthetic Black-Scholes** at constant IV; live results will differ.")
    md.append("- Sized to use the daily loss budget; one position at a time.")
    md.append(f"- Trade CSVs written under `logs/all_strategies/`.")

    REPORT.write_text("\n".join(md), encoding="utf-8")
    log.info("wrote %s", REPORT)
    print("\n".join(md))


if __name__ == "__main__":
    main()
