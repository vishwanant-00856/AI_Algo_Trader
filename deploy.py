"""Deploy safety checklist and kill switch.

Eight gates must pass before a strategy is allowed to run live. The kill
switch is a flag file the live runner polls every iteration — when present,
the runner squares off any open position and halts.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from config import cfg
import leaderboard as lb

KILL_SWITCH = cfg.cache_dir.parent / "state" / "kill_switch.flag"


@dataclass
class Gate:
    name: str
    description: str
    passed: bool
    detail: str = ""


def _kill_switch_exists() -> bool:
    return KILL_SWITCH.exists()


def arm_kill_switch(reason: str = "manual") -> None:
    """Create the kill-switch flag. Live runner will see it and halt."""
    KILL_SWITCH.parent.mkdir(parents=True, exist_ok=True)
    KILL_SWITCH.write_text(f"{datetime.now().isoformat()}\n{reason}\n")


def disarm_kill_switch() -> bool:
    if KILL_SWITCH.exists():
        KILL_SWITCH.unlink()
        return True
    return False


def check_gates(symbol: str, strategy: str, *,
                min_days_backtested: int = 30,
                min_sharpe: float = 1.0,
                max_dd_pct_of_capital: float = 10.0,
                paper_soak_days_required: int = 7,
                user_confirmed: bool = False) -> list[Gate]:
    """Run all gates and return the list of (name, passed, detail) tuples."""
    gates: list[Gate] = []

    # Look up the most recent leaderboard run for (symbol, strategy)
    df = lb.list_runs(symbol=symbol, strategy=strategy, limit=1)
    has_run = not df.empty
    last = df.iloc[0] if has_run else None

    # Gate 1: backtest exists for this combo
    gates.append(Gate(
        name="Backtest exists",
        description=f"At least one backtest of {strategy} on {symbol}",
        passed=has_run,
        detail=f"Last run: {last['ts'] if has_run else 'none'}",
    ))

    # Gate 2: backtest covers >= min_days_backtested
    span_days = 0
    if has_run:
        try:
            span_days = (datetime.fromisoformat(str(last["date_to"])) -
                         datetime.fromisoformat(str(last["date_from"]))).days
        except Exception:
            span_days = 0
    gates.append(Gate(
        name=f"Span >= {min_days_backtested} days",
        description="Backtest window long enough to be meaningful",
        passed=span_days >= min_days_backtested,
        detail=f"{span_days} days" if has_run else "n/a",
    ))

    # Gate 3: net P&L positive
    gates.append(Gate(
        name="Net P&L > 0",
        description="Strategy is profitable on the most recent backtest",
        passed=has_run and float(last["net_pnl"]) > 0,
        detail=f"Rs.{float(last['net_pnl']):,.0f}" if has_run else "n/a",
    ))

    # Gate 4: Sharpe >= threshold
    gates.append(Gate(
        name=f"Sharpe >= {min_sharpe}",
        description="Risk-adjusted returns above threshold",
        passed=has_run and float(last["sharpe"]) >= min_sharpe,
        detail=f"{float(last['sharpe']):.2f}" if has_run else "n/a",
    ))

    # Gate 5: Max drawdown within bound
    dd_limit_rs = -cfg.capital * max_dd_pct_of_capital / 100
    gates.append(Gate(
        name=f"Max DD <= {max_dd_pct_of_capital}% of capital",
        description="Worst-case drawdown stays within tolerance",
        passed=has_run and float(last["max_drawdown"]) >= dd_limit_rs,
        detail=f"Rs.{float(last['max_drawdown']):,.0f} (limit Rs.{dd_limit_rs:,.0f})" if has_run else "n/a",
    ))

    # Gate 6: daily loss cap configured (config-driven, always true if cfg loaded)
    gates.append(Gate(
        name="Daily loss cap set",
        description=f"Max daily loss configured (currently Rs.{cfg.max_daily_loss:,.0f})",
        passed=cfg.max_daily_loss > 0,
        detail=f"Rs.{cfg.max_daily_loss:,.0f}",
    ))

    # Gate 7: paper-soak — count days of dry-run logs without errors
    soak_days, soak_errors = _scan_dry_run_logs(days=paper_soak_days_required)
    gates.append(Gate(
        name=f"Paper-soak >= {paper_soak_days_required} clean days",
        description="Dry-run has logged sessions without errors",
        passed=soak_days >= paper_soak_days_required and soak_errors == 0,
        detail=f"{soak_days} clean days, {soak_errors} errors",
    ))

    # Gate 8: explicit user confirmation
    gates.append(Gate(
        name="User confirmed",
        description="You've toggled the 'I confirm - go live' switch",
        passed=user_confirmed,
        detail="confirmed" if user_confirmed else "not confirmed",
    ))

    return gates


def _scan_dry_run_logs(days: int) -> tuple[int, int]:
    """Returns (clean_days, error_count) over the live_*.log files in logs/."""
    log_dir = cfg.log_dir
    if not log_dir.exists():
        return (0, 0)
    cutoff = datetime.now() - timedelta(days=days * 2)  # look at twice the window
    clean_days: set = set()
    errors = 0
    for log in log_dir.glob("live_*.log"):
        try:
            mtime = datetime.fromtimestamp(log.stat().st_mtime)
            if mtime < cutoff:
                continue
            text = log.read_text(errors="ignore")
            if "ERROR" in text or "Traceback" in text:
                errors += text.count("ERROR") + text.count("Traceback")
            else:
                # extract date from filename pattern live_YYYYMMDD.log
                stem = log.stem.replace("live_", "")
                if len(stem) == 8 and stem.isdigit():
                    clean_days.add(stem)
        except Exception:
            continue
    return (len(clean_days), errors)


def all_passed(gates: list[Gate]) -> bool:
    return all(g.passed for g in gates)
