"""Live runner.

Polls a rolling window of OHLCV at the configured interval, runs the strategy
on the closed bars, and reconciles the broker position to match the signal.

Run with DRY_RUN=true (default) until you're confident. Then flip in .env.

Usage:
    python main.py --symbol NIFTY --kind ema_cross
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from auth import get_client
from config import cfg
from data import fetch_candles, get_ltp, get_option_chain, find_atm_contract
import deploy
import events
import notify
from executor import Executor
from strategy import StrategyParams, generate_signals

log = logging.getLogger(__name__)

LIVE_STATE_PATH = cfg.cache_dir / "live_state.json"


def _ts(v) -> str | None:
    if v is None:
        return None
    if hasattr(v, "isoformat"):
        return v.isoformat()
    return str(v)


def write_live_state(*, status: str, symbol: str, exchange: str, kind: str,
                     interval_min: int, spot: float | None, signal: int | None,
                     bar_ts, executor: Executor, started_at: datetime,
                     last_error: str | None = None) -> None:
    """Snapshot live runner state to a JSON file for the dashboard to read."""
    pos_dict = None
    if executor.state.open_pos is not None:
        p = executor.state.open_pos
        pos_dict = {
            "side": p.side,
            "trading_symbol": p.trading_symbol,
            "strike": float(p.strike),
            "qty": int(p.qty),
            "entry_premium": float(p.entry_premium),
            "entry_ts": _ts(p.entry_ts),
        }
    state = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "started_at": started_at.isoformat(timespec="seconds"),
        "status": status,             # running | halted | market_closed | error
        "dry_run": bool(cfg.dry_run),
        "symbol": symbol,
        "exchange": exchange,
        "kind": kind,
        "interval_min": int(interval_min),
        "spot": float(spot) if spot is not None else None,
        "signal": int(signal) if signal is not None else None,
        "bar_ts": _ts(bar_ts),
        "today_pnl": float(executor.state.realized_pnl),
        "halted": bool(executor.state.halted),
        "position": pos_dict,
        "last_error": last_error,
    }
    try:
        LIVE_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIVE_STATE_PATH.write_text(json.dumps(state, indent=2))
    except Exception as e:
        log.warning("failed to write live state: %s", e)


def _next_bar_close(now: datetime, interval_min: int) -> datetime:
    """Returns the wall-clock time of the next bar close after `now`."""
    minutes = (now.minute // interval_min + 1) * interval_min
    next_close = now.replace(second=0, microsecond=0, minute=0) + timedelta(minutes=minutes)
    return next_close


def _market_open(now: datetime) -> bool:
    if now.weekday() >= 5:
        return False
    open_t = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_t = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return open_t <= now <= close_t


def _eod_squareoff_time(now: datetime) -> datetime:
    """When should the runner force-close any open intraday position?
    Default 15:15 IST (15 min before close) so we don't slip into the close auction."""
    return now.replace(hour=15, minute=15, second=0, microsecond=0)


def _past_eod_squareoff(now: datetime) -> bool:
    return now >= _eod_squareoff_time(now) and now.weekday() < 5


def run(symbol: str, kind: str, exchange: str, lookback_days: int, lot_size: int) -> None:
    groww = get_client()
    execu = Executor(groww)
    params = StrategyParams(kind=kind, ema_fast=cfg.ema_fast, ema_slow=cfg.ema_slow)
    started_at = datetime.now()

    def _snap(status: str, spot=None, signal=None, bar_ts=None, err=None):
        write_live_state(
            status=status, symbol=symbol, exchange=exchange, kind=kind,
            interval_min=cfg.timeframe_min, spot=spot, signal=signal,
            bar_ts=bar_ts, executor=execu, started_at=started_at, last_error=err,
        )

    log.info("live runner started on %s/%s (%dm bars, kind=%s, dry_run=%s)",
             exchange, symbol, cfg.timeframe_min, kind, cfg.dry_run)
    _snap("running")

    # One-time event-day notification flag (so we don't ping every loop)
    notified_event_today: dict = {"date": None, "sent": False}

    while True:
        now = datetime.now()

        # Kill switch — checked first, every loop.
        if deploy._kill_switch_exists():
            log.error("KILL SWITCH ARMED — flag at %s. Halting.", deploy.KILL_SWITCH)
            if execu.state.open_pos is not None:
                try:
                    pos = execu.state.open_pos
                    ltp_resp = get_ltp(groww, [f"{exchange}_{pos.trading_symbol}"], segment="FNO")
                    exit_prem = float(next(iter(ltp_resp.values())))
                    execu.close_position(exit_prem, reason="kill_switch", exchange=exchange, segment="FNO")
                    notify.notify_exit(symbol=pos.trading_symbol, qty=pos.qty,
                                          exit_premium=exit_prem,
                                          pnl=(exit_prem - pos.entry_premium) * pos.qty,
                                          reason="kill_switch",
                                          day_pnl=execu.state.realized_pnl)
                except Exception as e:
                    log.exception("kill-switch close failed: %s", e)
                    notify.notify_error(where="kill_switch_close", exc=e)
            log.error("Halted by kill switch. Exiting loop.")
            notify.notify_halt(reason="Kill switch armed",
                                day_pnl=execu.state.realized_pnl)
            _snap("halted", err="kill switch armed")
            break

        if not _market_open(now):
            log.info("market closed, sleeping 60s")
            _snap("market_closed")
            time.sleep(60)
            continue

        # ===== End-of-day forced exit (~15:15 IST) — never carry overnight =====
        if _past_eod_squareoff(now) and execu.state.open_pos is not None:
            try:
                pos = execu.state.open_pos
                ltp_resp = get_ltp(groww, [f"{exchange}_{pos.trading_symbol}"],
                                     segment="FNO")
                exit_prem = float(next(iter(ltp_resp.values())))
                pnl = (exit_prem - pos.entry_premium) * pos.qty
                execu.close_position(exit_prem, reason="eod_squareoff",
                                      exchange=exchange, segment="FNO")
                notify.notify_exit(symbol=pos.trading_symbol, qty=pos.qty,
                                      exit_premium=exit_prem, pnl=pnl,
                                      reason="eod_squareoff",
                                      day_pnl=execu.state.realized_pnl)
                log.info("EOD square-off complete pnl=%.2f", pnl)
            except Exception as e:
                log.exception("EOD close failed: %s", e)
                notify.notify_error(where="eod_squareoff", exc=e)

        # ===== Event-day check — block fresh entries on RBI/Budget/FOMC days =====
        block_entry, block_reason = events.should_block_entry(now)
        if block_entry:
            today = now.date()
            if notified_event_today["date"] != today and not notified_event_today["sent"]:
                ev = events.get_event_for(now)
                if ev:
                    notify.notify_event_day_skip(event_name=ev["name"],
                                                    severity=ev.get("severity", "info"))
                notified_event_today.update(date=today, sent=True)
            log.info("event day block: %s — sleeping 60s, no new entries", block_reason)
            _snap("running", err=f"event day: {block_reason}")
            time.sleep(60)
            continue

        # Fetch rolling window
        end = now
        start = end - timedelta(days=lookback_days)
        try:
            df = fetch_candles(groww, symbol, start, end, cfg.timeframe_min, exchange)
        except Exception as e:
            log.exception("fetch_candles failed: %s", e)
            _snap("running", err=f"fetch failed: {type(e).__name__}: {e}")
            time.sleep(30)
            continue

        if df.empty or len(df) < cfg.ema_slow + 5:
            log.warning("not enough bars yet, sleeping")
            _snap("running", err="warming up — not enough bars")
            time.sleep(30)
            continue

        sig_df = generate_signals(df, params)
        latest = sig_df.iloc[-1]
        signal = int(latest["signal"])
        spot = float(latest["close"])
        bar_ts = latest.name
        log.info("bar=%s spot=%.2f signal=%d open=%s",
                 bar_ts, spot, signal, execu.state.open_pos)
        _snap("running", spot=spot, signal=signal, bar_ts=bar_ts)

        # Reconcile
        pos = execu.state.open_pos
        want_side = "CE" if signal == 1 else ("PE" if signal == -1 else None)
        if pos and pos.side != want_side:
            try:
                ltp_resp = get_ltp(groww, [f"{exchange}_{pos.trading_symbol}"], segment="FNO")
                exit_prem = float(next(iter(ltp_resp.values())))
                pnl_close = (exit_prem - pos.entry_premium) * pos.qty
                old_symbol = pos.trading_symbol; old_qty = pos.qty
                execu.close_position(exit_prem, reason="signal_change", exchange=exchange, segment="FNO")
                notify.notify_exit(symbol=old_symbol, qty=old_qty,
                                      exit_premium=exit_prem, pnl=pnl_close,
                                      reason="signal_change",
                                      day_pnl=execu.state.realized_pnl)
                _snap("running", spot=spot, signal=signal, bar_ts=bar_ts)
            except Exception as e:
                log.exception("close failed: %s", e)
                notify.notify_error(where="close_position", exc=e)
                _snap("running", spot=spot, signal=signal, bar_ts=bar_ts, err=f"close failed: {e}")

        # Open
        if want_side and execu.can_open():
            try:
                expiry = (now + timedelta(days=(3 - now.weekday()) % 7)).strftime("%Y-%m-%d")
                chain = get_option_chain(groww, symbol, expiry, exchange=exchange)
                contract = find_atm_contract(chain, want_side)
                if not contract:
                    log.warning("no ATM %s contract found", want_side)
                    _snap("running", spot=spot, signal=signal, bar_ts=bar_ts,
                          err=f"no ATM {want_side} contract")
                else:
                    premium = float(contract.get("ltp", 0))
                    opened = execu.open_position(contract, want_side, premium, lot_size,
                                                    exchange=exchange, segment="FNO")
                    if opened and execu.state.open_pos is not None:
                        op = execu.state.open_pos
                        notify.notify_entry(side=op.side, symbol=op.trading_symbol,
                                              qty=op.qty, premium=op.entry_premium,
                                              strike=op.strike)
                    _snap("running", spot=spot, signal=signal, bar_ts=bar_ts)
            except Exception as e:
                log.exception("open failed: %s", e)
                notify.notify_error(where="open_position", exc=e)
                _snap("running", spot=spot, signal=signal, bar_ts=bar_ts, err=f"open failed: {e}")
        elif want_side and execu.state.halted:
            # Just halted — once-per-state notification
            r = execu.state.halt_reason or "halted"
            notify.notify_halt(reason=r, day_pnl=execu.state.realized_pnl)

        # Sleep until just after the next bar closes
        nxt = _next_bar_close(datetime.now(), cfg.timeframe_min)
        sleep_for = max((nxt - datetime.now()).total_seconds() + 2, 5)
        log.info("sleeping %.0fs until next bar close", sleep_for)
        time.sleep(sleep_for)


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.FileHandler(cfg.log_dir / f"live_{datetime.now():%Y%m%d}.log"),
            logging.StreamHandler(),
        ],
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default=cfg.underlying)
    ap.add_argument("--exchange", default=cfg.exchange)
    ap.add_argument("--kind", choices=["ema_cross", "supertrend"], default="ema_cross")
    ap.add_argument("--lookback-days", type=int, default=3)
    ap.add_argument("--lot-size", type=int, default=75)
    args = ap.parse_args()

    try:
        run(args.symbol, args.kind, args.exchange, args.lookback_days, args.lot_size)
    except KeyboardInterrupt:
        log.info("stopped by user")


if __name__ == "__main__":
    main()
