"""FastAPI backend for The Terminal — exposes the Python modules over HTTP/WS
so any frontend (mobile, web, desktop) can drive them.

Run:  python api.py
Then: http://localhost:8000/docs

Auth: simple token via X-API-Token header. Set TERMINAL_API_TOKEN in .env.
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
import subprocess
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

import ai_assistant as ai
import deploy as deploy_mod
import leaderboard as lb
import presets
from auth import get_client
from backtest import BacktestConfig, run_backtest
from config import cfg
from data import fetch_candles, get_option_chain
from metrics import compute as compute_stats
from strategy import (
    PLUGIN_PARAMS, PLUGIN_SWEEP_AXES, STRATEGY_INFO, StrategyParams, list_strategies,
)

load_dotenv()
log = logging.getLogger("api")

API_TOKEN = os.getenv("TERMINAL_API_TOKEN", "dev-token-change-me")
LIVE_STATE_PATH = cfg.cache_dir / "live_state.json"
RUNNER_PID_PATH = cfg.cache_dir / "live_runner.pid"
ROOT = Path(__file__).parent

app = FastAPI(title="The Terminal API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten for prod
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------- auth
def _check_auth(x_api_token: str | None) -> None:
    if not x_api_token or x_api_token != API_TOKEN:
        raise HTTPException(status_code=401, detail="Bad or missing X-API-Token")


# ----------------------------------------------------------------- in-memory state
class _State:
    runs: dict[str, tuple[Any, Any]] = {}
    df: pd.DataFrame | None = None

S = _State()


# ----------------------------------------------------------------- models
class SetupConfig(BaseModel):
    symbol: str = "NIFTY"
    exchange: str = "NSE"
    asset_class: str = "options"
    interval: int = 5
    start_date: str = Field(..., description="YYYY-MM-DD")
    end_date: str = Field(..., description="YYYY-MM-DD")
    strategies: list[str] = ["ema_cross"]
    capital: float = 100_000
    daily_loss_cap: float = 5_000
    lot_size: int = 75
    strike_step: float = 50.0
    sl_pct: float = 30.0
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 25.0
    slippage_pct: float = 0.5
    cost_per_lot: float = 60.0
    iv: float = 0.15
    ema_fast: int = 9
    ema_slow: int = 21
    rsi_period: int = 14
    adx_min: float = 0.0


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []          # [{"role": "user"|"assistant", "content": "..."}]
    context: dict = {}                # optional state snapshot for system prompt


class OrderRequest(BaseModel):
    symbol: str
    side: str                          # BUY | SELL
    qty: int
    exchange: str = "NSE"
    segment: str = "FNO"
    notes: str = ""


class PluginSaveRequest(BaseModel):
    filename: str
    code: str


# ----------------------------------------------------------------- helpers
def _stats_to_dict(s) -> dict:
    return {
        "trades": int(s.trades),
        "wins": int(s.wins),
        "losses": int(s.losses),
        "win_rate": float(s.win_rate),
        "net_pnl": float(s.net_pnl),
        "avg_win": float(s.avg_win),
        "avg_loss": float(s.avg_loss),
        "best": float(s.best),
        "worst": float(s.worst),
        "profit_factor": float(s.profit_factor) if s.profit_factor != float("inf") else 9999.99,
        "expectancy": float(s.expectancy),
        "sharpe": float(s.sharpe),
        "sortino": float(s.sortino),
        "calmar": float(s.calmar),
        "max_drawdown": float(s.max_drawdown),
        "max_drawdown_pct": float(s.max_drawdown_pct),
        "cagr": float(s.cagr),
        "return_on_capital_pct": float(s.return_on_capital_pct),
        "longest_winning_streak": int(s.longest_winning_streak),
        "longest_losing_streak": int(s.longest_losing_streak),
        "avg_hold_min": float(s.avg_hold_min),
        "time_in_market_pct": float(s.time_in_market_pct),
    }


def _trades_to_list(summary: pd.DataFrame, sl_pct: float) -> list[dict]:
    if summary.empty:
        return []
    df = summary.copy()
    df["entry_ts"] = pd.to_datetime(df["entry_ts"])
    df["exit_ts"] = pd.to_datetime(df["exit_ts"])
    df["hold_min"] = ((df["exit_ts"] - df["entry_ts"]).dt.total_seconds() / 60).round(1)
    risk = (df["entry_premium"].abs() * df["qty"] * sl_pct / 100).replace(0, float("nan"))
    df["R"] = (df["pnl"] / risk).round(2)
    df["entry_ts"] = df["entry_ts"].astype(str)
    df["exit_ts"] = df["exit_ts"].astype(str)
    return df.fillna("").to_dict("records")


def _equity_to_list(eq: pd.DataFrame) -> list[dict]:
    if eq.empty:
        return []
    out = eq.reset_index().rename(columns={"index": "ts"})
    out["ts"] = out["ts"].astype(str)
    return out.to_dict("records")


# ----------------------------------------------------------------- meta endpoints
@app.get("/api/health")
def health():
    return {"ok": True, "version": "1.0", "ts": datetime.now().isoformat()}


@app.get("/api/strategies")
def get_strategies(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    return [
        {
            "name": k,
            "title": STRATEGY_INFO.get(k, (k, ""))[0],
            "hint": STRATEGY_INFO.get(k, ("", ""))[1],
            "is_plugin": k in PLUGIN_PARAMS,
        }
        for k in list_strategies()
    ]


@app.get("/api/presets")
def get_presets(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    out = {}
    for label, p in presets.by_label().items():
        if p is None:
            continue
        out[label] = {
            "symbol": p.symbol,
            "asset_class": p.asset_class,
            "exchange": p.exchange,
            "lot_size": p.lot_size,
            "strike_step": p.strike_step,
            "notes": p.notes,
        }
    return out


@app.get("/api/account")
def get_account(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    if cfg.access_token:
        auth_method, status = "Access Token", "Ready"
    elif cfg.api_key and cfg.totp_secret:
        auth_method, status = "API Key + TOTP", "Ready"
    elif cfg.api_key and cfg.api_secret:
        auth_method, status = "API Key + Secret", "Daily approval needed"
    else:
        auth_method, status = "Not configured", "Set creds in .env"
    return {
        "mode": "DRY_RUN" if cfg.dry_run else "LIVE",
        "capital": cfg.capital,
        "daily_loss_cap": cfg.max_daily_loss,
        "max_concurrent_positions": cfg.max_concurrent_positions,
        "broker": "Groww",
        "exchange": cfg.exchange,
        "timeframe_min": cfg.timeframe_min,
        "underlying": cfg.underlying,
        "ema_fast": cfg.ema_fast,
        "ema_slow": cfg.ema_slow,
        "premium_sl_pct": cfg.premium_sl_pct,
        "trail_target_pct": cfg.trail_target_pct,
        "auth_method": auth_method,
        "auth_status": status,
    }


# ----------------------------------------------------------------- backtest
@app.post("/api/backtest/run")
def run_backtest_endpoint(req: SetupConfig, x_api_token: str | None = Header(default=None)):
    """Synchronous run — fine for backtests up to a few seconds. For longer
    sweeps consider a job queue (deferred)."""
    _check_auth(x_api_token)
    try:
        groww = get_client()
        df = fetch_candles(
            groww, req.symbol,
            datetime.combine(date.fromisoformat(req.start_date), datetime.min.time()),
            datetime.combine(date.fromisoformat(req.end_date), datetime.min.time()),
            req.interval, req.exchange,
        )
    except Exception as e:
        raise HTTPException(500, f"data fetch failed: {type(e).__name__}: {e}")

    if df.empty:
        raise HTTPException(400, "no candles returned for this window")

    S.df = df
    S.runs.clear()
    bt_cfg = BacktestConfig(
        asset_class=req.asset_class,
        capital=req.capital, daily_loss_cap=req.daily_loss_cap,
        lot_size=req.lot_size, strike_step=req.strike_step, iv=req.iv,
        slippage_pct=req.slippage_pct, cost_per_lot=req.cost_per_lot,
        premium_sl_pct=req.sl_pct,
        risk_per_trade_pct=req.risk_per_trade_pct,
        max_position_pct=req.max_position_pct,
    )
    results = []
    for kind in req.strategies:
        params = StrategyParams(
            kind=kind,
            ema_fast=req.ema_fast, ema_slow=req.ema_slow,
            rsi_period=req.rsi_period,
            adx_period=14, adx_min=req.adx_min,
        )
        result = run_backtest(df, params, bt_cfg)
        stats = compute_stats(result.summary, result.equity_curve, result.daily_pnl, req.capital)
        S.runs[kind] = (result, stats)
        # Auto-save to leaderboard
        if stats.trades > 0:
            try:
                lb.save_run(
                    symbol=req.symbol, exchange=req.exchange, interval=req.interval,
                    strategy=kind, date_from=req.start_date, date_to=req.end_date,
                    stats=stats, params=params, bt_config=bt_cfg,
                )
            except Exception as e:
                log.warning("leaderboard save failed: %s", e)
        results.append({
            "strategy": kind,
            "stats": _stats_to_dict(stats),
            "equity_curve": _equity_to_list(result.equity_curve),
        })
    return {"bars": len(df), "results": results}


@app.get("/api/backtest/trades/{strategy}")
def get_trades(strategy: str, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    if strategy not in S.runs:
        raise HTTPException(404, f"no run for strategy {strategy}")
    result, _ = S.runs[strategy]
    return _trades_to_list(result.summary, sl_pct=30.0)


@app.get("/api/backtest/runs")
def list_active_runs(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    return [
        {"strategy": k, "stats": _stats_to_dict(s)}
        for k, (_, s) in S.runs.items()
    ]


# ----------------------------------------------------------------- live runner
@app.get("/api/live/state")
def live_state(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    if not LIVE_STATE_PATH.exists():
        return {"running": False, "state": None}
    try:
        state = json.loads(LIVE_STATE_PATH.read_text())
    except Exception:
        return {"running": False, "state": None}
    pid = _runner_pid_alive()
    return {"running": pid is not None, "pid": pid, "state": state}


def _runner_pid_alive() -> int | None:
    if not RUNNER_PID_PATH.exists():
        return None
    try:
        pid = int(RUNNER_PID_PATH.read_text().strip())
    except (ValueError, OSError):
        return None
    try:
        os.kill(pid, 0)
        return pid
    except (OSError, ProcessLookupError):
        return None


@app.post("/api/live/start")
def live_start(req: SetupConfig, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    if _runner_pid_alive():
        raise HTTPException(400, "runner already running")
    if not req.strategies:
        raise HTTPException(400, "no strategies picked")
    cmd = [
        "python", "main.py",
        "--symbol", req.symbol,
        "--exchange", req.exchange,
        "--kind", req.strategies[0],
        "--lot-size", str(int(req.lot_size)),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        cwd=str(ROOT),
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                      | getattr(subprocess, "DETACHED_PROCESS", 0),
    )
    RUNNER_PID_PATH.write_text(str(proc.pid))
    return {"started": True, "pid": proc.pid}


@app.post("/api/live/stop")
def live_stop(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    pid = _runner_pid_alive()
    if not pid:
        raise HTTPException(400, "runner not running")
    try:
        import signal as _sig
        try:
            os.kill(pid, _sig.SIGTERM)
        except (AttributeError, OSError):
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], check=False)
        if RUNNER_PID_PATH.exists():
            RUNNER_PID_PATH.unlink()
        return {"stopped": True, "pid": pid}
    except Exception as e:
        raise HTTPException(500, f"stop failed: {e}")


@app.get("/api/live/log")
def live_log(lines: int = 30, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    log_file = cfg.log_dir / f"live_{datetime.now():%Y%m%d}.log"
    if not log_file.exists():
        return {"lines": []}
    try:
        all_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"lines": all_lines[-lines:]}
    except Exception as e:
        raise HTTPException(500, f"read failed: {e}")


@app.websocket("/ws/live")
async def live_ws(websocket: WebSocket, token: str = Query(default="")):
    if token != API_TOKEN:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        last_state = None
        while True:
            state = None
            if LIVE_STATE_PATH.exists():
                try:
                    state = json.loads(LIVE_STATE_PATH.read_text())
                except Exception:
                    pass
            pid = _runner_pid_alive()
            payload = {"running": pid is not None, "pid": pid, "state": state,
                        "ts": datetime.now().isoformat()}
            if payload != last_state:
                await websocket.send_json(payload)
                last_state = payload
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass


# ----------------------------------------------------------------- deploy / kill switch
@app.get("/api/deploy/gates")
def get_gates(symbol: str = "NIFTY", strategy: str = "ema_cross",
               x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    gates = deploy_mod.check_gates(symbol, strategy)
    return [
        {"name": g.name, "description": g.description, "passed": g.passed, "detail": g.detail}
        for g in gates
    ]


@app.post("/api/deploy/killswitch/arm")
def arm_killswitch(reason: str = "manual via API",
                    x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    deploy_mod.arm_kill_switch(reason)
    return {"armed": True, "path": str(deploy_mod.KILL_SWITCH)}


@app.post("/api/deploy/killswitch/disarm")
def disarm_killswitch(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    return {"disarmed": deploy_mod.disarm_kill_switch()}


@app.get("/api/deploy/killswitch/state")
def killswitch_state(x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    return {"armed": deploy_mod.KILL_SWITCH.exists()}


# ----------------------------------------------------------------- options chain
@app.get("/api/options/chain")
def options_chain(symbol: str, expiry: str, exchange: str = "NSE",
                   x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    try:
        chain = get_option_chain(get_client(), symbol, expiry, exchange=exchange)
        return chain
    except Exception as e:
        raise HTTPException(500, f"option chain fetch failed: {e}")


# ----------------------------------------------------------------- leaderboard / history
@app.get("/api/history")
def get_history(limit: int = 100, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    df = lb.list_runs(limit=limit)
    if df.empty:
        return []
    return df.astype(object).where(df.notna(), None).to_dict("records")


# ----------------------------------------------------------------- AI chat (streaming)
@app.post("/api/ai/chat")
async def ai_chat(req: ChatRequest, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    if not cfg.anthropic_api_key:
        raise HTTPException(503, "ANTHROPIC_API_KEY not set")

    ctx = req.context or {}
    system = ai.make_system_prompt(
        symbol=ctx.get("symbol", "NIFTY"),
        exchange=ctx.get("exchange", "NSE"),
        asset_class=ctx.get("asset_class", "options"),
        interval=int(ctx.get("interval", 5)),
        date_window=ctx.get("date_window", ""),
        capital=float(ctx.get("capital", cfg.capital)),
        daily_loss_cap=float(ctx.get("daily_loss_cap", cfg.max_daily_loss)),
        risk_per_trade=float(ctx.get("risk_per_trade", 1.0)),
        max_position=float(ctx.get("max_position", 25.0)),
        active_strategies=list(ctx.get("strategies", [])),
        dry_run=cfg.dry_run,
        backtest_snapshot=ctx.get("backtest_snapshot", ""),
        market_snapshot=ctx.get("market_snapshot", ""),
    )

    messages = req.history + [{"role": "user", "content": req.message}]

    async def event_stream():
        try:
            for chunk in ai.chat_stream(
                messages=messages, model=cfg.anthropic_model,
                api_key=cfg.anthropic_api_key, system=system,
            ):
                yield {"event": "delta", "data": json.dumps({"text": chunk})}
                await asyncio.sleep(0)  # yield control
            yield {"event": "done", "data": "{}"}
        except Exception as e:
            yield {"event": "error", "data": json.dumps({"message": str(e)})}

    return EventSourceResponse(event_stream())


@app.post("/api/ai/save_plugin")
def save_plugin(req: PluginSaveRequest, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    ok, msg = ai.save_plugin(req.filename, req.code)
    if not ok:
        raise HTTPException(400, msg)
    return {"saved": True, "message": msg}


@app.post("/api/ai/place_order")
def place_order(req: OrderRequest, x_api_token: str | None = Header(default=None)):
    _check_auth(x_api_token)
    artifact = ai.OrderArtifact(
        symbol=req.symbol, side=req.side, qty=req.qty,
        exchange=req.exchange, segment=req.segment, notes=req.notes, raw="",
    )
    try:
        client = get_client() if not cfg.dry_run else None
    except Exception:
        client = None
    ok, msg = ai.execute_order(artifact, client, cfg.dry_run)
    if not ok:
        raise HTTPException(500, msg)
    return {"placed": True, "message": msg, "dry_run": cfg.dry_run}


# ----------------------------------------------------------------- entry
if __name__ == "__main__":
    import uvicorn
    print(f"\n  API token (set in .env as TERMINAL_API_TOKEN):")
    print(f"  {API_TOKEN}\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
