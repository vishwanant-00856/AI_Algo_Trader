"""SQLite-backed leaderboard for backtest runs.

Every backtest run is persisted with its config, params, and headline stats so
you can compare strategies across sessions, sort by any metric, and reload a
saved configuration into the dashboard.
"""
from __future__ import annotations
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import cfg

DB_PATH = cfg.cache_dir / "leaderboard.db"


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, (Path,)):
        return str(obj)
    return obj


def _serialize(d: Any) -> str:
    return json.dumps(d, default=_to_jsonable, sort_keys=True)


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    DB_PATH.parent.mkdir(exist_ok=True)
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                symbol TEXT NOT NULL,
                exchange TEXT NOT NULL,
                interval INTEGER NOT NULL,
                strategy TEXT NOT NULL,
                date_from TEXT NOT NULL,
                date_to TEXT NOT NULL,
                trades INTEGER,
                win_rate REAL,
                net_pnl REAL,
                sharpe REAL,
                sortino REAL,
                calmar REAL,
                profit_factor REAL,
                max_drawdown REAL,
                cagr REAL,
                params_json TEXT,
                config_json TEXT,
                notes TEXT
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_strategy ON runs(strategy)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_symbol ON runs(symbol)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_sharpe ON runs(sharpe DESC)")
        c.commit()


def save_run(*, symbol: str, exchange: str, interval: int, strategy: str,
             date_from: str, date_to: str, stats, params, bt_config,
             notes: str = "") -> int:
    init_db()
    with _conn() as c:
        cur = c.execute("""
            INSERT INTO runs (ts, symbol, exchange, interval, strategy,
                              date_from, date_to, trades, win_rate, net_pnl,
                              sharpe, sortino, calmar, profit_factor,
                              max_drawdown, cagr, params_json, config_json, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            symbol, exchange, int(interval), strategy,
            str(date_from), str(date_to),
            int(stats.trades), float(stats.win_rate), float(stats.net_pnl),
            float(stats.sharpe), float(stats.sortino), float(stats.calmar),
            float(stats.profit_factor) if stats.profit_factor != float("inf") else 9999.99,
            float(stats.max_drawdown), float(stats.cagr),
            _serialize(params), _serialize(bt_config), notes,
        ))
        c.commit()
        return cur.lastrowid


def list_runs(symbol: str | None = None, strategy: str | None = None,
              limit: int = 200) -> pd.DataFrame:
    init_db()
    where = []
    args: list = []
    if symbol:
        where.append("symbol = ?")
        args.append(symbol)
    if strategy:
        where.append("strategy = ?")
        args.append(strategy)
    sql = "SELECT * FROM runs"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY ts DESC LIMIT ?"
    args.append(int(limit))
    with _conn() as c:
        return pd.read_sql_query(sql, c, params=args)


def load_run(run_id: int) -> dict | None:
    init_db()
    with _conn() as c:
        row = c.execute("SELECT * FROM runs WHERE id = ?", (int(run_id),)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json") or "{}")
        d["config"] = json.loads(d.pop("config_json") or "{}")
        return d


def delete_run(run_id: int) -> None:
    init_db()
    with _conn() as c:
        c.execute("DELETE FROM runs WHERE id = ?", (int(run_id),))
        c.commit()


def update_notes(run_id: int, notes: str) -> None:
    init_db()
    with _conn() as c:
        c.execute("UPDATE runs SET notes = ? WHERE id = ?", (notes, int(run_id)))
        c.commit()
