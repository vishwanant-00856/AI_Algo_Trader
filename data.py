"""Market data: historical OHLCV, LTP, and option-chain helpers.

The Groww historical endpoint enforces lookback windows per interval:
  1m: 7d, 5m: 15d, 10m: 30d, 60m: 150d, 240m: 365d, 1d: 1080d.
We chunk requests automatically when the user asks for more.
"""
from __future__ import annotations
import logging
import time
from datetime import datetime, timedelta
from typing import Iterable

import pandas as pd

log = logging.getLogger(__name__)

INTERVAL_MAX_DAYS = {1: 7, 5: 15, 10: 30, 60: 150, 240: 365, 1440: 1080}


def _exchange_const(groww, name: str):
    return getattr(groww, f"EXCHANGE_{name.upper()}")


def _segment_const(groww, name: str):
    return getattr(groww, f"SEGMENT_{name.upper()}")


def fetch_candles(
    groww,
    trading_symbol: str,
    start: datetime,
    end: datetime,
    interval_min: int = 5,
    exchange: str = "NSE",
    segment: str = "CASH",
) -> pd.DataFrame:
    """Return OHLCV DataFrame indexed by timestamp, chunking long ranges."""
    max_days = INTERVAL_MAX_DAYS.get(interval_min)
    if max_days is None:
        raise ValueError(f"Unsupported interval_in_minutes={interval_min}")

    frames: list[pd.DataFrame] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=max_days), end)
        log.info("fetch_candles %s %s..%s @%dm", trading_symbol, cursor, chunk_end, interval_min)
        resp = groww.get_historical_candle_data(
            trading_symbol=trading_symbol,
            exchange=_exchange_const(groww, exchange),
            segment=_segment_const(groww, segment),
            start_time=cursor.strftime("%Y-%m-%d %H:%M:%S"),
            end_time=chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
            interval_in_minutes=interval_min,
        )
        candles = resp.get("candles") if isinstance(resp, dict) else resp
        if candles:
            df = pd.DataFrame(candles, columns=["ts", "open", "high", "low", "close", "volume"])
            # Groww returns epoch seconds; coerce to UTC then to IST naive for clarity.
            df["ts"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            frames.append(df)
        cursor = chunk_end
        time.sleep(0.1)  # stay under rate limits

    if not frames:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]).set_index("ts")
    out = pd.concat(frames).drop_duplicates("ts").sort_values("ts").set_index("ts")
    return out


def get_ltp(groww, exchange_symbols: Iterable[str], segment: str = "CASH") -> dict[str, float]:
    """exchange_symbols like ('NSE_NIFTY', 'NSE_RELIANCE'). Returns {sym: ltp}."""
    return groww.get_ltp(
        segment=_segment_const(groww, segment),
        exchange_trading_symbols=tuple(exchange_symbols),
    )


def get_option_chain(groww, underlying: str, expiry: str, exchange: str = "NSE") -> dict:
    """expiry format: YYYY-MM-DD. Returns full chain incl. greeks/IV/OI."""
    return groww.get_option_chain(
        exchange=_exchange_const(groww, exchange),
        underlying=underlying,
        expiry_date=expiry,
    )


def pick_atm_strike(spot: float, strikes: Iterable[float]) -> float:
    return min(strikes, key=lambda k: abs(k - spot))


def find_atm_contract(chain: dict, side: str) -> dict | None:
    """side='CE' or 'PE'. Returns the ATM contract dict from option chain payload."""
    spot = chain.get("underlying_ltp") or chain.get("ltp")
    strikes_obj = chain.get("strikes") or {}
    if not spot or not strikes_obj:
        return None
    atm = pick_atm_strike(spot, [float(k) for k in strikes_obj.keys()])
    leg = strikes_obj.get(str(int(atm))) or strikes_obj.get(str(atm)) or {}
    return leg.get(side.upper())
