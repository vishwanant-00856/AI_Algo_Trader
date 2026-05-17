"""Centralized config loaded from .env. Import `cfg` everywhere."""
from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
# override=True so values in .env take precedence over any stale shell env vars
load_dotenv(ROOT / ".env", override=True)


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    api_key: str
    totp_secret: str
    api_secret: str
    access_token: str

    anthropic_api_key: str
    anthropic_model: str

    capital: float
    max_daily_loss: float
    max_concurrent_positions: int
    max_trades_per_day: int           # 0 = unlimited
    max_consecutive_losses: int       # 0 = unlimited (streak halt off)

    underlying: str
    exchange: str
    timeframe_min: int
    ema_fast: int
    ema_slow: int
    premium_sl_pct: float
    trail_target_pct: float

    dry_run: bool

    log_dir: Path = ROOT / "logs"
    cache_dir: Path = ROOT / "data_cache"


cfg = Config(
    api_key=os.getenv("GROWW_API_KEY", ""),
    totp_secret=os.getenv("GROWW_TOTP_SECRET", ""),
    api_secret=os.getenv("GROWW_API_SECRET", ""),
    access_token=os.getenv("GROWW_ACCESS_TOKEN", ""),
    anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
    anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
    capital=float(os.getenv("TRADING_CAPITAL", "100000")),
    max_daily_loss=float(os.getenv("MAX_DAILY_LOSS", "5000")),
    max_concurrent_positions=int(os.getenv("MAX_CONCURRENT_POSITIONS", "1")),
    max_trades_per_day=int(os.getenv("MAX_TRADES_PER_DAY", "0")),
    max_consecutive_losses=int(os.getenv("MAX_CONSECUTIVE_LOSSES", "0")),
    underlying=os.getenv("UNDERLYING", "NIFTY"),
    exchange=os.getenv("EXCHANGE", "NSE"),
    timeframe_min=int(os.getenv("TIMEFRAME_MIN", "5")),
    ema_fast=int(os.getenv("EMA_FAST", "9")),
    ema_slow=int(os.getenv("EMA_SLOW", "21")),
    premium_sl_pct=float(os.getenv("PREMIUM_STOP_LOSS_PCT", "30")),
    trail_target_pct=float(os.getenv("TRAIL_TARGET_PCT", "20")),
    dry_run=_bool("DRY_RUN", True),
)

cfg.log_dir.mkdir(exist_ok=True)
cfg.cache_dir.mkdir(exist_ok=True)
