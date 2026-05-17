"""Symbol presets — F&O lot sizes and strike steps for common Indian instruments.

These get out of date as NSE revises lot sizes (typically once per quarter).
Verify against the current NSE/BSE/MCX contract specs before going live.
Last refreshed: 2026-05-02.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class SymbolPreset:
    symbol: str
    asset_class: str   # "options" or "equity"
    exchange: str
    lot_size: int
    strike_step: float
    notes: str = ""


# Indices (options-only)
INDICES = [
    SymbolPreset("NIFTY", "options", "NSE", 75, 50.0, "Weekly Thursday expiry"),
    SymbolPreset("BANKNIFTY", "options", "NSE", 30, 100.0, "Weekly Wednesday expiry (was Thursday)"),
    SymbolPreset("FINNIFTY", "options", "NSE", 65, 50.0, "Weekly Tuesday expiry"),
    SymbolPreset("MIDCPNIFTY", "options", "NSE", 120, 25.0, "Weekly Monday expiry"),
    SymbolPreset("SENSEX", "options", "BSE", 20, 100.0, "Weekly Friday expiry"),
    SymbolPreset("BANKEX", "options", "BSE", 30, 100.0, ""),
]

# F&O stocks (lot sizes change quarterly)
STOCK_OPTIONS = [
    SymbolPreset("RELIANCE", "options", "NSE", 250, 10.0),
    SymbolPreset("TCS", "options", "NSE", 175, 50.0),
    SymbolPreset("INFY", "options", "NSE", 400, 25.0),
    SymbolPreset("HDFCBANK", "options", "NSE", 550, 25.0),
    SymbolPreset("ICICIBANK", "options", "NSE", 700, 10.0),
    SymbolPreset("SBIN", "options", "NSE", 1500, 5.0),
    SymbolPreset("BHARTIARTL", "options", "NSE", 950, 25.0),
    SymbolPreset("LT", "options", "NSE", 425, 50.0),
    SymbolPreset("AXISBANK", "options", "NSE", 625, 10.0),
    SymbolPreset("KOTAKBANK", "options", "NSE", 400, 25.0),
    SymbolPreset("ITC", "options", "NSE", 1600, 5.0),
    SymbolPreset("HINDUNILVR", "options", "NSE", 300, 25.0),
    SymbolPreset("MARUTI", "options", "NSE", 50, 100.0),
    SymbolPreset("TITAN", "options", "NSE", 175, 50.0),
    SymbolPreset("ADANIENT", "options", "NSE", 250, 25.0),
    SymbolPreset("TATAMOTORS", "options", "NSE", 800, 10.0),
    SymbolPreset("WIPRO", "options", "NSE", 1000, 5.0),
    SymbolPreset("ASIANPAINT", "options", "NSE", 200, 50.0),
]

# Equity (cash) — same symbols, but lot_size=1 (any quantity)
EQUITY = [
    SymbolPreset(p.symbol, "equity", p.exchange, 1, 0.0)
    for p in STOCK_OPTIONS
]

# Commodities (MCX)
COMMODITIES = [
    SymbolPreset("CRUDEOIL", "options", "MCX", 100, 50.0, "Crude oil futures + options"),
    SymbolPreset("NATURALGAS", "options", "MCX", 1250, 5.0, ""),
    SymbolPreset("GOLD", "options", "MCX", 100, 100.0, ""),
    SymbolPreset("SILVER", "options", "MCX", 30, 100.0, ""),
    SymbolPreset("COPPER", "options", "MCX", 2500, 5.0, ""),
]

ALL_PRESETS = INDICES + STOCK_OPTIONS + EQUITY + COMMODITIES


def by_label() -> dict[str, SymbolPreset]:
    """Returns a label→preset dict suitable for a UI dropdown."""
    out = {"(custom — set manually)": None}
    for p in INDICES:
        out[f"Index Options · {p.symbol} ({p.exchange})"] = p
    for p in STOCK_OPTIONS:
        out[f"Stock Options · {p.symbol}"] = p
    for p in EQUITY:
        out[f"Equity Cash · {p.symbol}"] = p
    for p in COMMODITIES:
        out[f"Commodity · {p.symbol} ({p.exchange})"] = p
    return out


def lookup(symbol: str, asset_class: str) -> SymbolPreset | None:
    for p in ALL_PRESETS:
        if p.symbol == symbol and p.asset_class == asset_class:
            return p
    return None
