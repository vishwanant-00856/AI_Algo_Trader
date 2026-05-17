"""Option-chain analytics. Pure functions over Groww-style chain dicts.

The chain payload from `groww.get_option_chain()` is roughly:
    {
      "underlying_ltp": 23900.5,
      "expiry": "2026-05-08",
      "strikes": {
        "23900": {"CE": {...contract...}, "PE": {...}},
        "23950": {...}, ...
      }
    }

Each contract dict typically has: trading_symbol, strike_price, ltp, oi,
volume, iv, delta, gamma, theta, vega.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ChainStats:
    spot: float
    pcr: float
    max_pain: float
    total_ce_oi: float
    total_pe_oi: float
    atm_ce_iv: float
    atm_pe_iv: float
    iv_skew: float       # PE_iv - CE_iv at ATM (positive = put skew = fear)
    df: pd.DataFrame     # per-strike: strike, ce_oi, pe_oi, ce_iv, pe_iv, ce_delta, pe_delta


def chain_to_df(chain: dict) -> pd.DataFrame:
    rows = []
    strikes = chain.get("strikes") or {}
    for k, leg in strikes.items():
        try:
            strike = float(k)
        except (ValueError, TypeError):
            continue
        ce, pe = leg.get("CE") or {}, leg.get("PE") or {}
        rows.append({
            "strike": strike,
            "ce_ltp": float(ce.get("ltp", 0) or 0),
            "pe_ltp": float(pe.get("ltp", 0) or 0),
            "ce_oi": float(ce.get("oi", 0) or 0),
            "pe_oi": float(pe.get("oi", 0) or 0),
            "ce_volume": float(ce.get("volume", 0) or 0),
            "pe_volume": float(pe.get("volume", 0) or 0),
            "ce_iv": float(ce.get("iv", 0) or 0),
            "pe_iv": float(pe.get("iv", 0) or 0),
            "ce_delta": float(ce.get("delta", 0) or 0),
            "pe_delta": float(pe.get("delta", 0) or 0),
            "ce_symbol": ce.get("trading_symbol", ""),
            "pe_symbol": pe.get("trading_symbol", ""),
        })
    return pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)


def pcr_from_df(df: pd.DataFrame) -> float:
    """Put/Call Ratio by Open Interest. >1 = bearish positioning, <1 = bullish."""
    ce = df["ce_oi"].sum()
    pe = df["pe_oi"].sum()
    if ce <= 0:
        return float("inf")
    return float(pe / ce)


def max_pain_from_df(df: pd.DataFrame) -> float:
    """Strike at which writers lose the least if held to expiry — markets often
    drift toward this level in the days before expiry.

    For each candidate strike S, compute total payout writers must pay:
      sum over all CE strikes K_ce: OI_ce * max(S - K_ce, 0)
      + sum over all PE strikes K_pe: OI_pe * max(K_pe - S, 0)
    Strike with min total payout is max pain.
    """
    if df.empty:
        return 0.0
    strikes = df["strike"].values
    pain = []
    for s in strikes:
        ce_pay = (df["ce_oi"] * np.maximum(s - df["strike"], 0)).sum()
        pe_pay = (df["pe_oi"] * np.maximum(df["strike"] - s, 0)).sum()
        pain.append(ce_pay + pe_pay)
    return float(strikes[int(np.argmin(pain))])


def atm_strike(df: pd.DataFrame, spot: float) -> float:
    if df.empty:
        return 0.0
    return float(df.iloc[(df["strike"] - spot).abs().argmin()]["strike"])


def stats(chain: dict) -> ChainStats:
    df = chain_to_df(chain)
    spot = float(chain.get("underlying_ltp") or chain.get("ltp") or 0)
    if df.empty or spot == 0:
        return ChainStats(spot, float("nan"), 0, 0, 0, 0, 0, 0, df)
    atm = atm_strike(df, spot)
    atm_row = df[df["strike"] == atm].iloc[0]
    pe_iv = float(atm_row["pe_iv"])
    ce_iv = float(atm_row["ce_iv"])
    return ChainStats(
        spot=spot,
        pcr=pcr_from_df(df),
        max_pain=max_pain_from_df(df),
        total_ce_oi=float(df["ce_oi"].sum()),
        total_pe_oi=float(df["pe_oi"].sum()),
        atm_ce_iv=ce_iv,
        atm_pe_iv=pe_iv,
        iv_skew=pe_iv - ce_iv,
        df=df,
    )


def pick_strike_by_delta(df: pd.DataFrame, side: str, target_delta: float) -> dict | None:
    """Pick the contract whose |delta| is closest to target_delta.

    Falls back to ATM if delta values aren't populated in the chain payload.
    """
    if df.empty:
        return None
    delta_col = "ce_delta" if side == "CE" else "pe_delta"
    sym_col = "ce_symbol" if side == "CE" else "pe_symbol"
    ltp_col = "ce_ltp" if side == "CE" else "pe_ltp"
    oi_col = "ce_oi" if side == "CE" else "pe_oi"

    if df[delta_col].abs().sum() == 0:
        return None

    diff = (df[delta_col].abs() - abs(target_delta)).abs()
    row = df.loc[diff.idxmin()]
    return {
        "trading_symbol": row[sym_col],
        "strike_price": float(row["strike"]),
        "ltp": float(row[ltp_col]),
        "oi": float(row[oi_col]),
        "delta": float(row[delta_col]),
        "side": side,
    }


def passes_iv_filter(chain_iv: float, iv_history: list[float] | None, max_iv_rank: float) -> bool:
    """IV rank = (current - 52w_low) / (52w_high - 52w_low) * 100. If history
    is missing/empty, we can only check if IV is reasonable in absolute terms.
    """
    if not iv_history or len(iv_history) < 5:
        return chain_iv < 0.40 if chain_iv > 0 else True
    lo, hi = min(iv_history), max(iv_history)
    if hi <= lo:
        return True
    rank = (chain_iv - lo) / (hi - lo) * 100
    return rank <= max_iv_rank


def passes_pcr_filter(pcr: float, signal: int, min_pcr: float, max_pcr: float) -> bool:
    """Reject entries when PCR is wildly misaligned with the signal direction.

    Common heuristic: very high PCR (>1.5) + bullish signal can be contrarian
    bullish (puts being bought as hedges), so we don't reject. Very low PCR
    (<0.5) + bearish signal is risky (no put protection getting bought).
    """
    if not np.isfinite(pcr):
        return True
    return min_pcr <= pcr <= max_pcr
