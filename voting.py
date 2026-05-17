"""Multifactor / Alpha-combo signal voting — Kakushadze & Serur §3.6 / §3.20.

The paper's premise: combining N strategies via rank-averaging or vote
aggregation produces signals more robust than any individual strategy.
Our equivalent for retail: when the user picks N strategies in Setup,
optionally require M-of-N to agree before firing a trade.

Voting policies:

  - "any": legacy / no voting. Each strategy fires independently (current
    dashboard behavior — each strategy gets its own backtest result).
  - "agree": fire +1 only if ≥M strategies say +1 (no strategy says -1).
    Conservative, high-precision-low-recall.
  - "majority": fire +1 if (#+1 - #-1) ≥ M. Faster to react to consensus.
  - "all": fire only when ALL strategies agree. Most conservative.

`vote(...)` is pure — takes a list of signal Series (each with values in
{-1, 0, +1}, same index) and returns the aggregated Series. The caller
owns running each strategy through `generate_signals` and feeding the
results in.
"""
from __future__ import annotations

from typing import Iterable
import pandas as pd


def vote(
    signal_dfs: Iterable[pd.DataFrame],
    n_required: int = 2,
    policy: str = "agree",
) -> pd.Series:
    """Aggregate per-strategy signal columns into a single +1/-1/0 Series.

    Args:
      signal_dfs  : iterable of DataFrames, each must have a 'signal' column
                     with values in {-1, 0, +1}. All must share the same index.
      n_required  : minimum number of strategies that must vote in the same
                     direction (for "agree" / "majority" policies).
      policy      : "any" | "agree" | "majority" | "all".

    Returns:
      Series of aggregated signals (same index as the inputs).

    Raises:
      ValueError: if input list is empty or indexes don't align.
    """
    sigs = [df["signal"].astype(int) for df in signal_dfs]
    if not sigs:
        raise ValueError("vote(): need at least one strategy signal DataFrame")
    base_index = sigs[0].index
    for s in sigs[1:]:
        if not s.index.equals(base_index):
            raise ValueError(
                "vote(): signal indexes don't align — strategies must run on "
                "the same OHLCV window"
            )

    # Concat to a NxK matrix (rows = bars, cols = strategies)
    mat = pd.concat(sigs, axis=1)
    n_strats = len(sigs)
    longs = (mat ==  1).sum(axis=1)
    shorts = (mat == -1).sum(axis=1)

    if policy == "any":
        # Legacy fallback — emits +1 if any long, -1 if any short
        # (long wins ties).
        out = pd.Series(0, index=base_index, dtype=int)
        out[longs > 0] = 1
        out[(shorts > 0) & (longs == 0)] = -1
        return out

    if policy == "all":
        n_required = n_strats   # all must agree

    if policy in ("agree", "all"):
        out = pd.Series(0, index=base_index, dtype=int)
        out[(longs >= n_required) & (shorts == 0)] =  1
        out[(shorts >= n_required) & (longs == 0)] = -1
        return out

    if policy == "majority":
        # Net = longs - shorts. Fire when net >= n_required (or <= -n_required).
        net = longs - shorts
        out = pd.Series(0, index=base_index, dtype=int)
        out[net >=  n_required] =  1
        out[net <= -n_required] = -1
        return out

    raise ValueError(f"unknown voting policy: {policy!r}")
