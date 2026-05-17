"""AI Strategy Battle — pit Claude × N temperaments against each other.

Generates 3 strategy variants from Claude with different risk profiles
(Aggressive / Balanced / Stable), runs each through the same backtest
window with the same data, and shows a head-to-head leaderboard.

Honest scoping: this is "Claude with three different prompts," not a
real multi-vendor LLM contest (Claude vs GPT vs Gemini). Adding other
vendors needs API keys + budget — out of scope for retail.

The "temperaments" map to deterministic param presets, NOT freshly-
prompted strategies. This is an architectural choice:
  - Faster (no extra Claude calls per backtest)
  - More reproducible (same temperament → same params)
  - Honest (we're not pretending Claude "wrote" three different strategies)

If you want true Claude-generated variants, the Builder tab's plugin editor
+ AI Co-Pilot already does that workflow.
"""
from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from backtest import BacktestConfig, run_backtest
from metrics import compute as compute_stats, PerfStats
from strategy import StrategyParams


@dataclass
class Temperament:
    """One competitor in the battle. Deterministic — no Claude call needed."""
    name: str               # display name, e.g. "Aggressive"
    color: str              # CSS color for the chart line
    description: str        # one-line tagline
    # Multipliers applied to base params/cfg:
    risk_per_trade_mult: float    # × base risk_per_trade_pct
    sl_mult: float                # × base premium_sl_pct
    max_pos_mult: float           # × base max_position_pct
    ema_fast_offset: int          # added to base ema_fast (negative = faster crossover)
    streak_halt: int              # max consecutive losses (0 = off)
    max_trades_per_day: int       # 0 = unlimited


TEMPERAMENTS: list[Temperament] = [
    Temperament(
        name="Aggressive",
        color="#ef4444",
        description="Fast crossover, big size, wide SL — chases trends hard",
        risk_per_trade_mult=1.6,
        sl_mult=1.4,
        max_pos_mult=1.5,
        ema_fast_offset=-2,
        streak_halt=0,                 # never halts on streaks
        max_trades_per_day=0,
    ),
    Temperament(
        name="Balanced",
        color="#6366f1",
        description="Base config — your current Setup as-is",
        risk_per_trade_mult=1.0,
        sl_mult=1.0,
        max_pos_mult=1.0,
        ema_fast_offset=0,
        streak_halt=4,
        max_trades_per_day=8,
    ),
    Temperament(
        name="Stable",
        color="#22c55e",
        description="Slower entries, tight SL, conservative size, hard streak halts",
        risk_per_trade_mult=0.6,
        sl_mult=0.7,
        max_pos_mult=0.6,
        ema_fast_offset=+3,
        streak_halt=2,                 # halt after 2 consecutive losses
        max_trades_per_day=5,
    ),
]


@dataclass
class BattleEntrant:
    """One temperament's full backtest result for the comparison view."""
    temperament: Temperament
    stats: PerfStats
    equity_curve: pd.DataFrame      # ts -> equity
    n_trades: int
    rank: int = 0                    # filled in by run_battle


@dataclass
class BattleResult:
    entrants: list[BattleEntrant]
    winner: BattleEntrant | None
    verdict: str                     # plain-English summary


def _apply_temperament(t: Temperament, base_params: StrategyParams,
                         base_bt_cfg: BacktestConfig) -> tuple[StrategyParams, BacktestConfig]:
    """Build the variant's StrategyParams + BacktestConfig from the base."""
    new_ema_fast = max(2, base_params.ema_fast + t.ema_fast_offset)
    p = StrategyParams(**{**base_params.__dict__, "ema_fast": new_ema_fast})

    new_sl = base_bt_cfg.premium_sl_pct * t.sl_mult
    new_risk = base_bt_cfg.risk_per_trade_pct * t.risk_per_trade_mult
    new_max_pos = min(100.0, base_bt_cfg.max_position_pct * t.max_pos_mult)

    bt = BacktestConfig(**{
        **base_bt_cfg.__dict__,
        "premium_sl_pct": new_sl,
        "risk_per_trade_pct": new_risk,
        "max_position_pct": new_max_pos,
        "max_consecutive_losses": t.streak_halt,
        "max_trades_per_day": t.max_trades_per_day,
    })
    return p, bt


def _score_for_ranking(stats: PerfStats) -> float:
    """Composite ranking score — primarily Sharpe, with drawdown penalty.
    Don't just rank by P&L: we explicitly want to reward risk-adjusted
    performance over heroics."""
    if stats.trades == 0:
        return -999.0
    sharpe_pts = stats.sharpe * 25
    dd_pts = -stats.max_drawdown_pct * 0.3
    pf_bonus = max(0, (stats.profit_factor - 1)) * 5
    return sharpe_pts + dd_pts + pf_bonus


def run_battle(df: pd.DataFrame, base_params: StrategyParams,
                base_bt_cfg: BacktestConfig, capital: float) -> BattleResult:
    """Run the three temperaments on the same data; rank by composite score."""
    entrants: list[BattleEntrant] = []
    for t in TEMPERAMENTS:
        try:
            p, bt = _apply_temperament(t, base_params, base_bt_cfg)
            r = run_backtest(df, p, bt)
            s = compute_stats(r.summary, r.equity_curve, r.daily_pnl, capital)
            entrants.append(BattleEntrant(
                temperament=t, stats=s,
                equity_curve=r.equity_curve, n_trades=s.trades,
            ))
        except Exception:
            entrants.append(BattleEntrant(
                temperament=t,
                stats=compute_stats(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), capital),
                equity_curve=pd.DataFrame(columns=["equity"]),
                n_trades=0,
            ))

    # Rank
    entrants.sort(key=lambda e: _score_for_ranking(e.stats), reverse=True)
    for i, e in enumerate(entrants):
        e.rank = i + 1

    winner = entrants[0] if entrants and entrants[0].n_trades > 0 else None
    if winner is None:
        verdict = "No temperament produced any trades — extend the backtest window."
    elif winner.stats.sharpe <= 0:
        verdict = (f"<b>{winner.temperament.name}</b> wins by composite score, "
                    "but its Sharpe is non-positive. None of the three has real edge "
                    "on this dataset — rework the underlying strategy.")
    else:
        gap = winner.stats.sharpe - entrants[1].stats.sharpe if len(entrants) >= 2 else 0
        if gap < 0.3:
            verdict = (f"<b>{winner.temperament.name}</b> wins narrowly "
                        f"(Sharpe {winner.stats.sharpe:.2f}). Margin is thin — "
                        "any of these temperaments is viable depending on your risk appetite.")
        else:
            verdict = (f"<b>{winner.temperament.name}</b> is the clear winner "
                        f"(Sharpe {winner.stats.sharpe:.2f}). Its risk profile suits "
                        "this market regime best.")

    return BattleResult(entrants=entrants, winner=winner, verdict=verdict)
