"""Backtest engine. Pure function `run_backtest` returns trades + equity curve.

CLI is preserved for quick runs; the dashboard imports `run_backtest` directly.

Realism knobs:
  slippage_pct   — % added to entry premium and subtracted from exit (each side)
  cost_per_lot   — flat round-trip cost per lot (brokerage + STT + GST estimate)
  iv             — implied vol for synthetic option pricing

Risk controls (mirrored from live executor):
  - one position at a time
  - daily realized P&L kill-switch at -daily_loss_cap
  - per-trade size capped by remaining daily-loss budget AND capital
"""
from __future__ import annotations
import argparse
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from dataclasses import field

import pandas as pd

from auth import get_client
from config import cfg
from data import fetch_candles
from pricing import bs_price, round_to_strike, strike_for_delta
import regime as regime_mod
import volatility as vol_mod
import option_strategies as opt_recipes
from strategy import StrategyParams, generate_signals, detect_transitions

log = logging.getLogger(__name__)


@dataclass
class Leg:
    """One option leg of a multi-leg trade. Single-leg trades don't use these
    — Trade.legs stays empty for backward compatibility."""
    side: str             # "CE" or "PE"
    leg_direction: int    # +1 = long this leg (debit), -1 = short this leg (credit)
    strike: float
    qty: int              # always positive; direction is on leg_direction
    entry_premium: float
    exit_premium: float | None = None


@dataclass
class Trade:
    entry_ts: datetime
    exit_ts: datetime | None
    side: str             # "CE"/"PE" for options; "long"/"short" for equity.
                          # For multi-leg, this holds a recipe label like "long_straddle".
    strike: float         # 0 for equity. For multi-leg, this is the ATM anchor strike.
    qty: int              # Per-leg lot count (all legs share the same qty in current model).
    entry_premium: float  # Net debit (+) or credit (-) per share, summed across legs.
    exit_premium: float | None
    pnl: float = 0.0
    reason: str = ""
    peak_premium: float = 0.0
    trail_active: bool = False
    direction: int = 1    # +1 long, -1 short. Options always +1 (long contract).
                          # For multi-leg, this is the original signal direction.
    # Phase-3 multi-leg: empty list = single-leg legacy mode (default).
    # When populated, this is the full multi-leg breakdown — entry_premium
    # / exit_premium / pnl are NET aggregates across all legs.
    legs: list[Leg] = field(default_factory=list)


@dataclass
class BacktestConfig:
    # Asset class drives the backtest math:
    #   "options" — synthetic Black-Scholes pricing on ATM CE/PE (current behavior)
    #   "equity"  — direct stock buy/sell (or short on intraday) at bar close
    asset_class: str = "options"
    capital: float = 100_000
    daily_loss_cap: float = 5_000
    lot_size: int = 75
    strike_step: float = 50.0     # only used for options
    iv: float = 0.15              # only used for options
    slippage_pct: float = 0.0
    cost_per_lot: float = 0.0     # legacy flat-fee fallback (used iff use_real_costs=False)
    # When True, transaction costs are computed via costs.compute_trade_cost
    # (itemized: brokerage + STT + stamp + exchange + SEBI + GST per Groww
    # schedule). When False, falls back to cost_per_lot flat fee. Default
    # True so retail-honest numbers are the new norm.
    use_real_costs: bool = True
    # Exchange used by the cost calculator. Most options trade on NSE; can
    # be overridden to "BSE" or "MCX" for other asset classes.
    exchange: str = "NSE"
    intraday: bool = True         # MIS for equity; matters for stamp/STT split
    premium_sl_pct: float = 30.0  # SL % on entry price (works for both modes)
    # Per-trade risk cap as % of capital. Position is sized so the planned
    # worst-case loss (entry × qty × premium_sl_pct) <= capital × risk_per_trade_pct.
    # Daily loss cap still applies on top — whichever is tighter wins.
    risk_per_trade_pct: float = 1.0
    # Hard cap on notional (entry × qty) as % of capital. Prevents a tight SL
    # from inflating position size when gap risk can blow through the SL.
    # 25% means at most a quarter of the account is in one trade.
    max_position_pct: float = 25.0
    allow_shorts: bool = True     # equity mode: open short on -1 signal
    # Trailing stop. Activates once premium gains exceed `trail_activate_pct`;
    # then SL trails at `trail_distance_pct` below the high-water-mark and is
    # never moved below the entry premium (locks in breakeven).
    trail_enabled: bool = False
    trail_activate_pct: float = 25.0
    trail_distance_pct: float = 20.0
    # Time-of-day filter. Skips new entries during noisy windows, but still
    # honors exits (SL/signal flips). Times in 24h IST.
    time_filter_enabled: bool = False
    skip_first_min: int = 15        # 9:15-9:30
    skip_last_min: int = 30         # 15:00-15:30
    skip_lunch_start: str = "12:00"
    skip_lunch_end: str = "13:00"
    # Optional pandas .eval() expression run against the signal DataFrame
    # AFTER the strategy generates signals. Where the mask is False, signal
    # is forced to 0 (entry suppressed). Existing positions still exit via
    # normal SL / signal-flip logic. Used by the AI Drawdown Detective to
    # one-click test "what if we'd had this filter?" hypotheses without
    # editing the strategy. Empty string disables.
    signal_filter: str = ""
    # Discipline guards — both default to 0 = unlimited.
    # max_trades_per_day: stop opening new positions after N entries today
    #   (prevents revenge-trading / overtrading after an early loser).
    # max_consecutive_losses: halt the day after N losing trades in a row
    #   (the universal "stop digging" rule for retail).
    max_trades_per_day: int = 0
    max_consecutive_losses: int = 0
    # ===== Phase-2 (paper §7.4) Volatility Risk Premium filter =====
    # When implied volatility (used by the option pricer below) materially
    # exceeds realized volatility, options are overpriced — entering long
    # an option here is expected to lose to theta. With this filter on, the
    # engine zeros the signal whenever (iv*100 - rv_pct) > vrp_threshold_pct.
    # rv_pct uses the realized-vol percentile (0-100) over `vrp_rv_window` bars.
    # Default OFF so existing backtests behave identically.
    vrp_filter_enabled: bool = False
    vrp_threshold_pct: float = 5.0       # iv% - rv% above this → skip entry
    vrp_rv_window: int = 20              # bars for realized-vol estimate
    # ===== Phase-2 (paper §6.5) Vol-targeted position sizing =====
    # When sizing_mode = "vol_target", lots are computed as
    #   lots_base × (target_vol_pct / current_rv_pct), clamped sensibly,
    # so position size inversely tracks recent realized volatility.
    # "fixed_risk" (default) keeps the current per-trade risk-cap behavior.
    sizing_mode: str = "fixed_risk"      # "fixed_risk" | "vol_target"
    target_vol_pct: float = 15.0         # annualized target, in %
    sizing_lookback: int = 20            # bars for RV estimate driving the sizer
    sizing_lots_min: int = 1             # floor on lots (always trade ≥1 lot)
    sizing_lots_max: int = 50            # cap on lots (sanity bound)


@dataclass
class BacktestResult:
    trades: list[Trade]
    summary: pd.DataFrame
    equity_curve: pd.DataFrame   # ts -> cumulative_pnl, drawdown
    daily_pnl: pd.DataFrame      # date -> realized pnl
    signals: pd.DataFrame        # signal-augmented OHLCV for charting
    vol_pct: pd.Series | None = None       # vol percentile rank per bar
    regimes: pd.Series | None = None       # regime label per bar


def _expiry_for(ts: datetime) -> datetime:
    days_ahead = (3 - ts.weekday()) % 7
    if days_ahead == 0 and ts.hour >= 15:
        days_ahead = 7
    return (ts + timedelta(days=days_ahead)).replace(hour=15, minute=30, second=0, microsecond=0)


def _years_to(now: datetime, target: datetime) -> float:
    return max((target - now).total_seconds(), 0) / (365.25 * 24 * 3600)


def _parse_hhmm(s: str) -> tuple[int, int]:
    h, m = s.split(":")
    return int(h), int(m)


def _entry_blocked_by_time(ts: datetime, bt: BacktestConfig) -> bool:
    """Returns True if this bar falls in a noisy/avoid-entry window."""
    if not bt.time_filter_enabled:
        return False
    open_t = ts.replace(hour=9, minute=15, second=0, microsecond=0)
    close_t = ts.replace(hour=15, minute=30, second=0, microsecond=0)
    if ts < open_t + timedelta(minutes=bt.skip_first_min):
        return True
    if ts >= close_t - timedelta(minutes=bt.skip_last_min):
        return True
    lh, lm = _parse_hhmm(bt.skip_lunch_start)
    eh, em = _parse_hhmm(bt.skip_lunch_end)
    lunch_s = ts.replace(hour=lh, minute=lm, second=0, microsecond=0)
    lunch_e = ts.replace(hour=eh, minute=em, second=0, microsecond=0)
    if lunch_s <= ts < lunch_e:
        return True
    return False


def _is_long(trade: Trade) -> bool:
    return trade.direction == 1


def _update_peak(trade: Trade, current_value: float) -> None:
    """Track best price reached. Long: rising peak. Short: falling trough."""
    if _is_long(trade):
        if current_value > trade.peak_premium:
            trade.peak_premium = current_value
    else:
        if current_value < trade.peak_premium:
            trade.peak_premium = current_value


def _maybe_activate_trail(trade: Trade, current_value: float, bt: BacktestConfig) -> None:
    if not bt.trail_enabled or trade.trail_active:
        return
    if _is_long(trade):
        trigger = trade.entry_premium * (1 + bt.trail_activate_pct / 100)
        if current_value >= trigger:
            trade.trail_active = True
    else:
        trigger = trade.entry_premium * (1 - bt.trail_activate_pct / 100)
        if current_value <= trigger:
            trade.trail_active = True


def _stop_price(trade: Trade, bt: BacktestConfig) -> float:
    """Returns the price at which the position should be stopped out."""
    if _is_long(trade):
        fixed_sl = trade.entry_premium * (1 - bt.premium_sl_pct / 100)
        if not bt.trail_enabled or not trade.trail_active:
            return fixed_sl
        trail = trade.peak_premium * (1 - bt.trail_distance_pct / 100)
        return max(trail, trade.entry_premium)
    fixed_sl = trade.entry_premium * (1 + bt.premium_sl_pct / 100)
    if not bt.trail_enabled or not trade.trail_active:
        return fixed_sl
    trail = trade.peak_premium * (1 + bt.trail_distance_pct / 100)
    return min(trail, trade.entry_premium)


def _stop_triggered(trade: Trade, current_value: float, stop_px: float) -> bool:
    return current_value <= stop_px if _is_long(trade) else current_value >= stop_px


def _pnl_per_unit(trade: Trade, current_value: float) -> float:
    return (current_value - trade.entry_premium) if _is_long(trade) else (trade.entry_premium - current_value)


def _apply_exit_slippage(current_value: float, trade: Trade, bt: BacktestConfig) -> float:
    """Slippage hurts on exit: longs sell lower, shorts cover higher."""
    if _is_long(trade):
        return current_value * (1 - bt.slippage_pct / 100)
    return current_value * (1 + bt.slippage_pct / 100)


def _close_trade(trade: Trade, ts, current_value: float, bt: BacktestConfig, reason: str, spot: float | None = None) -> float:
    """Close an open trade and return realized P&L (after slippage + costs).

    Single-leg path uses `current_value` (option premium) directly.
    Multi-leg path (trade.legs non-empty) re-prices every leg at the
    current `spot` (which the caller must supply), computes the NET exit
    premium, and nets P&L across all legs. Costs are computed leg-by-leg.

    Args:
      current_value: for single-leg, the option premium at this bar.
                      For multi-leg, the NET premium (sum of leg prices
                      × leg_directions). Both are comparable to entry_premium.
      spot         : the underlying spot at this bar. REQUIRED for multi-leg
                      (used to re-price each leg). Unused for single-leg.

    Costs: if bt.use_real_costs, uses costs.compute_trade_cost for itemized
    Indian F&O charges (Groww schedule). Otherwise falls back to flat
    bt.cost_per_lot * lots × n_legs.
    """
    if trade.legs:
        # Multi-leg close: re-price each leg at the supplied spot and net P&L.
        if spot is None:
            raise RuntimeError(
                "_close_trade for multi-leg trade requires spot — "
                "caller passed None"
            )
        t_years = _years_to(ts, _expiry_for(ts))
        gross_pnl = 0.0
        net_exit = 0.0
        for leg in trade.legs:
            leg_exit = bs_price(spot, leg.strike, t_years, bt.iv, leg.side)
            # Slippage on the LONG legs (we sell to close, lower price);
            # short legs (we buy to close, higher price).
            if leg.leg_direction > 0:
                leg_exit *= (1 - bt.slippage_pct / 100)
            else:
                leg_exit *= (1 + bt.slippage_pct / 100)
            leg.exit_premium = leg_exit
            # Per-leg P&L: long leg gains when exit > entry; short leg gains when entry > exit.
            leg_pnl_per_unit = (leg_exit - leg.entry_premium) * leg.leg_direction
            gross_pnl += leg_pnl_per_unit * leg.qty
            # Net exit premium = sum of leg debits/credits at exit (for the
            # exit_premium field; positive = net cost to close).
            net_exit += leg_exit * leg.leg_direction

        # Costs: loop over legs
        if bt.use_real_costs:
            from costs import compute_trade_cost
            cost = 0.0
            for leg in trade.legs:
                tc = compute_trade_cost(
                    entry_price=leg.entry_premium,
                    exit_price=leg.exit_premium or leg.entry_premium,
                    qty=leg.qty,
                    asset_class=bt.asset_class,
                    exchange=bt.exchange,
                    intraday=bt.intraday,
                    side="long" if leg.leg_direction > 0 else "short",
                )
                cost += tc.total
        else:
            lots = (trade.legs[0].qty // bt.lot_size) if bt.lot_size > 0 else 1
            cost = bt.cost_per_lot * lots * len(trade.legs)

        pnl = gross_pnl - cost
        trade.exit_ts = ts
        trade.exit_premium = net_exit
        trade.pnl = pnl
        trade.reason = reason
        return pnl

    # ---- Single-leg path (legacy / "naked_atm" recipe) ----
    exit_val = _apply_exit_slippage(current_value, trade, bt)
    lots = trade.qty // bt.lot_size if bt.lot_size > 0 else 1
    gross = _pnl_per_unit(trade, exit_val) * trade.qty

    if bt.use_real_costs:
        from costs import compute_trade_cost
        # Map options sides (CE/PE) to "long" — the holder is always long the
        # contract from the cost-schedule's POV. Equity "short" stays "short".
        side_for_costs = "short" if trade.side == "short" else "long"
        tc = compute_trade_cost(
            entry_price=trade.entry_premium,
            exit_price=exit_val,
            qty=trade.qty,
            asset_class=bt.asset_class,
            exchange=bt.exchange,
            intraday=bt.intraday,
            side=side_for_costs,
        )
        cost = tc.total
    else:
        cost = bt.cost_per_lot * lots

    pnl = gross - cost
    trade.exit_ts = ts
    trade.exit_premium = exit_val
    trade.pnl = pnl
    trade.reason = reason
    return pnl


def _current_value(trade: Trade, spot: float, ts, bt: BacktestConfig) -> float:
    """Mark-to-market value of the open trade at this bar — always returned
    in a unit comparable to `entry_premium` so downstream SL checks work
    uniformly.

    Single-leg option: returns the option premium at (spot, ts).
    Multi-leg option: returns the NET premium (sum of leg prices × directions).
    Equity: returns the spot price itself (entry_premium is also spot for equity).
    """
    if trade.legs:
        t_years = _years_to(ts, _expiry_for(ts))
        net = 0.0
        for leg in trade.legs:
            leg_px = bs_price(spot, leg.strike, t_years, bt.iv, leg.side)
            net += leg_px * leg.leg_direction
        return net
    if trade.strike == 0:  # equity — value is the stock price itself
        return spot
    t_years = _years_to(ts, _expiry_for(ts))
    return bs_price(spot, trade.strike, t_years, bt.iv, trade.side)


def run_backtest(df: pd.DataFrame, params: StrategyParams, bt: BacktestConfig) -> BacktestResult:
    sig = generate_signals(df, params)

    # Optional post-strategy signal filter — used by Drawdown Detective to
    # test "would this filter have helped?" hypotheses. Eval failures are
    # logged + ignored (silently fall through to unfiltered signals).
    if bt.signal_filter:
        try:
            mask = sig.eval(bt.signal_filter)
            if mask.dtype == bool:
                sig.loc[~mask, "signal"] = 0
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "signal_filter eval failed (%r): %s", bt.signal_filter, exc
            )

    # ===== Phase-2 paper §7.4 — Volatility Risk Premium filter =====
    # When option implied vol (bt.iv) is materially higher than the
    # underlying's realized vol, options are overpriced — buying them is a
    # losing bet against theta. We use the realized vol PERCENTILE as a
    # proxy for "what RV regime we're in" and compare against iv*100.
    # When the gap > vrp_threshold_pct AT THE ENTRY BAR, the whole trade
    # is skipped (we zero the signal for that entire position block).
    # CRITICAL: zeroing mid-position would chop one trade into many — we
    # block only at the position-block boundary.
    if bt.vrp_filter_enabled:
        try:
            rv = vol_mod.realized_vol(df["close"], window=bt.vrp_rv_window)
            rv_pct = vol_mod.vol_percentile(rv, lookback=max(100, bt.vrp_rv_window * 5))
            iv_pct = bt.iv * 100.0   # iv stored as fraction (0.15 -> 15%)
            sig["vrp_gap"] = iv_pct - rv_pct
            block_per_bar = (sig["vrp_gap"] > bt.vrp_threshold_pct).fillna(False).values
            sig_vals = sig["signal"].values.copy()
            n = len(sig_vals)
            i = 0
            while i < n:
                if sig_vals[i] == 0:
                    i += 1
                    continue
                direction = sig_vals[i]
                j = i
                while j < n and sig_vals[j] == direction:
                    j += 1
                # Block whole position block iff its entry bar is in a high-VRP regime.
                if block_per_bar[i]:
                    sig_vals[i:j] = 0
                i = j
            sig["signal"] = sig_vals
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "vrp_filter eval failed: %s", exc
            )

    trans = detect_transitions(sig["signal"])

    # Pre-compute volatility percentile and regime labels once. Both are
    # whole-window views (in-sample), good enough for filter purposes; the
    # alternative (refit per bar) is too slow for the dashboard.
    vol_pct_s: pd.Series | None = None
    regime_s: pd.Series | None = None
    if params.vol_filter_enabled:
        v = (vol_mod.garch_conditional_vol(df["close"]) if params.vol_use_garch
             else vol_mod.realized_vol(df["close"], window=20))
        vol_pct_s = vol_mod.vol_percentile(v, lookback=params.vol_lookback)
    if params.regime_filter_enabled:
        rm = regime_mod.fit(df, n_states=params.regime_n_states)
        regime_s = regime_mod.classify(df, rm) if rm else None

    trades: list[Trade] = []
    open_trade: Trade | None = None
    day_pnl: dict = {}
    halted_days: set = set()
    # Discipline counters (per-day for trade count; running for streak)
    day_trade_count: dict = {}      # date -> int
    consecutive_losses: int = 0
    equity_rows: list[dict] = []
    cum = 0.0
    peak = 0.0
    # Bankruptcy: once realized P&L drops below -capital the simulation halts —
    # no new entries, force-close any open position. Mirrors a busted account.
    bankrupt = False

    is_equity = bt.asset_class == "equity"

    def _record_close(tr_pnl: float, d_):
        """Update day P&L + streak counter when a trade closes."""
        nonlocal consecutive_losses
        day_pnl[d_] = day_pnl.get(d_, 0) + tr_pnl
        if tr_pnl < 0:
            consecutive_losses += 1
        else:
            consecutive_losses = 0

    for ts, row in sig.iterrows():
        d = ts.date()
        spot = float(row["close"])
        change = int(trans.loc[ts])

        # ---------- MTM + SL on existing position ----------
        if open_trade is not None:
            mtm = _current_value(open_trade, spot, ts, bt)
            _update_peak(open_trade, mtm)
            _maybe_activate_trail(open_trade, mtm, bt)

            sl_px = _stop_price(open_trade, bt)
            if _stop_triggered(open_trade, mtm, sl_px):
                reason = "trail_sl" if open_trade.trail_active else "premium_sl"
                pnl = _close_trade(open_trade, ts, mtm, bt, reason, spot=spot)
                _record_close(pnl, d)
                trades.append(open_trade)
                open_trade = None

        if day_pnl.get(d, 0) <= -bt.daily_loss_cap:
            halted_days.add(d)
        # Streak halt: too many losers in a row → halt the rest of the day
        if (bt.max_consecutive_losses > 0
                and consecutive_losses >= bt.max_consecutive_losses):
            halted_days.add(d)

        # Bankruptcy check: total realized losses wiped out the account.
        cum_real = sum(t.pnl for t in trades)
        if cum_real <= -bt.capital and not bankrupt:
            bankrupt = True
            if open_trade is not None:
                mtm = _current_value(open_trade, spot, ts, bt)
                pnl = _close_trade(open_trade, ts, mtm, bt, "bankrupt", spot=spot)
                _record_close(pnl, d)
                trades.append(open_trade)
                open_trade = None

        # ---------- Signal change: close + (maybe) reopen ----------
        if change != 0 and d not in halted_days and not bankrupt:
            # Close existing on opposite signal
            if open_trade is not None:
                mtm = _current_value(open_trade, spot, ts, bt)
                pnl = _close_trade(open_trade, ts, mtm, bt, "signal_flip", spot=spot)
                _record_close(pnl, d)
                trades.append(open_trade)
                open_trade = None

            if change in (1, -1):
                if _entry_blocked_by_time(ts, bt):
                    continue
                # Max trades per day: stop overtrading after N entries today
                if (bt.max_trades_per_day > 0
                        and day_trade_count.get(d, 0) >= bt.max_trades_per_day):
                    continue
                # Volatility filter
                if vol_pct_s is not None:
                    p = float(vol_pct_s.loc[ts]) if ts in vol_pct_s.index else 50.0
                    if p < params.vol_min_pct or p > params.vol_max_pct:
                        continue
                # Regime filter
                if regime_s is not None and params.allowed_regimes:
                    r = regime_s.loc[ts] if ts in regime_s.index else "unknown"
                    if r not in params.allowed_regimes:
                        continue

                # Compute entry per asset class
                multi_leg_specs: list = []     # populated only for multi-leg recipes
                if is_equity:
                    if change == -1 and not bt.allow_shorts:
                        continue
                    direction = change  # +1 long, -1 short
                    side = "long" if direction == 1 else "short"
                    strike = 0.0
                    # Slippage hurts on entry
                    entry_price = spot * (1 + bt.slippage_pct / 100) if direction == 1 else spot * (1 - bt.slippage_pct / 100)
                else:
                    direction = 1  # always long the option contract
                    side = "CE" if change == 1 else "PE"
                    t_years = _years_to(ts, _expiry_for(ts))
                    if params.kind == "chart_option":
                        atm_strike = strike_for_delta(spot, t_years, bt.iv, side, params.target_delta, bt.strike_step)
                    else:
                        atm_strike = round_to_strike(spot, bt.strike_step)

                    # ===== Phase-3 (paper Chapter 2) Multi-leg recipe path =====
                    recipe = getattr(params, "option_recipe", "naked_atm")
                    if recipe != "naked_atm":
                        # Build leg specs from recipe + direction
                        leg_specs = opt_recipes.build_legs(recipe, change)
                        if not leg_specs:
                            # Recipe filtered out this direction (e.g. bull_call_spread on -1)
                            continue
                        # Price every leg, compute NET entry (debit positive, credit negative)
                        net_entry = 0.0
                        leg_prices: list[tuple[opt_recipes.LegSpec, float, float]] = []
                        for ls in leg_specs:
                            leg_strike = atm_strike + ls.strike_offset * bt.strike_step
                            leg_px = bs_price(spot, leg_strike, t_years, bt.iv, ls.side)
                            # Slippage: long legs pay more, short legs receive less
                            if ls.leg_direction > 0:
                                leg_px *= (1 + bt.slippage_pct / 100)
                            else:
                                leg_px *= (1 - bt.slippage_pct / 100)
                            leg_prices.append((ls, leg_strike, leg_px))
                            net_entry += leg_px * ls.leg_direction

                        # If net entry is non-positive (pure credit position with no
                        # margin requirement), skip — we don't model margin yet.
                        if net_entry <= 0:
                            log.info("multi-leg recipe %s produced net credit %.2f — skipping (margin not modeled)",
                                      recipe, net_entry)
                            continue

                        # Use the NET as "entry_price" for sizing math.
                        entry_price = net_entry
                        strike = atm_strike
                        side = recipe   # store the recipe name in `side` for the result row
                        multi_leg_specs = leg_prices
                    else:
                        strike = atm_strike
                        entry_price = bs_price(spot, strike, t_years, bt.iv, side) * (1 + bt.slippage_pct / 100)

                if entry_price <= 0:
                    continue

                # Risk-based sizing. Budget per trade is the smaller of:
                #   - risk_per_trade_pct of capital  (per-trade blow-up cap)
                #   - remaining daily loss budget    (daily cap)
                # Worst-case loss per lot assumes premium hits the SL exactly;
                # gap moves can still exceed this, so risk is a planning ceiling
                # not a hard guarantee.
                risk_budget = bt.capital * bt.risk_per_trade_pct / 100
                day_loss_left = max(bt.daily_loss_cap + day_pnl.get(d, 0), 0)
                budget_left = min(risk_budget, day_loss_left)
                worst_per_lot = entry_price * bt.lot_size * bt.premium_sl_pct / 100
                lots = max(1, int(budget_left // worst_per_lot)) if worst_per_lot > 0 else 1

                # ===== Phase-2 paper §6.5 — Vol-targeted sizing override =====
                # When sizing_mode = "vol_target", scale the risk-based `lots`
                # by (target_vol / current_rv). High-vol regimes shrink the
                # position; low-vol regimes grow it. Clamped to [min, max].
                if bt.sizing_mode == "vol_target":
                    try:
                        # Compute current realized vol (annualized %) using the
                        # bars up to and including the current ts.
                        sub = df["close"].loc[:ts]
                        if len(sub) > bt.sizing_lookback:
                            rv_annual = vol_mod.realized_vol(
                                sub, window=bt.sizing_lookback
                            ).iloc[-1]
                            rv_pct_now = float(rv_annual) * 100.0
                            if rv_pct_now > 0.01:
                                scale = bt.target_vol_pct / rv_pct_now
                                lots = int(round(lots * scale))
                                lots = max(bt.sizing_lots_min,
                                            min(bt.sizing_lots_max, lots))
                    except Exception:
                        # If sizing math fails, fall through to risk-based lots
                        # (which we already computed).
                        pass

                qty = lots * bt.lot_size
                # Notional cap: keep total position size <= max_position_pct of capital.
                max_notional = bt.capital * bt.max_position_pct / 100
                if entry_price * qty > max_notional:
                    qty = max(bt.lot_size, int(max_notional // entry_price // bt.lot_size) * bt.lot_size)
                if entry_price * qty > bt.capital:
                    qty = max(bt.lot_size, int(bt.capital // entry_price // bt.lot_size) * bt.lot_size)
                if qty <= 0:
                    continue

                # Build the Trade.legs list for multi-leg recipes.
                legs_obj: list[Leg] = []
                if multi_leg_specs:
                    for ls, leg_strike, leg_px in multi_leg_specs:
                        legs_obj.append(Leg(
                            side=ls.side,
                            leg_direction=ls.leg_direction,
                            strike=leg_strike,
                            qty=qty,                  # per-leg qty mirrors the position size
                            entry_premium=leg_px,
                        ))

                open_trade = Trade(
                    entry_ts=ts, exit_ts=None, side=side, strike=strike, qty=qty,
                    entry_premium=entry_price, exit_premium=None,
                    peak_premium=entry_price, direction=direction,
                    legs=legs_obj,
                )
                day_trade_count[d] = day_trade_count.get(d, 0) + 1

        # ---------- Equity curve sample at every bar ----------
        cum_real = sum(t.pnl for t in trades)
        open_mtm = 0.0
        if open_trade is not None:
            mtm = _current_value(open_trade, spot, ts, bt)
            open_mtm = _pnl_per_unit(open_trade, mtm) * open_trade.qty
        cum = cum_real + open_mtm
        peak = max(peak, cum)
        equity_rows.append({"ts": ts, "equity": cum, "drawdown": cum - peak})

    summary = pd.DataFrame([asdict(t) for t in trades])
    equity = pd.DataFrame(equity_rows).set_index("ts") if equity_rows else pd.DataFrame()
    daily = pd.DataFrame([{"date": d, "pnl": p} for d, p in sorted(day_pnl.items())])
    if not daily.empty:
        daily["cum_pnl"] = daily["pnl"].cumsum()

    return BacktestResult(trades=trades, summary=summary, equity_curve=equity,
                          daily_pnl=daily, signals=sig,
                          vol_pct=vol_pct_s, regimes=regime_s)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default=cfg.underlying)
    ap.add_argument("--exchange", default=cfg.exchange)
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--interval", type=int, default=cfg.timeframe_min)
    ap.add_argument("--kind", default="ema_cross")
    ap.add_argument("--lot", type=int, default=75)
    ap.add_argument("--step", type=float, default=50.0)
    ap.add_argument("--iv", type=float, default=0.15)
    ap.add_argument("--slippage", type=float, default=0.0)
    ap.add_argument("--cost-per-lot", type=float, default=0.0)
    args = ap.parse_args()

    groww = get_client()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)
    df = fetch_candles(groww, args.symbol, start, end, args.interval, args.exchange)
    if df.empty:
        log.error("no candles returned")
        return

    params = StrategyParams(kind=args.kind, ema_fast=cfg.ema_fast, ema_slow=cfg.ema_slow)
    bt = BacktestConfig(
        capital=cfg.capital, daily_loss_cap=cfg.max_daily_loss,
        lot_size=args.lot, strike_step=args.step, iv=args.iv,
        slippage_pct=args.slippage, cost_per_lot=args.cost_per_lot,
        premium_sl_pct=cfg.premium_sl_pct,
    )
    result = run_backtest(df, params, bt)

    if result.summary.empty:
        log.info("no trades generated")
        return

    out_csv = cfg.log_dir / f"backtest_{args.symbol}_{args.kind}_{args.start}_{args.end}.csv"
    result.summary.to_csv(out_csv, index=False)

    s = result.summary
    total = s["pnl"].sum()
    wins = (s["pnl"] > 0).sum()
    losses = (s["pnl"] <= 0).sum()
    win_rate = wins / len(s) * 100 if len(s) else 0
    print(f"Trades: {len(s)} | Wins: {wins} | Losses: {losses} | Win rate: {win_rate:.1f}%")
    print(f"Net P&L: Rs.{total:,.2f} | Avg: Rs.{s['pnl'].mean():,.2f}")
    print(f"Best: Rs.{s['pnl'].max():,.2f} | Worst: Rs.{s['pnl'].min():,.2f}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
