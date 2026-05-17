"""Live order execution with risk gates.

Risk invariants this module enforces:
  1. Max one concurrent position (config-driven).
  2. Daily realized P&L kill-switch — once -MAX_DAILY_LOSS hit, no new entries
     for the rest of the day.
  3. Per-trade premium outlay never exceeds available capital.
  4. DRY_RUN mode logs the order intent instead of submitting.

The executor is signal-agnostic: it accepts a +1/-1/0 desired position from
strategy.py and reconciles broker state to match.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from config import cfg

log = logging.getLogger(__name__)


@dataclass
class Leg:
    """One option leg of a live multi-leg position. Mirrors backtest.Leg."""
    side: str             # "CE" or "PE"
    leg_direction: int    # +1 = long this leg (buy to open), -1 = short (sell to open)
    trading_symbol: str
    strike: float
    qty: int
    entry_premium: float


@dataclass
class Position:
    side: str          # "CE"/"PE" for single-leg, recipe name (e.g. "long_straddle") for multi-leg
    trading_symbol: str  # primary symbol — for multi-leg, the first leg's symbol
    strike: float       # primary/ATM strike
    qty: int            # primary qty (each leg shares the same qty)
    entry_premium: float  # NET debit for multi-leg, single premium for single-leg
    entry_ts: object
    # Phase-3 multi-leg additions. Empty list = single-leg legacy mode.
    legs: list = None     # list[Leg] — populated for multi-leg positions
    recipe: str = ""      # recipe name when multi-leg; empty for single-leg


@dataclass
class RiskState:
    day: date
    realized_pnl: float = 0.0
    halted: bool = False
    open_pos: Optional[Position] = None
    # Discipline counters
    today_trade_count: int = 0
    consecutive_losses: int = 0
    halt_reason: str = ""           # plain English why we halted

    def reset_for(self, today: date) -> None:
        if today != self.day:
            self.day = today
            self.realized_pnl = 0.0
            self.halted = False
            self.today_trade_count = 0
            # Note: consecutive_losses persists across days intentionally —
            # if you ended yesterday on a 4-loss streak, today should still
            # respect that. Reset it manually after a winning day if desired.
            self.halt_reason = ""


class Executor:
    def __init__(self, groww):
        self.g = groww
        self.state = RiskState(day=date.today())

    # ---------- helpers ----------
    def _const(self, prefix: str, name: str):
        return getattr(self.g, f"{prefix}_{name.upper()}")

    def _place(self, *, trading_symbol: str, qty: int, txn: str, exchange: str, segment: str):
        """Market order (we want fills; backtest assumes mid). Uses MIS for intraday."""
        if cfg.dry_run:
            log.info("[DRY] %s %s qty=%d on %s/%s", txn, trading_symbol, qty, exchange, segment)
            return {"order_id": "DRY", "status": "ACCEPTED"}
        return self.g.place_order(
            trading_symbol=trading_symbol,
            quantity=qty,
            validity=self.g.VALIDITY_DAY,
            exchange=self._const("EXCHANGE", exchange),
            segment=self._const("SEGMENT", segment),
            product=self.g.PRODUCT_MIS,
            order_type=self.g.ORDER_TYPE_MARKET,
            transaction_type=self._const("TRANSACTION_TYPE", txn),
            price=0,
        )

    # ---------- public API ----------
    def can_open(self) -> bool:
        """Centralized entry gate. Sets self.state.halt_reason on block."""
        self.state.reset_for(date.today())
        if self.state.halted:
            return False
        if self.state.open_pos is not None:
            return False
        if self.state.realized_pnl <= -cfg.max_daily_loss:
            self.state.halted = True
            self.state.halt_reason = (
                f"daily loss cap hit (Rs {self.state.realized_pnl:,.0f})"
            )
            log.warning("HALT — %s", self.state.halt_reason)
            return False
        # Discipline guards (read live from cfg so .env updates apply).
        max_trades = getattr(cfg, "max_trades_per_day", 0)
        if max_trades and self.state.today_trade_count >= max_trades:
            self.state.halted = True
            self.state.halt_reason = (
                f"max trades/day reached ({self.state.today_trade_count}/{max_trades})"
            )
            log.warning("HALT — %s", self.state.halt_reason)
            return False
        max_streak = getattr(cfg, "max_consecutive_losses", 0)
        if max_streak and self.state.consecutive_losses >= max_streak:
            self.state.halted = True
            self.state.halt_reason = (
                f"loss streak halt ({self.state.consecutive_losses} consecutive losses)"
            )
            log.warning("HALT — %s", self.state.halt_reason)
            return False
        return True

    def open_position(self, contract: dict, side: str, premium: float, lot_size: int, exchange: str = "NSE", segment: str = "FNO", rv_pct_now: float | None = None) -> bool:
        """Open a position. If rv_pct_now (current annualized realized vol %)
        is supplied and cfg has vol-target sizing on, lots get scaled by
        (target_vol / current_rv). Otherwise standard risk-based sizing.

        Live runner is responsible for computing rv_pct_now from the same
        rolling-bars window used elsewhere; passing None falls back to the
        existing risk-budget sizing path.
        """
        if not self.can_open():
            return False
        # Lot sizing: cap premium outlay at remaining capital, and worst-case
        # loss (premium * SL%) at remaining daily-loss budget.
        budget_left = cfg.max_daily_loss + self.state.realized_pnl
        worst_per_lot = premium * lot_size * cfg.premium_sl_pct / 100
        lots = max(1, int(budget_left // worst_per_lot)) if worst_per_lot > 0 else 1

        # ===== Phase-2 (paper §6.5) Vol-targeted sizing override =====
        # Mirrors backtest.py's `sizing_mode == "vol_target"` path. We read
        # the toggle from cfg via getattr so the existing config dataclass
        # keeps working even if the user hasn't bumped their .env.
        sizing_mode = getattr(cfg, "sizing_mode", "fixed_risk")
        target_vol = getattr(cfg, "target_vol_pct", 15.0)
        lots_min = getattr(cfg, "sizing_lots_min", 1)
        lots_max = getattr(cfg, "sizing_lots_max", 50)
        if sizing_mode == "vol_target" and rv_pct_now is not None and rv_pct_now > 0.01:
            scale = target_vol / rv_pct_now
            lots = int(round(lots * scale))
            lots = max(lots_min, min(lots_max, lots))

        qty = lots * lot_size
        if premium * qty > cfg.capital:
            qty = max(lot_size, int(cfg.capital // premium // lot_size) * lot_size)
        if qty <= 0:
            log.warning("computed qty=0; skipping entry")
            return False

        symbol = contract["trading_symbol"]
        strike = float(contract.get("strike_price", 0))
        resp = self._place(trading_symbol=symbol, qty=qty, txn="BUY", exchange=exchange, segment=segment)
        log.info("entry %s %s qty=%d prem=%.2f -> %s", side, symbol, qty, premium, resp)

        from datetime import datetime
        self.state.open_pos = Position(
            side=side, trading_symbol=symbol, strike=strike, qty=qty,
            entry_premium=premium, entry_ts=datetime.now(),
        )
        # Discipline: count this entry toward today's cap
        self.state.today_trade_count += 1
        return True

    # ===== Phase-3 multi-leg API =====
    def open_multi_leg_position(
        self,
        recipe: str,
        leg_contracts: list[tuple[dict, int, float]],   # list of (contract_dict, leg_direction, premium)
        lot_size: int,
        exchange: str = "NSE",
        segment: str = "FNO",
        rv_pct_now: float | None = None,
    ) -> bool:
        """Open a multi-leg position. Places one order per leg.

        leg_contracts: list of (contract, leg_direction, premium) tuples. The
        leg_direction is +1 for legs we buy to open (debits) and -1 for legs
        we sell to open (credits). Caller is responsible for building this
        from option_strategies.build_legs(...) + Groww chain lookups.

        Sizing: uses the NET DEBIT (sum of leg_direction × premium) as the
        per-share cost basis for risk-budget math. Net-credit positions are
        rejected (we don't model margin yet — same constraint as the
        backtest engine).
        """
        if not self.can_open():
            return False
        if not leg_contracts:
            log.warning("open_multi_leg_position: empty leg list, skipping")
            return False

        # Net entry premium per share. Long legs add cost, short legs subtract.
        net_entry = sum(prem * dir_ for _, dir_, prem in leg_contracts)
        if net_entry <= 0:
            log.warning("net-credit multi-leg position (%.2f) not yet supported — margin not modeled. Skipping.",
                          net_entry)
            return False

        # Sizing: same risk math as single-leg, but using net_entry.
        budget_left = cfg.max_daily_loss + self.state.realized_pnl
        worst_per_lot = net_entry * lot_size * cfg.premium_sl_pct / 100
        lots = max(1, int(budget_left // worst_per_lot)) if worst_per_lot > 0 else 1

        # Vol-target sizing override (same as single-leg path)
        sizing_mode = getattr(cfg, "sizing_mode", "fixed_risk")
        target_vol = getattr(cfg, "target_vol_pct", 15.0)
        lots_min = getattr(cfg, "sizing_lots_min", 1)
        lots_max = getattr(cfg, "sizing_lots_max", 50)
        if sizing_mode == "vol_target" and rv_pct_now is not None and rv_pct_now > 0.01:
            scale = target_vol / rv_pct_now
            lots = int(round(lots * scale))
            lots = max(lots_min, min(lots_max, lots))

        qty = lots * lot_size
        # Capital cap: total net debit can't exceed account
        if net_entry * qty > cfg.capital:
            qty = max(lot_size, int(cfg.capital // net_entry // lot_size) * lot_size)
        if qty <= 0:
            log.warning("multi-leg qty=0; skipping entry")
            return False

        # Place per-leg orders + build Leg records
        legs_obj: list[Leg] = []
        for contract, leg_dir, prem in leg_contracts:
            symbol = contract["trading_symbol"]
            strike = float(contract.get("strike_price", 0))
            txn = "BUY" if leg_dir > 0 else "SELL"
            resp = self._place(trading_symbol=symbol, qty=qty, txn=txn,
                                  exchange=exchange, segment=segment)
            log.info("multi-leg %s %s qty=%d prem=%.2f -> %s",
                       txn, symbol, qty, prem, resp)
            legs_obj.append(Leg(
                side=contract.get("instrument_type") or contract.get("option_type") or
                     ("CE" if "CE" in symbol.upper() else "PE"),
                leg_direction=leg_dir,
                trading_symbol=symbol,
                strike=strike,
                qty=qty,
                entry_premium=prem,
            ))

        from datetime import datetime
        primary = legs_obj[0]
        self.state.open_pos = Position(
            side=recipe,
            trading_symbol=primary.trading_symbol,
            strike=primary.strike,
            qty=qty,
            entry_premium=net_entry,
            entry_ts=datetime.now(),
            legs=legs_obj,
            recipe=recipe,
        )
        self.state.today_trade_count += 1
        return True

    def close_position(self, exit_premium: float, reason: str, exchange: str = "NSE", segment: str = "FNO", leg_exit_premiums: dict | None = None) -> None:
        """Close the open position.

        For single-leg: `exit_premium` is the option's current LTP.
        For multi-leg: `leg_exit_premiums` maps trading_symbol -> current LTP
        for each leg. `exit_premium` should be the net (sum of leg_dir × ltp)
        for consistency with realized_pnl math.
        """
        pos = self.state.open_pos
        if pos is None:
            return

        # Multi-leg close path
        if pos.legs:
            if leg_exit_premiums is None:
                log.error("close_position for multi-leg requires leg_exit_premiums dict; aborting")
                return
            pnl = 0.0
            for leg in pos.legs:
                ltp = float(leg_exit_premiums.get(leg.trading_symbol, leg.entry_premium))
                txn = "SELL" if leg.leg_direction > 0 else "BUY"
                resp = self._place(trading_symbol=leg.trading_symbol, qty=leg.qty,
                                       txn=txn, exchange=exchange, segment=segment)
                leg_pnl = (ltp - leg.entry_premium) * leg.leg_direction * leg.qty
                pnl += leg_pnl
                log.info("multi-leg close %s %s qty=%d ltp=%.2f leg_pnl=%.2f -> %s",
                           txn, leg.trading_symbol, leg.qty, ltp, leg_pnl, resp)
            self.state.realized_pnl += pnl
            if pnl < 0:
                self.state.consecutive_losses += 1
            else:
                self.state.consecutive_losses = 0
            log.info("multi-leg exit %s recipe=%s net_pnl=%.2f day_pnl=%.2f streak=%d",
                       reason, pos.recipe, pnl, self.state.realized_pnl,
                       self.state.consecutive_losses)
            self.state.open_pos = None
            if self.state.realized_pnl <= -cfg.max_daily_loss:
                self.state.halted = True
                self.state.halt_reason = "daily loss cap hit"
            return

        # Single-leg legacy close path
        resp = self._place(trading_symbol=pos.trading_symbol, qty=pos.qty, txn="SELL", exchange=exchange, segment=segment)
        pnl = (exit_premium - pos.entry_premium) * pos.qty
        self.state.realized_pnl += pnl
        # Streak tracker — drives the loss-streak halt next can_open() check
        if pnl < 0:
            self.state.consecutive_losses += 1
        else:
            self.state.consecutive_losses = 0
        log.info("exit %s qty=%d prem=%.2f reason=%s pnl=%.2f day_pnl=%.2f streak=%d -> %s",
                 pos.trading_symbol, pos.qty, exit_premium, reason, pnl,
                 self.state.realized_pnl, self.state.consecutive_losses, resp)
        self.state.open_pos = None
        if self.state.realized_pnl <= -cfg.max_daily_loss:
            self.state.halted = True
            self.state.halt_reason = "daily loss cap hit"
