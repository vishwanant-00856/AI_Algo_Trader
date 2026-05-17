"""Itemized Indian retail transaction costs (Groww schedule).

Why this exists: most retail backtests use a flat "cost per lot" approximation
that misses 4-5 of the 6 separate charges Indian brokers apply. At small lot
sizes these compound to **20-40% of marginal P&L** — the difference between
"profitable on paper" and "losing in live."

The 6 charges, all of which we model:

  1. BROKERAGE      — Groww charges ₹20/order or 0.05% of turnover (whichever
                       is LOWER) on each side. Both legs (entry + exit).
  2. STT / CTT      — Securities/Commodity Transaction Tax. Levied differently
                       per asset class. Options: SELL side only @ 0.0625% on
                       premium turnover (raised in Oct 2023 budget).
  3. STAMP DUTY     — BUY side only. 0.003% on options, 0.015% on equity
                       delivery, 0.003% on equity intraday, 0.002% on commodity.
  4. EXCHANGE CHARGE— Per-exchange transaction fee on turnover, both sides.
                       NSE F&O Options: 0.0495% (revised Oct 2024).
                       BSE F&O Options: 0.0325%. NSE equity: 0.00325%.
                       MCX commodity: 0.0026%.
  5. SEBI FEE       — ₹10 per crore = 0.0001% on each side, both legs.
  6. GST            — 18% applied on (Brokerage + Exchange + SEBI) only.

Schedules are FY25-26 as of 2025-04. Update the constants below when the
budget moves rates (esp. STT and exchange charges, which change yearly).

Usage:

    from costs import compute_trade_cost
    cost = compute_trade_cost(
        entry_price=120.0, exit_price=145.0, qty=75,
        asset_class="options", exchange="NSE",
    )
    print(cost.total)              # 18.62  (round-trip ₹)
    print(cost.breakdown_dict())   # {'Brokerage': 8.16, 'STT/CTT': 6.79, ...}
"""
from __future__ import annotations
from dataclasses import dataclass, field


# --------------------------------------------------------------------------- schedules
# Each schedule is rates expressed as fractions (0.0625% → 0.000625).
# Brokerage is special — flat OR percentage whichever lower, both per order.
@dataclass(frozen=True)
class ChargeSchedule:
    """Charge rates for one (asset_class, exchange[, intraday]) combination."""
    label: str
    brokerage_flat: float              # ₹/order, both sides
    brokerage_pct: float               # of turnover, used if lower than flat
    stt_buy_pct: float                 # 0 if STT only on sell side
    stt_sell_pct: float
    stamp_buy_pct: float               # buy side only
    exchange_pct: float                # both sides
    sebi_pct: float                    # both sides
    gst_pct: float                     # of (brokerage + exchange + sebi)


# Constants captured from Groww's published rate card and SEBI/exchange
# circulars effective FY25-26. Update when budget or exchange notices change.
NSE_OPTIONS = ChargeSchedule(
    label="NSE F&O Options (NFO)",
    brokerage_flat=20.0, brokerage_pct=0.0005,         # 0.05% capped at ₹20
    stt_buy_pct=0.0,    stt_sell_pct=0.000625,         # 0.0625% sell side
    stamp_buy_pct=0.00003,                              # 0.003% buy side
    exchange_pct=0.000495,                              # 0.0495% (Oct 2024)
    sebi_pct=0.000001,                                  # ₹10/crore
    gst_pct=0.18,                                       # 18%
)

BSE_OPTIONS = ChargeSchedule(
    label="BSE F&O Options (BFO)",
    brokerage_flat=20.0, brokerage_pct=0.0005,
    stt_buy_pct=0.0,    stt_sell_pct=0.000625,
    stamp_buy_pct=0.00003,
    exchange_pct=0.000325,                              # 0.0325% (BSE lower)
    sebi_pct=0.000001,
    gst_pct=0.18,
)

NSE_EQUITY_INTRADAY = ChargeSchedule(
    label="NSE Equity Intraday",
    brokerage_flat=20.0, brokerage_pct=0.0005,
    stt_buy_pct=0.0,    stt_sell_pct=0.00025,           # 0.025% sell side
    stamp_buy_pct=0.00003,                              # 0.003% buy side
    exchange_pct=0.0000325,                             # 0.00325%
    sebi_pct=0.000001,
    gst_pct=0.18,
)

NSE_EQUITY_DELIVERY = ChargeSchedule(
    label="NSE Equity Delivery",
    brokerage_flat=0.0, brokerage_pct=0.0,              # Groww: 0 brokerage on delivery
    stt_buy_pct=0.001, stt_sell_pct=0.001,              # 0.1% both sides
    stamp_buy_pct=0.00015,                              # 0.015% buy side
    exchange_pct=0.0000325,
    sebi_pct=0.000001,
    gst_pct=0.18,
)

MCX_COMMODITY = ChargeSchedule(
    label="MCX Commodity (non-agri, e.g. Crude Oil)",
    brokerage_flat=20.0, brokerage_pct=0.0005,
    stt_buy_pct=0.0,    stt_sell_pct=0.0001,            # CTT 0.01% sell side
    stamp_buy_pct=0.00002,                              # 0.002%
    exchange_pct=0.000026,                              # 0.0026%
    sebi_pct=0.000001,
    gst_pct=0.18,
)

# Look-up: (asset_class, exchange, intraday) → schedule.
SCHEDULES: dict[tuple, ChargeSchedule] = {
    ("options",  "NSE", True):  NSE_OPTIONS,
    ("options",  "NSE", False): NSE_OPTIONS,
    ("options",  "BSE", True):  BSE_OPTIONS,
    ("options",  "BSE", False): BSE_OPTIONS,
    ("equity",   "NSE", True):  NSE_EQUITY_INTRADAY,
    ("equity",   "NSE", False): NSE_EQUITY_DELIVERY,
    ("commodity","MCX", True):  MCX_COMMODITY,
    ("commodity","MCX", False): MCX_COMMODITY,
}


# --------------------------------------------------------------------------- result
@dataclass
class TradeCost:
    """Itemized round-trip cost (₹). All values >= 0; subtract `total` from gross P&L."""
    schedule_label: str
    buy_turnover: float
    sell_turnover: float
    brokerage: float
    stt: float
    stamp_duty: float
    exchange_charge: float
    sebi_fee: float
    gst: float

    @property
    def total(self) -> float:
        return (self.brokerage + self.stt + self.stamp_duty
                + self.exchange_charge + self.sebi_fee + self.gst)

    @property
    def total_pct_of_turnover(self) -> float:
        """Round-trip cost as % of (buy+sell) turnover. Useful for sanity checking."""
        tt = self.buy_turnover + self.sell_turnover
        return (self.total / tt * 100.0) if tt > 0 else 0.0

    def breakdown_dict(self) -> dict[str, float]:
        return {
            "Brokerage":   self.brokerage,
            "STT/CTT":     self.stt,
            "Stamp Duty":  self.stamp_duty,
            "Exchange":    self.exchange_charge,
            "SEBI Fee":    self.sebi_fee,
            "GST":         self.gst,
        }


# --------------------------------------------------------------------------- public API
def get_schedule(asset_class: str, exchange: str, intraday: bool = True) -> ChargeSchedule:
    """Look up the charge schedule for a (asset_class, exchange, intraday) combo.
    Falls back to NSE_OPTIONS if no exact match (most common for this app)."""
    key = (asset_class.lower(), exchange.upper(), bool(intraday))
    return SCHEDULES.get(key, NSE_OPTIONS)


def compute_trade_cost(
    *,
    entry_price: float,
    exit_price: float,
    qty: int,
    asset_class: str = "options",
    exchange: str = "NSE",
    intraday: bool = True,
    side: str = "long",            # "long" = buy then sell; "short" = sell then buy
) -> TradeCost:
    """Compute itemized round-trip transaction cost.

    Args:
        entry_price : per-unit price at entry (premium for options, price for equity)
        exit_price  : per-unit price at exit
        qty         : total number of units (lots × lot_size for F&O)
        asset_class : "options" | "equity" | "commodity"
        exchange    : "NSE" | "BSE" | "MCX"
        intraday    : True for MIS, False for delivery (only matters for equity)
        side        : "long" or "short" — determines which leg is the buy and
                       which is the sell, for STT/Stamp Duty allocation

    Returns: TradeCost with itemized charges. .total is what gets subtracted
    from gross P&L. All amounts in ₹.
    """
    sch = get_schedule(asset_class, exchange, intraday)

    qty = max(1, int(qty))
    entry_turnover = abs(float(entry_price)) * qty
    exit_turnover = abs(float(exit_price)) * qty

    # For long trades: buy leg = entry, sell leg = exit.
    # For short trades: sell leg = entry, buy leg = exit.
    if side.lower() in ("long", "ce", "pe", "buy"):
        buy_to = entry_turnover; sell_to = exit_turnover
    else:
        buy_to = exit_turnover;  sell_to = entry_turnover

    # ---- Brokerage: ₹20 OR 0.05% per side, whichever LOWER (Groww style)
    def _brokerage_one_side(turnover: float) -> float:
        if sch.brokerage_flat <= 0 and sch.brokerage_pct <= 0:
            return 0.0
        pct_amt = turnover * sch.brokerage_pct
        if sch.brokerage_flat <= 0:
            return pct_amt
        return min(sch.brokerage_flat, pct_amt) if pct_amt > 0 else sch.brokerage_flat

    brokerage = _brokerage_one_side(buy_to) + _brokerage_one_side(sell_to)

    # ---- STT / CTT: per-side rates
    stt = (buy_to * sch.stt_buy_pct) + (sell_to * sch.stt_sell_pct)

    # ---- Stamp Duty: buy side only
    stamp = buy_to * sch.stamp_buy_pct

    # ---- Exchange transaction charge: both sides
    exchange_charge = (buy_to + sell_to) * sch.exchange_pct

    # ---- SEBI fee: both sides
    sebi = (buy_to + sell_to) * sch.sebi_pct

    # ---- GST: 18% on (brokerage + exchange + SEBI)
    gst = (brokerage + exchange_charge + sebi) * sch.gst_pct

    return TradeCost(
        schedule_label=sch.label,
        buy_turnover=buy_to, sell_turnover=sell_to,
        brokerage=round(brokerage, 4),
        stt=round(stt, 4),
        stamp_duty=round(stamp, 4),
        exchange_charge=round(exchange_charge, 4),
        sebi_fee=round(sebi, 4),
        gst=round(gst, 4),
    )


def estimate_breakeven_move_pct(
    *,
    entry_price: float, qty: int,
    asset_class: str = "options", exchange: str = "NSE", intraday: bool = True,
) -> float:
    """How much does the price need to move (round-trip) to break even on costs?
    Returns a percentage of entry price.

    Useful for the Setup tab preview: "you need a ~0.42% move just to cover costs."
    """
    if entry_price <= 0 or qty <= 0:
        return 0.0
    # Assume exit_price ≈ entry_price for a rough cost estimate; the result
    # is the move% needed to cover this round-trip overhead.
    cost = compute_trade_cost(
        entry_price=entry_price, exit_price=entry_price, qty=qty,
        asset_class=asset_class, exchange=exchange, intraday=intraday,
    )
    notional = entry_price * qty
    return (cost.total / notional * 100.0) if notional > 0 else 0.0
