"""Multi-leg option recipe builders — Kakushadze & Serur Chapter 2.

Each recipe takes a directional signal (+1 long-bias / -1 short-bias / 0 vol-bias)
and produces a list of `LegSpec` describing what to buy/sell. The backtest
engine and live executor consume `LegSpec`s, prices each leg, sums net
debit/credit, and runs the position as a single multi-leg trade.

Recipes implemented (matching the paper's classics):

  - "naked_atm"        — current behavior. +1 buys ATM CE, -1 buys ATM PE.
  - "long_straddle"    — §2.22. Buy ATM CE + buy ATM PE. Vol-expansion bet.
  - "long_strangle"    — §2.23. Buy OTM CE + buy OTM PE. Cheaper than straddle,
                          wider break-even.
  - "bull_call_spread" — §2.6. Long ATM CE + short OTM CE. Directional +.
  - "bear_put_spread"  — §2.9. Long ATM PE + short OTM PE. Directional -.
  - "long_iron_condor" — §2.50. Short OTM CE + long further-OTM CE +
                          short OTM PE + long further-OTM PE. Range-bound
                          credit play.

Each recipe returns a list of `LegSpec`s. `direction_filter` says which
underlying signals fire the recipe: e.g. "bull_call_spread" only fires on
+1 signals; "long_straddle" fires on either ±1 (it's a vol bet, neutral
to direction). For "long_iron_condor", the signal interpretation differs
— used for "expect range / no big move" — and we accept any non-zero
signal as a trigger, leaving signal interpretation to the user.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class LegSpec:
    """Recipe-level description of one option leg, BEFORE pricing.

    side          : "CE" (call) or "PE" (put)
    leg_direction : +1 = long this leg (debit), -1 = short this leg (credit)
    strike_offset : integer multiplier of strike_step from ATM
                     (0 = at-the-money, +2 = two strikes OTM call /
                      ITM put, etc. — interpretation depends on side)
    """
    side: str
    leg_direction: int
    strike_offset: int


# --- Recipe registry ----------------------------------------------------

# Each value is a tuple: (build_fn, direction_filter, blurb)
#   build_fn(direction) -> list[LegSpec]
#   direction_filter:
#     "any"   — fires on +1 or -1 signal
#     "long"  — fires on +1 only
#     "short" — fires on -1 only

def _naked_atm(direction: int) -> list[LegSpec]:
    side = "CE" if direction == 1 else "PE"
    return [LegSpec(side=side, leg_direction=+1, strike_offset=0)]


def _long_straddle(direction: int) -> list[LegSpec]:
    # Direction doesn't matter — buying both calls AND puts at ATM.
    return [
        LegSpec(side="CE", leg_direction=+1, strike_offset=0),
        LegSpec(side="PE", leg_direction=+1, strike_offset=0),
    ]


def _long_strangle(direction: int) -> list[LegSpec]:
    # 1 strike OTM on each side. CE strike is above spot, PE strike below.
    return [
        LegSpec(side="CE", leg_direction=+1, strike_offset=+1),
        LegSpec(side="PE", leg_direction=+1, strike_offset=-1),
    ]


def _bull_call_spread(direction: int) -> list[LegSpec]:
    # Long ATM CE + short OTM CE. The short leg caps upside but cuts cost.
    return [
        LegSpec(side="CE", leg_direction=+1, strike_offset=0),
        LegSpec(side="CE", leg_direction=-1, strike_offset=+2),
    ]


def _bear_put_spread(direction: int) -> list[LegSpec]:
    return [
        LegSpec(side="PE", leg_direction=+1, strike_offset=0),
        LegSpec(side="PE", leg_direction=-1, strike_offset=-2),
    ]


def _long_iron_condor(direction: int) -> list[LegSpec]:
    # Sell strangle inside (offset ±1) + buy wider strangle outside (offset ±3).
    # Net credit position — profits if spot stays inside the inner strikes.
    return [
        LegSpec(side="CE", leg_direction=-1, strike_offset=+1),   # short inner CE
        LegSpec(side="CE", leg_direction=+1, strike_offset=+3),   # long outer CE wing
        LegSpec(side="PE", leg_direction=-1, strike_offset=-1),   # short inner PE
        LegSpec(side="PE", leg_direction=+1, strike_offset=-3),   # long outer PE wing
    ]


RECIPES: dict[str, tuple[callable, str, str]] = {
    "naked_atm":         (_naked_atm,         "any",   "Naked ATM CE/PE (single leg, default)"),
    "long_straddle":     (_long_straddle,     "any",   "Buy ATM CE + ATM PE (vol expansion bet)"),
    "long_strangle":     (_long_strangle,     "any",   "Buy OTM CE + OTM PE (cheaper vol bet)"),
    "bull_call_spread":  (_bull_call_spread,  "long",  "Long ATM CE + short OTM CE (defined-risk bullish)"),
    "bear_put_spread":   (_bear_put_spread,   "short", "Long ATM PE + short OTM PE (defined-risk bearish)"),
    "long_iron_condor":  (_long_iron_condor,  "any",   "Sell inner strangle, buy outer wings (range-bound)"),
}


def build_legs(recipe: str, direction: int) -> list[LegSpec]:
    """Return the list of LegSpecs for `recipe` at this `direction` (+1/-1).

    If the recipe's direction_filter doesn't match (e.g. bull_call_spread on
    a -1 signal), returns an empty list — caller should skip the trade.

    Raises:
      KeyError on unknown recipe name.
    """
    if recipe not in RECIPES:
        raise KeyError(f"unknown option recipe: {recipe!r}; valid: {list(RECIPES)}")
    build_fn, dir_filter, _ = RECIPES[recipe]
    if dir_filter == "long"  and direction != 1:
        return []
    if dir_filter == "short" and direction != -1:
        return []
    return build_fn(direction)


def is_directional_recipe(recipe: str) -> bool:
    """True if the recipe only fires on one side (bull_call_spread, bear_put_spread)."""
    if recipe not in RECIPES:
        return False
    _, dir_filter, _ = RECIPES[recipe]
    return dir_filter in ("long", "short")


def recipe_names() -> list[str]:
    """All registered recipe names (for UI dropdowns)."""
    return list(RECIPES.keys())


def recipe_blurb(name: str) -> str:
    """Short human-readable description."""
    if name not in RECIPES:
        return ""
    return RECIPES[name][2]
