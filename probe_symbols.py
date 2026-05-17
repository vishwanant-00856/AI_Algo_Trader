"""Probe Groww for macro/index/currency symbols.

Tries each candidate symbol across plausible (exchange, segment) combos and
reports which ones return candle data. Run once to find what's available
without adding any external dependencies.
"""
from __future__ import annotations
from datetime import datetime, timedelta

from auth import get_client
from data import fetch_candles

# (label, [candidate trading symbols], [(exchange, segment) combos to try])
PROBES = [
    ("India VIX (NSE volatility index)",
     ["INDIAVIX", "INDIA VIX", "INDIAVIX-INDEX", "NIFTY VIX"],
     [("NSE", "CASH")]),
    ("USD/INR currency pair",
     ["USDINR", "USDINR-FUT", "USD-INR"],
     [("NSE", "CURRENCY"), ("NSE", "CASH")]),
    ("EUR/INR",
     ["EURINR"],
     [("NSE", "CURRENCY")]),
    ("GBP/INR",
     ["GBPINR"],
     [("NSE", "CURRENCY")]),
    ("NIFTY 50 (control — should work)",
     ["NIFTY"],
     [("NSE", "CASH")]),
    ("BANKNIFTY (control)",
     ["BANKNIFTY"],
     [("NSE", "CASH")]),
    ("Sensex",
     ["SENSEX"],
     [("BSE", "CASH"), ("NSE", "CASH")]),
    ("MCX CRUDEOIL (control — already in presets)",
     ["CRUDEOIL", "CRUDEOILM"],
     [("MCX", "COMMODITY")]),
    ("MCX Gold",
     ["GOLD", "GOLDM"],
     [("MCX", "COMMODITY")]),
    ("MCX Silver",
     ["SILVER", "SILVERM"],
     [("MCX", "COMMODITY")]),
    ("MCX Natural Gas",
     ["NATURALGAS", "NATGASMINI"],
     [("MCX", "COMMODITY")]),
    ("Bank Nifty Index alt name",
     ["NIFTY BANK", "NIFTY-BANK"],
     [("NSE", "CASH")]),
    ("FINNIFTY",
     ["FINNIFTY"],
     [("NSE", "CASH")]),
    ("MIDCPNIFTY",
     ["MIDCPNIFTY"],
     [("NSE", "CASH")]),
]


def main():
    g = get_client()
    end = datetime.now().replace(second=0, microsecond=0)
    start = end - timedelta(days=3)

    print(f"\nProbing Groww from {start} to {end}\n")
    print(f"{'#':3} {'STATUS':6} {'SYMBOL':22} {'EX':4} {'SEG':10} {'BARS':>6}  LATEST CLOSE")
    print("-" * 80)

    rows = []
    for i, (label, syms, combos) in enumerate(PROBES, 1):
        print(f"\n[{i}] {label}")
        any_ok = False
        for sym in syms:
            for ex, seg in combos:
                try:
                    df = fetch_candles(g, sym, start, end, interval_min=60,
                                       exchange=ex, segment=seg)
                    if not df.empty:
                        last = float(df["close"].iloc[-1])
                        print(f"    OK   {sym:22} {ex:4} {seg:10} {len(df):6}  {last:,.2f}")
                        rows.append((label, sym, ex, seg, len(df), last))
                        any_ok = True
                    else:
                        print(f"    --   {sym:22} {ex:4} {seg:10} (empty)")
                except Exception as e:
                    msg = str(e)[:60]
                    print(f"    !!   {sym:22} {ex:4} {seg:10} ERR  {msg}")
        if not any_ok:
            print(f"    [no working combo found]")

    # Summary
    print("\n" + "=" * 80)
    print("WORKING SYMBOLS (use these in fetch_candles):")
    print("=" * 80)
    if not rows:
        print("  (none beyond what's already in presets)")
    else:
        for label, sym, ex, seg, n, last in rows:
            print(f"  - {label}")
            print(f"      symbol={sym!r}  exchange={ex!r}  segment={seg!r}")
            print(f"      ({n} bars, latest close {last:,.2f})")


if __name__ == "__main__":
    main()
