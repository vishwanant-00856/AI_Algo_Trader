# Strategy Backtest Report — NIFTY

- **Window**: 2026-01-01 09:15:00 → 2026-04-30 15:25:00  
- **Bars**: 6,000 (5m, 80 sessions)  
- **Capital**: Rs.1,00,000   **Daily loss cap**: Rs.5,000  
- **Lot**: 75   **Strike step**: 50.0   **IV**: 0.15  
- **Slippage**: 0.05% per side   **Cost**: Rs.25.0/lot RT
- **Premium SL**: 30%   **Asset class**: options (synthetic BS-priced ATM CE/PE)

## Ranking by Net P&L

| # | Strategy | Trades | Net P&L | Win % | Avg Win | Avg Loss | PF | Sharpe | MaxDD | Expectancy | Best | Worst |
|---|----------|--------|---------|-------|---------|----------|----|--------|-------|------------|------|-------|
| 1 | `ema_rsi_confluence` | 321 | Rs.488,877 | 43.0% | Rs.6,337 | Rs.-2,108 | 2.27 | 3.60 | Rs.-53,832 | Rs.1,523 | Rs.135,122 | Rs.-13,265 |
| 2 | `supertrend` | 120 | Rs.485,005 | 30.8% | Rs.19,335 | Rs.-2,776 | 3.11 | 3.38 | Rs.-67,540 | Rs.4,042 | Rs.259,359 | Rs.-14,259 |
| 3 | `bollinger_breakout` | 169 | Rs.484,084 | 40.8% | Rs.10,653 | Rs.-2,510 | 2.93 | 5.75 | Rs.-62,324 | Rs.2,864 | Rs.75,600 | Rs.-10,244 |
| 4 | `vwap_pullback` | 199 | Rs.461,280 | 32.2% | Rs.11,585 | Rs.-2,075 | 2.65 | 4.75 | Rs.-46,009 | Rs.2,318 | Rs.120,826 | Rs.-14,259 |
| 5 | `donchian_breakout` | 163 | Rs.438,072 | 42.9% | Rs.9,982 | Rs.-2,803 | 2.68 | 5.61 | Rs.-62,239 | Rs.2,688 | Rs.75,600 | Rs.-14,259 |
| 6 | `macd_cross` | 317 | Rs.410,026 | 27.8% | Rs.9,178 | Rs.-1,736 | 2.03 | 4.68 | Rs.-59,562 | Rs.1,293 | Rs.67,852 | Rs.-13,265 |
| 7 | `ema_cross` | 167 | Rs.385,034 | 25.7% | Rs.15,601 | Rs.-2,305 | 2.35 | 4.82 | Rs.-57,214 | Rs.2,306 | Rs.67,926 | Rs.-13,265 |
| 8 | `orb` | 100 | Rs.99,748 | 22.0% | Rs.14,783 | Rs.-2,891 | 1.44 | 1.99 | Rs.-77,594 | Rs.997 | Rs.69,460 | Rs.-13,207 |
| 9 | `rsi_meanrev` | 77 | Rs.24,677 | 19.5% | Rs.18,739 | Rs.-4,136 | 1.10 | 0.44 | Rs.-73,860 | Rs.320 | Rs.87,019 | Rs.-14,549 |

## Notes

- All strategies use default `StrategyParams` — no per-strategy tuning.
- Universal filters off (ADX, vol, regime, time-of-day, trail).
- Option premium is **synthetic Black-Scholes** at constant IV; live results will differ.
- Sized to use the daily loss budget; one position at a time.
- Trade CSVs written under `logs/all_strategies/`.