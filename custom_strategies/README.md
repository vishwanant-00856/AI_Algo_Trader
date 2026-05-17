# Custom strategy plugins

Drop a Python file in this directory and it shows up in the dashboard
sidebar's **Active strategies** multiselect on next Streamlit restart.

## The contract

Each plugin file must export a `register(registry, info)` function. That
function receives the global strategy registry and info dict, and adds
its entries:

```python
def register(registry: dict, info: dict) -> None:
    registry["my_strategy"] = my_signal_function
    info["my_strategy"] = (
        "Short title",                         # shown bold in sidebar
        "One-line description / hint",         # shown grey under title
    )
```

## Signal function contract

```python
def my_signal_function(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    # ... compute your signal logic using df['open','high','low','close','volume'] ...
    out["signal"] = ...   # +1 long, -1 short, 0 flat
    return out
```

- **Input** `df`: OHLCV indexed by timestamp (5m, 15m, 1H, etc.)
- **Input** `params`: a `StrategyParams` dataclass with all sliders
  pre-filled (`params.ema_fast`, `params.rsi_period`, etc.)
- **Output**: the same df with at least a `signal` column added.
  Optionally add indicator columns (e.g., `ema_fast`, `rsi`) so the
  Chart tab can overlay them.

## What you get for free once registered

- Appears in the strategy multiselect in the dashboard sidebar
- All universal filters apply automatically: ADX, time-of-day,
  volatility (GARCH), HMM regime
- Trailing stop and premium stop loss work out of the box
- Auto-saved to the leaderboard SQLite after every backtest run
- Available in Compare and Param Sweep tabs without any extra work

## Plugin-declared parameters (sliders)

If your strategy needs custom tunable parameters that aren't on
`StrategyParams`, declare them in a top-level `PARAMS` list. The
dashboard renders the matching widgets automatically when your strategy
is selected.

```python
PARAMS = [
    {"name": "threshold", "label": "Confluence threshold", "type": "float",
     "default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05,
     "help": "Higher = stricter confluence"},
    {"name": "use_volume", "label": "Require volume uptick", "type": "bool",
     "default": False, "help": "Skip entries on low-volume bars"},
    {"name": "exit_mode", "label": "Exit mode", "type": "select",
     "default": "midband", "options": ["midband", "opposite"],
     "help": "midband = exit on return to mid; opposite = wait for opposite signal"},
]
```

**Supported `type` values:**
- `"int"` — integer slider; needs `min`, `max`, optional `step`
- `"float"` — float slider; needs `min`, `max`, optional `step`
- `"bool"` — checkbox
- `"select"` — dropdown; needs `options` list
- `"text"` — text input

**Read values inside your signal function:**
```python
def _signal(df, params):
    threshold = params.custom_params.get("threshold", 0.5)
    if params.custom_params.get("use_volume"):
        ...
```

`params.custom_params` is a plain dict — always use `.get(name, default)`
for safety in case a value is missing.

## Example

See `ema_rsi_confluence.py` for a full working example with both
reused fields (ema_fast, rsi_period) and plugin-declared params
(rsi_long_max, require_volume_uptick).

## Sweep-tab integration

Plugin-declared params (`PARAMS`) are **automatically sweepable** in the
Robustness tab — any int/float param shows up as a sweep axis option.
Bool and select params are excluded (only numeric axes can be gridded).

If your plugin reuses **built-in fields** (e.g. `ema_fast`, `rsi_period`)
and you want those sweepable too, declare a `SWEEP_AXES` list:

```python
SWEEP_AXES = [
    {"label": "EMA fast", "name": "ema_fast", "type": "int",
     "lo": 3, "hi": 50, "default_range": (5, 15), "step": 2},
    {"label": "EMA slow", "name": "ema_slow", "type": "int",
     "lo": 5, "hi": 100, "default_range": (15, 40), "step": 5},
]
```

Field names must match `StrategyParams` dataclass fields exactly.
Default range and step drive the sweep slider's initial values.

## When to edit `strategy.py` instead

You almost never need to. The plugin system covers:
- Custom logic (signal function)
- Custom params with auto-rendered sliders (PARAMS)
- Custom sweep axes (PARAMS + SWEEP_AXES)
- Sidebar tuning, leaderboard, filters, risk gates — all automatic

Edit `strategy.py` only if you need a **fundamentally new field** on
`StrategyParams` that doesn't fit the plugin model (extremely rare).

## Hot-reload note

Streamlit hot-reloads `app.py` on save, but **not** plugin files. After
adding or editing a plugin, restart Streamlit:

```
python -m streamlit run app.py
```
