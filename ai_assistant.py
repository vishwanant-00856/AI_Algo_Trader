"""AI chat assistant. Wraps the Anthropic API with project-aware system prompt
and helpers to extract actionable artifacts (strategy plugins, orders) from
the model's response.

Design goals:
  - Plain markdown chat (not native tool use) — simpler to render in Streamlit
  - Two artifact types are recognized:
      1. Python code blocks with a `# strategy: <filename>.py` header marker —
         renderable as "Save plugin" buttons.
      2. ```order ... ``` fenced blocks holding YAML-like order specs —
         renderable as "Place order" cards (dry-run gated).
  - Streaming responses so the UI feels live.
  - System prompt re-built every turn with current context (selected strategy,
    last backtest stats, market data window). The model thus always knows what
    the user is looking at.
"""
from __future__ import annotations
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

ROOT = Path(__file__).parent
PLUGIN_DIR = ROOT / "custom_strategies"

DANGEROUS_TOKENS = (
    "os.system", "subprocess", "shutil.rmtree", "open(\"/", "open('/'",
    "__import__", "eval(", "exec(", "compile(",
)

# ---------------------------------------------------------------- system prompt
SYSTEM_PROMPT_TEMPLATE = """\
You are the AI strategy co-pilot embedded in **The Terminal** — a Streamlit-based
algo-trading dashboard for Indian markets (NIFTY/BANKNIFTY options on NSE,
equities, MCX commodities). You help the user (an active retail trader) develop
strategies, analyze backtests, and prepare orders.

# How the system works

The user's project lives at `{project_root}`. Key modules:

- `strategy.py` defines a `StrategyParams` dataclass and `STRATEGY_REGISTRY` dict
  mapping name -> signal function. Built-in strategies: ema_cross, supertrend,
  rsi_meanrev, macd_cross, bollinger_breakout, donchian_breakout, vwap_pullback,
  orb, chart_option.
- `backtest.py` implements `run_backtest(df, params, BacktestConfig)`. The engine
  is **risk-bounded**: per-trade risk capped by `risk_per_trade_pct` of capital,
  notional capped by `max_position_pct`, daily loss cap, and a bankruptcy halt
  when realized P&L hits -capital.
- `indicators.py` provides ema, sma, rsi, macd, bollinger, supertrend, adx, vwap,
  donchian, atr — use these in plugins, don't reinvent.
- `custom_strategies/` is auto-loaded on app start. Each plugin file exports a
  `register(registry, info)` function that adds entries.

# Plugin contract (when the user asks for a new strategy, generate this)

```python
# strategy: <name>.py
\"\"\"<one-line description>\"\"\"
from __future__ import annotations
import pandas as pd
from indicators import ema, rsi, macd, bollinger, supertrend, adx, vwap, donchian, atr

# Optional plugin-declared sliders
PARAMS = [
    {{"name": "threshold", "label": "...", "type": "float",
     "default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05, "help": "..."}},
]

# Optional sweep axes for built-in fields the strategy reuses
SWEEP_AXES = [
    {{"label": "EMA fast", "name": "ema_fast", "type": "int",
     "lo": 3, "hi": 50, "default_range": (5, 15), "step": 2}},
]

def _signal(df: pd.DataFrame, params) -> pd.DataFrame:
    out = df.copy()
    # ... compute indicators using params.ema_fast, params.rsi_period, etc. ...
    # Read plugin-declared params via params.custom_params.get("threshold", 0.5)
    sig = pd.Series(0, index=out.index, dtype=int)
    # +1 = long (buy CE in options mode), -1 = short (buy PE), 0 = flat
    sig[long_condition] = 1
    sig[short_condition] = -1
    out["signal"] = sig
    return out

def register(registry: dict, info: dict) -> None:
    registry["<name>"] = _signal
    info["<name>"] = ("Short title", "One-line hint")
```

When you generate a plugin, **always** include `# strategy: <filename>.py` as
the first line. The dashboard will detect this and offer a "Save & reload"
button. Do NOT use os/subprocess/eval/exec — they'll be rejected.

# Order placement

When the user asks you to place a trade, output a ```order block:

```order
symbol: NIFTY25000CE
side: BUY
qty: 75
exchange: NSE
segment: FNO
notes: <why>
```

The dashboard will surface this as a "Place order" card with a confirmation
button. **DRY_RUN is currently {dry_run_state}** — orders {dry_run_action}.
Never auto-confirm; always describe the trade and let the user click.

# Current context

- Asset: **{symbol}** on **{exchange}** ({asset_class})
- Timeframe: {interval}m bars
- Date window: {date_window}
- Capital: Rs.{capital:,.0f}   |   Daily loss cap: Rs.{daily_loss_cap:,.0f}
- Risk per trade: {risk_per_trade}%   |   Max position: {max_position}%
- Active strategies: {active_strategies}

# Latest backtest snapshot

{backtest_snapshot}

# Market data snapshot (most recent bars)

{market_snapshot}

# Style

- Be concrete. Reference specific values from the context above when relevant.
- For strategy ideas, give: rationale (one paragraph) → indicator combo →
  entry/exit rules → expected regime fit. Then the plugin code if asked.
- For analysis questions, ground claims in the backtest stats / market data.
- When the user is vague, ask one focused clarifying question.
- No fluff, no apologies, no "let me know if you need more". Just the answer.
"""


def make_system_prompt(*,
                       symbol: str, exchange: str, asset_class: str,
                       interval: int, date_window: str,
                       capital: float, daily_loss_cap: float,
                       risk_per_trade: float, max_position: float,
                       active_strategies: list[str],
                       dry_run: bool,
                       backtest_snapshot: str,
                       market_snapshot: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        project_root=str(ROOT),
        symbol=symbol, exchange=exchange, asset_class=asset_class,
        interval=interval, date_window=date_window,
        capital=capital, daily_loss_cap=daily_loss_cap,
        risk_per_trade=risk_per_trade, max_position=max_position,
        active_strategies=", ".join(active_strategies) or "(none picked)",
        dry_run_state="ON (no real orders)" if dry_run else "OFF (LIVE)",
        dry_run_action="will be logged but NOT submitted to the broker"
                       if dry_run else "will be submitted to Groww as MARKET orders",
        backtest_snapshot=backtest_snapshot or "(no backtest run yet — ask the user to click Run backtest)",
        market_snapshot=market_snapshot or "(no market data loaded yet)",
    )


# ---------------------------------------------------------------- streaming
def chat_stream(messages: list[dict], model: str, api_key: str,
                system: str, max_tokens: int = 4000) -> Iterator[str]:
    """Yield text chunks from Anthropic's streaming API.

    `messages` is a list of {"role": "user"|"assistant", "content": "..."}.
    Returns the joined response so the caller can store it.
    """
    if not api_key:
        yield "**Error**: ANTHROPIC_API_KEY is not set. Add it to your `.env` and restart Streamlit."
        return

    try:
        from anthropic import Anthropic
    except ImportError:
        yield "**Error**: `anthropic` package not installed. Run `pip install anthropic` and restart Streamlit."
        return

    client = Anthropic(api_key=api_key)
    try:
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        ) as stream:
            for chunk in stream.text_stream:
                yield chunk
    except Exception as e:
        log.exception("Anthropic stream error")
        yield f"\n\n**Error from Anthropic API**: `{e}`"


# ---------------------------------------------------------------- artifact extraction
@dataclass
class StrategyArtifact:
    filename: str
    code: str


@dataclass
class OrderArtifact:
    symbol: str
    side: str
    qty: int
    exchange: str
    segment: str
    notes: str
    raw: str


_STRATEGY_BLOCK = re.compile(
    r"```python\s*\n#\s*strategy:\s*([\w\-]+\.py)\s*\n(.*?)\n```",
    re.DOTALL | re.IGNORECASE,
)
_ORDER_BLOCK = re.compile(r"```order\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def extract_artifacts(text: str) -> tuple[list[StrategyArtifact], list[OrderArtifact]]:
    strategies: list[StrategyArtifact] = []
    for m in _STRATEGY_BLOCK.finditer(text):
        filename = m.group(1).strip()
        body = m.group(2)
        # Re-prepend the marker so the saved file matches what the AI suggested
        full = f"# strategy: {filename}\n{body}"
        strategies.append(StrategyArtifact(filename=filename, code=full))

    orders: list[OrderArtifact] = []
    for m in _ORDER_BLOCK.finditer(text):
        body = m.group(1)
        spec = _parse_order_spec(body)
        if spec is not None:
            spec.raw = body
            orders.append(spec)
    return strategies, orders


def _parse_order_spec(body: str) -> OrderArtifact | None:
    """Loose YAML-like parsing: 'key: value' lines."""
    fields: dict[str, str] = {}
    for line in body.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        fields[k.strip().lower()] = v.strip()

    try:
        return OrderArtifact(
            symbol=fields["symbol"].upper(),
            side=fields.get("side", "BUY").upper(),
            qty=int(fields["qty"]),
            exchange=fields.get("exchange", "NSE").upper(),
            segment=fields.get("segment", "FNO").upper(),
            notes=fields.get("notes", ""),
            raw="",
        )
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------- plugin save
def save_plugin(filename: str, code: str) -> tuple[bool, str]:
    """Write a plugin file under custom_strategies/. Returns (ok, message).

    Refuses to save if dangerous tokens are present or filename escapes the
    plugin directory.
    """
    if not filename.endswith(".py") or "/" in filename or "\\" in filename or filename.startswith("_"):
        return False, f"refused: invalid filename {filename!r}"

    lowered = code.lower()
    for tok in DANGEROUS_TOKENS:
        if tok in lowered:
            return False, f"refused: contains dangerous token `{tok}`"

    if "def register" not in code:
        return False, "refused: plugin is missing `register()` function"

    target = PLUGIN_DIR / filename
    try:
        target.write_text(code, encoding="utf-8")
    except Exception as e:
        return False, f"failed to write {target}: {e}"
    return True, f"saved to {target}"


# ---------------------------------------------------------------- order helpers
def order_summary(o: OrderArtifact) -> str:
    note = f" — {o.notes}" if o.notes else ""
    return f"**{o.side}** {o.qty} × `{o.symbol}` ({o.exchange}/{o.segment}){note}"


# ---------------------------------------------------------------- drawdown diagnosis
def diagnose_drawdown(
    *,
    model: str,
    api_key: str,
    peak_ts,
    trough_ts,
    depth_pct: float,
    depth_abs: float,
    duration_bars: int,
    strategy_kind: str,
    params_repr: str,
    trades_in_window,           # pd.DataFrame
    available_columns: list,
    market_snapshot: str = "",
) -> dict:
    """Ask Claude to diagnose a drawdown and propose pandas-eval filter rules.

    Returns a dict shaped like:
        {"diagnosis": str, "root_cause": str, "filters": [
            {"name": str, "rule": str, "rationale": str, "expected_savings": str},
            ...
         ]}

    Network or parse failures degrade gracefully into a single error entry —
    never raises, so the UI can render whatever came back without crashing.
    """
    import json as _json
    import re as _re

    if not api_key:
        return {
            "diagnosis": "Anthropic API key not set. Add ANTHROPIC_API_KEY in Settings.",
            "root_cause": "missing_api_key",
            "filters": [],
        }

    # Build a compact, model-friendly view of the losing trades.
    trades_table = ""
    if trades_in_window is not None and len(trades_in_window) > 0:
        sample = trades_in_window.head(25)
        for _, t in sample.iterrows():
            try:
                ets = t.get("entry_ts")
                xts = t.get("exit_ts")
                if hasattr(ets, "strftime"):
                    ets = ets.strftime("%Y-%m-%d %H:%M")
                if hasattr(xts, "strftime"):
                    xts = xts.strftime("%Y-%m-%d %H:%M")
                trades_table += (
                    f"  entry={ets} exit={xts} side={t.get('side','?')} "
                    f"strike={t.get('strike',0):.0f} pnl={t.get('pnl',0):+,.0f} "
                    f"reason={t.get('reason','?')}\n"
                )
            except Exception:
                pass
    else:
        trades_table = "  (no trades in this window — equity dropped from MTM only)\n"

    cols_csv = ", ".join(available_columns) if available_columns else "open, high, low, close, signal"

    system = (
        "You are a quantitative trading analyst diagnosing backtest drawdowns. "
        "Always return STRICT JSON — no markdown, no code fences, no commentary "
        "before or after the JSON object. Filter rules MUST be valid pandas "
        ".eval() expressions referencing only the listed columns."
    )

    peak_str = peak_ts.strftime("%Y-%m-%d %H:%M") if hasattr(peak_ts, "strftime") else str(peak_ts)
    trough_str = trough_ts.strftime("%Y-%m-%d %H:%M") if hasattr(trough_ts, "strftime") else str(trough_ts)

    user = f"""Analyze this strategy drawdown.

DRAWDOWN PERIOD : {peak_str}  →  {trough_str}  ({duration_bars} bars)
DEPTH           : -{depth_pct:.2f}% of peak equity (~Rs {depth_abs:,.0f})

ACTIVE STRATEGY : {strategy_kind}
PARAMS          : {params_repr}

TRADES IN WINDOW ({len(trades_in_window) if trades_in_window is not None else 0}):
{trades_table}

MARKET CONTEXT  :
{market_snapshot or '  (none provided)'}

AVAILABLE COLUMNS for filter expressions: {cols_csv}

Return JSON in this EXACT shape (raw JSON only, no code blocks):

{{
  "diagnosis": "1-2 sentences explaining what went wrong, grounded in the trades shown",
  "root_cause": "single short phrase (e.g. 'overtrading in chop', 'tight SL whipsaws', 'shorted into uptrend')",
  "filters": [
    {{
      "name": "short descriptive name (under 6 words)",
      "rule": "valid pandas .eval() expression on signals DataFrame; uses ONLY columns from the list above",
      "rationale": "1 sentence: why this filter would have helped",
      "expected_savings": "rough estimate as a string, e.g. 'avoids ~40% of losses'"
    }}
  ]
}}

Provide 1-3 filter suggestions. Each rule MUST evaluate to a boolean Series.
Examples of valid rules:  "rsi < 70", "adx > 20 & ema_fast > ema_slow", "(close - ema_slow).abs() < 30"
"""

    try:
        chunks = list(chat_stream(
            messages=[{"role": "user", "content": user}],
            model=model, api_key=api_key, system=system, max_tokens=1500,
        ))
        raw = "".join(chunks).strip()
    except Exception as e:
        return {
            "diagnosis": f"AI request failed: {type(e).__name__}: {e}",
            "root_cause": "api_error", "filters": [],
        }

    # Strip code fences if Claude added them despite instructions.
    raw = raw.strip()
    if raw.startswith("```"):
        # Remove leading fence (```json or ```)
        raw = _re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = _re.sub(r"```\s*$", "", raw).strip()

    # Last-ditch: try to extract the first {...} block if there's surrounding prose.
    if not raw.startswith("{"):
        m = _re.search(r"\{.*\}", raw, flags=_re.DOTALL)
        if m:
            raw = m.group(0)

    try:
        data = _json.loads(raw)
    except Exception as e:
        log.warning("diagnose_drawdown: JSON parse failed: %s | raw=%r", e, raw[:300])
        return {
            "diagnosis": f"AI returned non-JSON: {raw[:300]}",
            "root_cause": "parse_error", "filters": [],
        }

    # Defensive normalization — always return our expected shape.
    return {
        "diagnosis": str(data.get("diagnosis", ""))[:600],
        "root_cause": str(data.get("root_cause", ""))[:120],
        "filters": [
            {
                "name": str(f.get("name", ""))[:80],
                "rule": str(f.get("rule", ""))[:200],
                "rationale": str(f.get("rationale", ""))[:400],
                "expected_savings": str(f.get("expected_savings", ""))[:80],
            }
            for f in (data.get("filters") or [])[:3]
            if isinstance(f, dict) and f.get("rule")
        ],
    }


def execute_order(o: OrderArtifact, groww, dry_run: bool) -> tuple[bool, str]:
    """Place a market order via Groww (or log the intent if dry_run)."""
    if dry_run or groww is None:
        log.info("[AI/DRY] %s %s qty=%d on %s/%s", o.side, o.symbol, o.qty, o.exchange, o.segment)
        return True, f"DRY RUN — would have submitted {o.side} {o.qty} {o.symbol} on {o.exchange}/{o.segment}"

    try:
        resp = groww.place_order(
            trading_symbol=o.symbol,
            quantity=int(o.qty),
            validity=groww.VALIDITY_DAY,
            exchange=getattr(groww, f"EXCHANGE_{o.exchange}"),
            segment=getattr(groww, f"SEGMENT_{o.segment}"),
            product=groww.PRODUCT_MIS,
            order_type=groww.ORDER_TYPE_MARKET,
            transaction_type=getattr(groww, f"TRANSACTION_TYPE_{o.side}"),
            price=0,
        )
        log.info("[AI/LIVE] order resp: %s", resp)
        return True, f"submitted: {resp}"
    except Exception as e:
        log.exception("AI order failed")
        return False, f"order failed: {e}"
