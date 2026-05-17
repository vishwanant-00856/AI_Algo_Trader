"""Kronos runtime — lazy load, in-memory cache, CPU-friendly.

Wraps the NeoQuasar/Kronos repo (https://github.com/shiyu-coder/Kronos)
so the dashboard can run forecasts without paying the heavy torch import
cost on every boot. Imports only fire when the user clicks "Load model".

One-time setup on the user's machine (the Kronos panel walks them through it):
    pip install torch transformers huggingface_hub einops
    git clone https://github.com/shiyu-coder/Kronos.git    # creates ./Kronos/

After that this module finds ./Kronos/ next to terminal.py and uses its
`model.py` classes (Kronos, KronosTokenizer, KronosPredictor).

The module never raises on import — every failure path is queryable via
`setup_status()` so the UI can render the right "what's missing" message.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- module state
# Survives across panel refreshes so we don't re-load weights on every render.
_state: dict[str, Any] = {
    "model": None,
    "tokenizer": None,
    "predictor": None,
    "model_id": None,        # variant name: "mini" | "small" | "base" | "large"
    "context_len": 0,
}

KRONOS_DIR = Path(__file__).parent / "Kronos"

# variant_name -> (tokenizer_repo, model_repo, max_context_bars)
VARIANTS: dict[str, tuple[str, str, int]] = {
    "mini":  ("NeoQuasar/Kronos-Tokenizer-2k",   "NeoQuasar/Kronos-mini",  2048),
    "small": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512),
    "base":  ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-base",  512),
    "large": ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-large", 512),
}

# Display-only metadata for the UI. Param counts are reported by the
# upstream repo; we cite them rather than introspecting (works without torch).
VARIANT_INFO: dict[str, dict] = {
    "mini":  {"params": "4.1 M",   "cpu_friendly": True,  "blurb": "Tiny — fastest, lowest fidelity"},
    "small": {"params": "24.7 M",  "cpu_friendly": True,  "blurb": "Recommended for CPU — good speed / fidelity"},
    "base":  {"params": "102.3 M", "cpu_friendly": False, "blurb": "Better fidelity; GPU recommended"},
    "large": {"params": "499.2 M", "cpu_friendly": False, "blurb": "Highest fidelity; GPU required"},
}


# --------------------------------------------------------------------------- env detection

def has_torch() -> bool:
    """True iff torch + transformers + huggingface_hub are importable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return False


def has_kronos_repo() -> bool:
    """True iff ./Kronos/ exists and looks like the upstream repo."""
    return KRONOS_DIR.exists() and (KRONOS_DIR / "model").exists() or \
           (KRONOS_DIR.exists() and (KRONOS_DIR / "model.py").exists())


def gpu_available() -> bool:
    """True iff CUDA / MPS device is reachable (cheap probe — only runs if torch is present)."""
    if not has_torch():
        return False
    try:
        import torch
        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
        return False
    except Exception:
        return False


def setup_status() -> dict:
    """Snapshot of current runtime state. Cheap — no torch import unless already loaded."""
    return {
        "torch_installed": has_torch(),
        "repo_present":    has_kronos_repo(),
        "gpu_available":   gpu_available(),
        "model_loaded":    _state["predictor"] is not None,
        "loaded_variant":  _state.get("model_id"),
        "context_len":     _state.get("context_len", 0),
    }


# --------------------------------------------------------------------------- model loading

def _ensure_path() -> None:
    """Add ./Kronos/ to sys.path so `from model import ...` works."""
    if has_kronos_repo() and str(KRONOS_DIR) not in sys.path:
        sys.path.insert(0, str(KRONOS_DIR))


def load_model(
    variant: str = "small",
    progress_cb: Callable[[str], None] | None = None,
) -> str:
    """Load a Kronos variant; cache it in module state.

    Returns one of:
      "MISSING_TORCH"   — torch / transformers not importable
      "MISSING_REPO"    — ./Kronos/ not cloned
      "ALREADY_LOADED"  — same variant already in memory
      "LOADED"          — fresh load complete

    Any other exception (download error, disk full, etc.) propagates up;
    callers should wrap in try/except and notify the user.
    """
    if not has_torch():
        return "MISSING_TORCH"
    if not has_kronos_repo():
        return "MISSING_REPO"
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}; valid: {list(VARIANTS)}")

    if _state["model_id"] == variant and _state["predictor"] is not None:
        return "ALREADY_LOADED"

    _ensure_path()
    tok_id, mdl_id, ctx_len = VARIANTS[variant]

    if progress_cb:
        progress_cb(f"Loading tokenizer · {tok_id}")
    # Lazy import only when actually loading — keeps cold starts fast.
    from model import Kronos, KronosTokenizer, KronosPredictor  # type: ignore
    tokenizer = KronosTokenizer.from_pretrained(tok_id)

    if progress_cb:
        progress_cb(f"Loading model · {mdl_id}  (~100 MB on first run)")
    model = Kronos.from_pretrained(mdl_id)

    if progress_cb:
        progress_cb("Building predictor")
    predictor = KronosPredictor(model, tokenizer, max_context=ctx_len)

    _state.update(
        model=model, tokenizer=tokenizer, predictor=predictor,
        model_id=variant, context_len=ctx_len,
    )
    return "LOADED"


def unload() -> None:
    """Free the model from memory (useful before switching variants).
    Just clearing references doesn't immediately drop GPU/CPU tensors —
    we explicitly gc and (if torch is loaded) drop CUDA cached blocks."""
    _state.update(model=None, tokenizer=None, predictor=None,
                    model_id=None, context_len=0)
    import gc
    gc.collect()
    # Best-effort CUDA cleanup. has_torch() avoids a stray import on
    # systems without torch — though if we got here, it's probably loaded.
    if has_torch():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass  # never let a memory hint take down the UI


# --------------------------------------------------------------------------- forecasting

def forecast(
    df: pd.DataFrame,
    pred_len: int = 30,
    sample_count: int = 5,
    temperature: float = 1.0,
    top_p: float = 0.9,
) -> dict:
    """Run a multi-sample forecast on the tail of df.

    Args:
      df            : OHLCV DataFrame (datetime-indexed).
                       'amount' is computed as close × volume if absent.
      pred_len      : forecast horizon (bars).
      sample_count  : number of independent samples; the fan band uses
                       median + 10/90 percentiles across these.
      temperature   : sampling temperature (higher = more diverse).
      top_p         : nucleus-sampling cutoff.

    Returns dict:
      median        : DataFrame indexed by future timestamps with cols
                       open / high / low / close / volume (median across samples)
      p10_close     : np.array (pred_len,)
      p90_close     : np.array (pred_len,)
      samples       : list[DataFrame] — raw per-sample forecasts (debug)
      future_ts     : pd.DatetimeIndex
    """
    if _state["predictor"] is None:
        raise RuntimeError("Kronos not loaded — call load_model() first.")
    if df is None or df.empty:
        raise ValueError("input df is empty")

    predictor = _state["predictor"]
    ctx = _state["context_len"]

    # Trim history to context window
    df_full = df.tail(ctx).copy()
    # Standardize column case
    df_full.columns = [c.lower() for c in df_full.columns]

    # Clean volume — Indian indices (NIFTY, BANKNIFTY, etc.) are computed,
    # not traded, so Groww often returns NaN/0 volume for the underlying.
    # Kronos refuses NaN, so replace with 0 (and a synthetic non-zero floor
    # so the tokenizer doesn't bin everything into "no volume" land).
    # pd.to_numeric coerces object-dtype columns to float64 cleanly, which
    # avoids the pandas FutureWarning that .fillna() emits on object dtype.
    if "volume" not in df_full.columns:
        df_full["volume"] = 0.0
    df_full["volume"] = pd.to_numeric(df_full["volume"], errors="coerce").fillna(0.0)
    if df_full["volume"].sum() == 0:
        # Pure index — fabricate a flat "1" to keep the token distribution alive
        df_full["volume"] = 1.0

    # Forward-fill price NaNs (gap fills, missed bars). If first row is NaN,
    # back-fill so we have something to start with. Coerce to numeric first
    # for the same FutureWarning reason.
    for col in ("open", "high", "low", "close"):
        if col not in df_full.columns:
            raise ValueError(f"df missing required column: {col}")
        df_full[col] = pd.to_numeric(df_full[col], errors="coerce").ffill().bfill()

    # Compute amount (turnover) if missing
    if "amount" not in df_full.columns:
        df_full["amount"] = df_full["close"] * df_full["volume"]
    else:
        df_full["amount"] = pd.to_numeric(df_full["amount"], errors="coerce").fillna(
            df_full["close"] * df_full["volume"])

    # Final sanity: drop any rows that still have NaN (shouldn't happen
    # after the cleaning above, but Kronos throws on any NaN — be defensive)
    cols = ["open", "high", "low", "close", "volume", "amount"]
    df_full = df_full.dropna(subset=cols)
    if df_full.empty:
        raise ValueError("all rows dropped after NaN cleaning — check input data")

    df_in = df_full[cols]
    # Reset the index — Kronos wants positional rows AND a separate
    # timestamp Series (with .dt accessor) rather than a DatetimeIndex.
    df_in = df_in.reset_index(drop=True)

    # Build timestamp Series — Kronos uses .dt.minute / .dt.hour internally,
    # so these must be Series, not DatetimeIndex.
    historical_idx = df_full.index
    # Interval inference: take the MEDIAN of all bar-to-bar diffs, not just
    # the last pair. The last two bars often straddle a session boundary
    # (e.g. Friday 15:30 -> Monday 09:15 = 1d 17h45m), which would otherwise
    # stamp future_ts with that bogus stride and break Kronos's time features.
    if len(historical_idx) >= 2:
        diffs = pd.Series(historical_idx).diff().dropna()
        interval = diffs.median() if len(diffs) else pd.Timedelta(minutes=5)
    else:
        interval = pd.Timedelta(minutes=5)
    future_idx = pd.date_range(
        start=historical_idx[-1] + interval, periods=pred_len, freq=interval,
    )
    x_ts = pd.Series(historical_idx, name="timestamp")
    y_ts = pd.Series(future_idx, name="timestamp")

    # Run multiple samples
    samples = []
    for _ in range(sample_count):
        pred = predictor.predict(
            df=df_in,
            x_timestamp=x_ts,
            y_timestamp=y_ts,
            pred_len=pred_len,
            T=temperature, top_p=top_p, sample_count=1,
        )
        # Standardize column names
        pred = pred.copy()
        pred.columns = [c.lower() for c in pred.columns]
        samples.append(pred)

    # Aggregate across samples
    closes = np.array([s["close"].values for s in samples])
    median_df = pd.DataFrame({
        "open":   np.median([s["open"].values   for s in samples], axis=0),
        "high":   np.median([s["high"].values   for s in samples], axis=0),
        "low":    np.median([s["low"].values    for s in samples], axis=0),
        "close":  np.median(closes, axis=0),
        "volume": np.median([s["volume"].values for s in samples], axis=0),
    }, index=future_idx)

    return {
        "median":    median_df,
        "p10_close": np.percentile(closes, 10, axis=0),
        "p90_close": np.percentile(closes, 90, axis=0),
        "samples":   samples,
        "future_ts": future_idx,
    }
