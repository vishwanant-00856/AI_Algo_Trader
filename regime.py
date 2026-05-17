"""Hidden Markov Model regime classifier.

Trains a Gaussian HMM on (log return, realized volatility) features. Each
hidden state represents a distinct market regime. We auto-label the states
by their (mean_return, mean_vol) signature into:
  - bull_trend  : positive return, low/medium vol
  - bear_trend  : negative return, low/medium vol
  - chop        : near-zero return, low vol (range-bound)
  - stress      : high vol regardless of return (panic / volatile drift)

Why this matters: trend-following strategies bleed in chop; mean-reversion
bleeds in trends. Filtering entries by regime keeps each strategy in its
favorable environment.
"""
from __future__ import annotations
import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False

REGIMES = ["bull_trend", "bear_trend", "chop", "stress"]


@dataclass
class RegimeModel:
    n_states: int
    state_to_label: dict     # {state_idx: regime_name}
    means: np.ndarray        # state means in feature space
    model: object | None     # the underlying HMM (None when fit failed)
    feature_cols: list       # column names used for features


def _features(df: pd.DataFrame, vol_window: int = 20) -> pd.DataFrame:
    """Returns: 'log_ret', 'rv'. Drops first NaN row."""
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_window).std()
    out = pd.DataFrame({"log_ret": log_ret, "rv": rv}).dropna()
    return out


def _label_states(model, feature_cols: list) -> dict:
    """Map each state index to a regime name based on its (mean_ret, mean_vol).

    Heuristic:
      - State with highest vol -> 'stress'
      - Of the remaining states, the one with highest mean return -> 'bull_trend'
      - The one with lowest mean return -> 'bear_trend'
      - The middle one -> 'chop'
    With 4 states we get a clean 4-way split. With fewer/more we still produce
    valid labels, just with merged/duplicated semantics.
    """
    means = model.means_
    n = means.shape[0]
    ret_idx = feature_cols.index("log_ret")
    vol_idx = feature_cols.index("rv")
    mean_ret = means[:, ret_idx]
    mean_vol = means[:, vol_idx]

    # Find the highest-vol state -> stress
    stress = int(np.argmax(mean_vol))
    remaining = [i for i in range(n) if i != stress]

    # Order remaining by mean_ret
    remaining.sort(key=lambda i: mean_ret[i])
    labels = {stress: "stress"}
    if len(remaining) >= 1:
        labels[remaining[0]] = "bear_trend"
    if len(remaining) >= 2:
        labels[remaining[-1]] = "bull_trend"
    if len(remaining) >= 3:
        # middle one(s) -> chop
        for i in remaining[1:-1]:
            labels[i] = "chop"
    return labels


def fit(df: pd.DataFrame, n_states: int = 4, vol_window: int = 20,
        seed: int = 42) -> RegimeModel | None:
    """Fit a GaussianHMM on (log_ret, rv) features. Returns None if fit fails."""
    if not HAS_HMM:
        log.warning("hmmlearn not installed; regime classifier disabled")
        return None

    feats = _features(df, vol_window)
    if len(feats) < max(50, n_states * 10):
        log.warning("not enough bars (%d) to fit HMM with %d states", len(feats), n_states)
        return None

    X = feats.values
    # Multiple random starts. Diag covariance fits faster; full is more
    # expressive but slower and more prone to non-convergence on short series.
    best_model = None
    best_score = -np.inf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for s in (seed, seed + 1, seed + 17):
                m = GaussianHMM(n_components=n_states, covariance_type="diag",
                                n_iter=500, tol=1e-3, random_state=s)
                try:
                    m.fit(X)
                    score = m.score(X)
                    if score > best_score:
                        best_score = score
                        best_model = m
                except Exception:
                    continue
    except Exception as e:
        log.warning("HMM fit failed: %s", e)
        return None

    if best_model is None:
        log.warning("HMM did not converge across all random starts")
        return None
    model = best_model

    labels = _label_states(model, feats.columns.tolist())
    return RegimeModel(
        n_states=n_states,
        state_to_label=labels,
        means=model.means_,
        model=model,
        feature_cols=feats.columns.tolist(),
    )


def classify(df: pd.DataFrame, rm: RegimeModel, vol_window: int = 20) -> pd.Series:
    """Return a per-bar regime label series aligned to df.index. Uses Viterbi
    for the most-likely state sequence given the data.
    """
    if rm is None or rm.model is None:
        return pd.Series(["unknown"] * len(df), index=df.index)
    feats = _features(df, vol_window)
    if feats.empty:
        return pd.Series(["unknown"] * len(df), index=df.index)
    states = rm.model.predict(feats.values)
    label_series = pd.Series([rm.state_to_label.get(s, "unknown") for s in states],
                             index=feats.index)
    # Forward-fill to cover the warmup bars at the head of df
    out = pd.Series(index=df.index, dtype=object)
    out.loc[label_series.index] = label_series
    return out.bfill().fillna("unknown")


def current_regime(df: pd.DataFrame, rm: RegimeModel, vol_window: int = 20) -> str:
    s = classify(df, rm, vol_window)
    return s.iloc[-1] if len(s) else "unknown"
