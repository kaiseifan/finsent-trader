"""Stage 4: predict next-day direction, walking forward through time.

For each test month the model is fitted on everything that was already known
before that month began, then asked to predict that month. No test month is
ever seen during fitting, which is how the model would have had to operate
in real life.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import PRICE_FEATURES, VOLUME_FEATURES, sentiment_features

MIN_TRAIN_ROWS = 500


def signal_feature_sets(models: list[str]) -> dict[str, list[str]]:
    """Which columns each competing signal is allowed to look at."""
    sets = {m: sentiment_features(m) + VOLUME_FEATURES for m in models}
    if len(models) > 1:  # every model's sentiment plus prices
        sets["combined"] = [f for m in models for f in sentiment_features(m)] + VOLUME_FEATURES + PRICE_FEATURES
    sets["price_only"] = list(PRICE_FEATURES)  # reference point: no tweets at all
    return sets


def walk_forward(panel: pd.DataFrame, features: list[str], first_test_month: str, c: float = 1.0) -> pd.DataFrame:
    """Out-of-sample P(up tomorrow) for every row from ``first_test_month`` on."""
    month = panel["date"].dt.to_period("M")
    out = []
    for test_month in sorted(m for m in month.unique() if m >= pd.Period(first_test_month, "M")):
        test = panel[month == test_month]
        # A training row is usable only if its outcome (the next day's return)
        # was already known before the test month started.
        train = panel[panel["target_date"] < test_month.start_time]
        if len(train) < MIN_TRAIN_ROWS or train["y"].nunique() < 2:
            continue  # not enough history yet to fit anything
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        model.fit(train[features], train["y"])
        pred = test[["ticker", "date", "target_date", "fwd_ret", "y"]].copy()
        pred["p_up"] = model.predict_proba(test[features])[:, 1]
        pred["n_train"] = len(train)
        out.append(pred)
    if not out:
        raise ValueError(f"no month from {first_test_month} on has {MIN_TRAIN_ROWS}+ earlier rows to train on")
    return pd.concat(out, ignore_index=True)


def daily_rank_ic(df: pd.DataFrame, score_col: str, min_names: int) -> pd.Series:
    """Per-day Spearman correlation, across stocks, between a score and the
    next-day return (the "information coefficient"). It asks the question a
    long/short portfolio cares about: on a given day, did the higher-scored
    stocks do better than the lower-scored ones?"""
    ics = {}
    for date, g in df.groupby("date"):
        if len(g) >= min_names and g[score_col].nunique() > 1:
            ics[date] = spearmanr(g[score_col], g["fwd_ret"]).statistic
    return pd.Series(ics, dtype=float)


def ic_summary(ic: pd.Series) -> dict[str, float]:
    t = ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))) if len(ic) > 1 else np.nan
    return {"mean_ic": float(ic.mean()), "ic_tstat": float(t), "ic_days": int(len(ic))}


def direction_metrics(pred: pd.DataFrame, min_names: int) -> dict[str, float]:
    guess = (pred["p_up"] > 0.5).astype(int)
    up_share = float(pred["y"].mean())
    return {
        "n_predictions": int(len(pred)),
        "accuracy": float(accuracy_score(pred["y"], guess)),
        # what you would score by always guessing the more common outcome
        "majority_accuracy": max(up_share, 1 - up_share),
        "auc": float(roc_auc_score(pred["y"], pred["p_up"])),
        "mcc": float(matthews_corrcoef(pred["y"], guess)),
        **ic_summary(daily_rank_ic(pred, "p_up", min_names)),
    }
