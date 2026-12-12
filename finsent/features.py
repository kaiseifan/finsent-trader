"""Stage 3: turn scored tweets and prices into one table with a row per
(stock, trading day).

The one rule everything here is built around: a row for day d may only use
information that existed before the cutoff (15:30 New York time) on day d.
The position it informs is opened at that day's close and held for one day,
so the thing being predicted is the return from close d to close d+1.

    tweets up to 15:30 on d  ->  features  ->  trade at close d  ->  fwd_ret (d to d+1)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FEATURES = ["ret_1", "ret_5", "vol_20"]
VOLUME_FEATURES = ["log_n", "n_abn"]


def sentiment_features(model: str) -> list[str]:
    return [f"sent_{model}", f"sent5_{model}", f"chg_{model}", f"std_{model}", f"sentxn_{model}"]


def decision_days(created_at: pd.Series, trading_days: pd.DatetimeIndex, cutoff: str, tz: str) -> pd.Series:
    """Map each tweet timestamp (UTC) to the trading day it can first be used on.

    That is the first trading day whose cutoff is at or after the tweet. A
    tweet at 15:45 on Tuesday belongs to Wednesday; one posted on Saturday
    belongs to Monday; tweets after the last cutoff in the calendar get NaT.
    """
    hours, minutes = (int(x) for x in cutoff.split(":"))
    days = pd.DatetimeIndex(trading_days).as_unit("ns")
    cutoffs = (days + pd.Timedelta(hours=hours, minutes=minutes)).tz_localize(tz).tz_convert("UTC")
    stamps = pd.DatetimeIndex(created_at).tz_convert("UTC").as_unit("ns")
    pos = cutoffs.searchsorted(stamps, side="left")
    out = np.full(len(stamps), np.datetime64("NaT", "ns"))
    ok = pos < len(days)
    out[ok] = days.values[pos[ok]]
    return pd.Series(out, index=created_at.index)


def build_panel(scores: pd.DataFrame, prices: pd.DataFrame, models: list[str], cutoff: str, tz: str) -> pd.DataFrame:
    """One row per (ticker, date) on which the stock had at least one usable tweet."""
    # ---- 1. file every tweet under its decision day, per stock ---------------
    calendars = {tk: pd.DatetimeIndex(g["date"]) for tk, g in prices.groupby("ticker")}
    parts = []
    for tk, g in scores.groupby("ticker"):
        if tk in calendars:
            parts.append(g.assign(date=decision_days(g["created_at"], calendars[tk], cutoff, tz)))
    tweets = pd.concat(parts).dropna(subset=["date"])

    agg = {"n": ("tweet_id", "size")}
    for m in models:
        agg[f"sum_{m}"] = (f"sent_{m}", "sum")
        agg[f"std_{m}"] = (f"sent_{m}", "std")
    daily = tweets.groupby(["ticker", "date"]).agg(**agg).reset_index()

    # ---- 2. lay it on each stock's full trading calendar ---------------------
    # so that "the last 5 days" means 5 trading days, tweets or no tweets.
    panel = prices[["ticker", "date", "ret"]].merge(daily, on=["ticker", "date"], how="left")
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    panel["n"] = panel["n"].fillna(0.0)
    by = panel.groupby("ticker", sort=False)

    def past(col: str, window: int, how: str) -> pd.Series:
        """Rolling statistic over the `window` days BEFORE today (today excluded)."""
        return by[col].transform(lambda s: getattr(s.shift(1).rolling(window, min_periods=window), how)())

    def upto(col: str, window: int) -> pd.Series:
        """Rolling sum over the last `window` days INCLUDING today."""
        return by[col].transform(lambda s: s.rolling(window, min_periods=1).sum())

    # ---- 3. what we are predicting ------------------------------------------
    panel["fwd_ret"] = by["ret"].shift(-1)  # close d -> close d+1
    panel["target_date"] = by["date"].shift(-1)

    # ---- 4. price features: yesterday's close and earlier --------------------
    # Today's own return is not known at 15:30, so it is left out.
    panel["log_ret"] = np.log1p(panel["ret"])
    panel["ret_1"] = by["ret"].shift(1)
    panel["ret_5"] = past("log_ret", 5, "sum")
    panel["vol_20"] = past("ret", 20, "std")

    # ---- 5. tweet-volume features --------------------------------------------
    panel["log_n"] = np.log1p(panel["n"])
    panel["n_abn"] = panel["log_n"] - past("log_n", 20, "mean")  # busier than usual?

    # ---- 6. sentiment features, one set per model ----------------------------
    n5 = upto("n", 5)
    n_before = by["n"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
    for m in models:
        total = panel[f"sum_{m}"].fillna(0.0)
        panel[f"_tot_{m}"] = total
        panel[f"sent_{m}"] = panel[f"sum_{m}"] / panel["n"].where(panel["n"] > 0)  # today's mean sentiment
        panel[f"sent5_{m}"] = upto(f"_tot_{m}", 5) / n5.where(n5 > 0)  # pooled over last 5 days
        before = by[f"_tot_{m}"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum())
        baseline = (before / n_before.where(n_before > 0)).fillna(0.0)  # no recent tweets -> neutral
        panel[f"chg_{m}"] = panel[f"sent_{m}"] - baseline  # shift vs. the previous 5 days
        panel[f"std_{m}"] = panel[f"std_{m}"].fillna(0.0)  # disagreement among today's tweets
        panel[f"sentxn_{m}"] = panel[f"sent_{m}"] * panel["log_n"]  # sentiment weighted by attention

    # ---- 7. keep usable rows --------------------------------------------------
    features = PRICE_FEATURES + VOLUME_FEATURES + [f for m in models for f in sentiment_features(m)]
    keep = ["ticker", "date", "target_date", "n", "fwd_ret"] + features
    panel = panel.loc[panel["n"] > 0, keep].dropna().reset_index(drop=True)
    panel["n"] = panel["n"].astype(int)
    panel["y"] = (panel["fwd_ret"] > 0).astype(int)  # 1 = the stock went up the next day
    return panel
