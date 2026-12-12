"""Is a null backtest result real, or is the pipeline wired wrong?

Plants two fake "sentiment" signals into the real StockNet tweets and runs
them through the same features -> walk-forward -> backtest code:

  oracle  every tweet is scored with (a noisy copy of) the return its stock
          will have TOMORROW. The pipeline should find this easily.
  today   every tweet is scored with the stock's return TODAY, which says
          almost nothing about tomorrow. The pipeline should find nothing.

Run after the `score` stage:

    python scripts/plumbing_check.py [--stocknet-dir data/stocknet-dataset] [--artifacts-dir artifacts]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from finsent.backtest import performance, run_backtest
from finsent.config import Config
from finsent.data import load_stocknet_prices
from finsent.features import build_panel, decision_days
from finsent.predict import direction_metrics, walk_forward


def main() -> None:
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stocknet-dir", type=Path, default=cfg.stocknet_dir)
    ap.add_argument("--artifacts-dir", type=Path, default=cfg.artifacts_dir)
    args = ap.parse_args()

    scores = pd.read_pickle(args.artifacts_dir / "tweet_scores.pkl")[["ticker", "tweet_id", "created_at"]]
    prices = load_stocknet_prices(args.stocknet_dir).sort_values(["ticker", "date"])
    prices["tomorrow"] = prices.groupby("ticker")["ret"].shift(-1)

    # Look up, for every tweet, the day it counts towards and that day's returns.
    parts = []
    for ticker, g in scores.groupby("ticker"):
        calendar = pd.DatetimeIndex(prices.loc[prices["ticker"] == ticker, "date"])
        parts.append(g.assign(date=decision_days(g["created_at"], calendar, cfg.cutoff, cfg.timezone)))
    tweets = pd.concat(parts).merge(prices[["ticker", "date", "ret", "tomorrow"]], on=["ticker", "date"], how="left")

    rng = np.random.default_rng(0)
    for name, source in (("oracle", "tomorrow"), ("today", "ret")):
        tweets[f"sent_{name}"] = np.clip(tweets[source].fillna(0) * 30, -1, 1) + rng.normal(0, 0.3, len(tweets))

    fake = tweets.drop(columns=["date", "ret", "tomorrow"])
    panel = build_panel(fake, prices.drop(columns="tomorrow"), ["oracle", "today"], cfg.cutoff, cfg.timezone)
    for name in ("oracle", "today"):
        pred = walk_forward(panel, [f"sent_{name}"], cfg.first_test_month, cfg.direction_c)
        dates = pd.DatetimeIndex(sorted(pred["date"].unique()))
        bt = run_backtest(pred, dates, cfg.quantile, cfg.min_names, cost_bps=0)
        m = direction_metrics(pred, cfg.min_names)
        print(
            f"{name:<7} direction accuracy {m['accuracy']:.1%}   rank IC {m['mean_ic']:+.3f}   "
            f"Sharpe before costs {performance(bt['gross'], 200)['sharpe']:+.1f}"
        )


if __name__ == "__main__":
    main()
