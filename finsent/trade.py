"""Stages 3-5 glued together: features -> walk-forward predictions -> backtest."""
from __future__ import annotations

import pandas as pd

from .backtest import performance, run_backtest
from .config import Config
from .data import load_stocknet_prices
from .features import build_panel
from .predict import daily_rank_ic, direction_metrics, ic_summary, signal_feature_sets, walk_forward


def run_trade(cfg: Config) -> None:
    results = cfg.results_dir
    results.mkdir(parents=True, exist_ok=True)

    scores = pd.read_pickle(cfg.scores_path)
    models = [m for m in cfg.models if f"sent_{m}" in scores.columns]
    missing = sorted(set(cfg.models) - set(models))
    if missing:
        print(f"[trade] no tweet scores for {missing} - run `score --models {' '.join(missing)}` to include them")
    if not models:
        raise SystemExit("[trade] nothing to do: no scored models")

    prices = load_stocknet_prices(cfg.stocknet_dir)
    panel = build_panel(scores, prices, models, cfg.cutoff, cfg.timezone)
    panel.to_pickle(cfg.panel_path)
    print(
        f"[trade] panel: {len(panel):,} stock-days with tweets, {panel['ticker'].nunique()} stocks, "
        f"{panel['date'].min():%Y-%m-%d} to {panel['date'].max():%Y-%m-%d}, {panel['y'].mean():.1%} up-days"
    )

    # ---- does raw sentiment line up with next-day returns at all? ------------
    # No second-stage model here, so the whole sample can be used.
    ic_rows = []
    for m in models:
        for col, label in ((f"sent_{m}", "same-day mean"), (f"sent5_{m}", "5-day pooled")):
            ic_rows.append({"model": m, "sentiment": label, **ic_summary(daily_rank_ic(panel, col, cfg.min_names))})
    pd.DataFrame(ic_rows).to_csv(results / "raw_sentiment_ic.csv", index=False)

    # ---- walk-forward predictions and backtests ------------------------------
    test_start = pd.Period(cfg.first_test_month, "M").start_time
    market = prices[prices["ticker"].isin(panel["ticker"].unique())].sort_values(["ticker", "date"])
    market["fwd_ret"] = market.groupby("ticker")["ret"].shift(-1)
    market = market[(market["date"] >= test_start) & (market["date"] <= panel["date"].max())]
    dates = pd.DatetimeIndex(sorted(market["date"].unique()))

    daily = pd.DataFrame(index=dates)
    daily.index.name = "date"
    # Context only: owning every stock in equal amounts (long-only, so it
    # carries the market's ups and downs, unlike the long/short portfolios).
    daily["equal_weight_long_only"] = market.groupby("date")["fwd_ret"].mean().reindex(dates)

    direction_rows, backtest_rows, all_pred = [], [], []
    for signal, features in signal_feature_sets(models).items():
        pred = walk_forward(panel, features, cfg.first_test_month, cfg.direction_c)
        all_pred.append(pred.assign(signal=signal))
        direction_rows.append({"signal": signal, **direction_metrics(pred, cfg.min_names)})

        bt = run_backtest(pred, dates, cfg.quantile, cfg.min_names, cfg.cost_bps)
        daily[f"{signal}_gross"], daily[f"{signal}_net"] = bt["gross"], bt["net"]
        gross = performance(bt["gross"], cfg.n_bootstrap, cfg.seed)
        net = performance(bt["net"], cfg.n_bootstrap, cfg.seed)
        backtest_rows.append(
            {
                "signal": signal,
                **{f"gross_{k}": v for k, v in gross.items() if k != "n_days"},
                "net_ann_return": net["ann_return"],
                "net_sharpe": net["sharpe"],
                "net_max_drawdown": net["max_drawdown"],
                "avg_daily_turnover": float(bt["turnover"].mean()),
                "days_traded": int((bt["n_positions"] > 0).sum()),
                "n_days": gross["n_days"],
            }
        )
        print(
            f"[trade] {signal:<11} accuracy {direction_rows[-1]['accuracy']:.3f}  AUC {direction_rows[-1]['auc']:.3f}  "
            f"IC {direction_rows[-1]['mean_ic']:+.4f}  |  Sharpe gross {gross['sharpe']:+.2f} "
            f"[{gross['sharpe_lo']:+.2f}, {gross['sharpe_hi']:+.2f}]  net {net['sharpe']:+.2f}"
        )

    bench = performance(daily["equal_weight_long_only"], cfg.n_bootstrap, cfg.seed)
    backtest_rows.append({"signal": "equal_weight_long_only", **{f"gross_{k}": v for k, v in bench.items() if k != "n_days"}, "n_days": bench["n_days"]})

    pd.DataFrame(direction_rows).to_csv(results / "direction_metrics.csv", index=False)
    pd.DataFrame(backtest_rows).to_csv(results / "backtest_metrics.csv", index=False)
    daily.to_csv(results / "daily_returns.csv")
    pd.concat(all_pred, ignore_index=True).to_pickle(cfg.artifacts_dir / "predictions.pkl")
    print(f"[trade] out-of-sample period {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d} ({len(dates)} trading days)")
