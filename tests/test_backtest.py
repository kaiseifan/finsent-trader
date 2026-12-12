import numpy as np
import pandas as pd

from finsent.backtest import long_short_weights, performance, run_backtest
from finsent.predict import direction_metrics, walk_forward


def _day(date, p_up, fwd):
    tickers = [chr(ord("A") + i) for i in range(len(p_up))]
    return pd.DataFrame({"ticker": tickers, "date": pd.Timestamp(date), "p_up": p_up, "fwd_ret": fwd})


def test_weights_are_dollar_neutral():
    w = long_short_weights(_day("2015-01-05", np.linspace(0.1, 0.9, 10), np.zeros(10)), quantile=0.2, min_names=10)
    assert w.to_dict() == {"I": 0.25, "J": 0.25, "A": -0.25, "B": -0.25}
    assert long_short_weights(_day("2015-01-05", [0.4, 0.6], [0, 0]), 0.2, min_names=10).empty


def test_backtest_arithmetic_by_hand():
    d1, d2, d3 = pd.to_datetime(["2015-01-05", "2015-01-06", "2015-01-07"])
    pred = pd.concat(
        [
            # day 1: long D (+2%), short A (-1%)  -> 0.5*0.02 - 0.5*(-0.01) = +1.5%
            _day(d1, [0.1, 0.4, 0.6, 0.9], [-0.01, 0.0, 0.0, 0.02]),
            # day 2: ranking flips: long A (+1%), short D (+3%) -> 0.5*0.01 - 0.5*0.03 = -1.0%
            _day(d2, [0.9, 0.6, 0.4, 0.1], [0.01, 0.0, 0.0, 0.03]),
        ]
    )
    bt = run_backtest(pred, pd.DatetimeIndex([d1, d2, d3]), quantile=0.25, min_names=4, cost_bps=10)
    assert np.allclose(bt["gross"], [0.015, -0.010, 0.0])
    # open 1.0 of positions; flip both sides (2.0 traded); close everything (1.0)
    assert np.allclose(bt["turnover"], [1.0, 2.0, 1.0])
    assert np.allclose(bt["net"], bt["gross"] - bt["turnover"] * 0.001)


def test_performance_numbers():
    r = pd.Series([0.01, -0.01, 0.02, 0.0])
    p = performance(r, n_boot=200)
    assert np.isclose(p["ann_return"], 0.005 * 252)
    assert np.isclose(p["max_drawdown"], -0.01)
    assert np.isclose(p["hit_rate"], 2 / 3)  # the flat day does not count
    assert p["sharpe_lo"] < p["sharpe"] < p["sharpe_hi"]


def _planted_panel(leak: bool, seed=1, n_days=260, n_tickers=30):
    """A world where `signal` really does predict tomorrow (leak=True) or is pure noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-06-02", periods=n_days)
    rows = []
    for t in range(n_tickers):
        signal = rng.normal(size=n_days)
        fwd = 0.01 * rng.normal(size=n_days) + (0.004 * signal if leak else 0.0)
        rows.append(pd.DataFrame({"ticker": f"T{t:02d}", "date": days, "signal": signal, "fwd_ret": fwd}))
    panel = pd.concat(rows, ignore_index=True)
    panel["target_date"] = panel["date"] + pd.offsets.BDay(1)
    panel["y"] = (panel["fwd_ret"] > 0).astype(int)
    return panel


def test_pipeline_finds_a_planted_signal_and_nothing_in_noise():
    results = {}
    for leak in (True, False):
        panel = _planted_panel(leak)
        pred = walk_forward(panel, ["signal"], first_test_month="2015-01")
        assert pred["date"].min() >= pd.Timestamp("2015-01-01")
        dates = pd.DatetimeIndex(sorted(pred["date"].unique()))
        bt = run_backtest(pred, dates, quantile=0.2, min_names=10, cost_bps=0)
        results[leak] = (direction_metrics(pred, 10), performance(bt["gross"], n_boot=200))
    (m_real, p_real), (m_noise, _) = results[True], results[False]
    assert m_real["accuracy"] > 0.6 and m_real["mean_ic"] > 0.2 and p_real["sharpe"] > 5
    assert abs(m_noise["accuracy"] - 0.5) < 0.03 and abs(m_noise["mean_ic"]) < 0.03


def test_walk_forward_never_trains_on_the_test_month():
    panel = _planted_panel(leak=False)
    panel["row"] = np.arange(len(panel))
    seen = {}

    import finsent.predict as predict

    class Spy(predict.LogisticRegression):
        def fit(self, x, y, **kw):
            seen["last_train_size"] = len(x)
            return super().fit(x, y, **kw)

    original = predict.LogisticRegression
    predict.LogisticRegression = Spy
    try:
        pred = walk_forward(panel, ["signal"], first_test_month="2015-05")
    finally:
        predict.LogisticRegression = original
    last_month_start = pred["date"].max().to_period("M").start_time
    assert seen["last_train_size"] == int((panel["target_date"] < last_month_start).sum())
    assert (pred["n_train"] > 0).all()
