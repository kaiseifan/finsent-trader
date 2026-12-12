"""Stage 5: turn predictions into a portfolio and see what it would have earned.

Strategy (deliberately the simplest thing that uses the predictions): each day,
rank the stocks that have a prediction, buy the top `quantile` of them and
short the bottom `quantile`, equal weights, half the capital on each side.
Hold for one day, then repeat. Being long and short in equal amounts means
the result does not depend on whether the market as a whole went up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def long_short_weights(day: pd.DataFrame, quantile: float, min_names: int) -> pd.Series:
    """Portfolio weights for one day: +0.5 spread over the longs, -0.5 over the shorts."""
    if len(day) < min_names:
        return pd.Series(dtype=float)
    k = min(max(1, int(round(quantile * len(day)))), len(day) // 2)  # longs and shorts never overlap
    ranked = day.sort_values(["p_up", "ticker"])  # ticker breaks ties reproducibly
    shorts, longs = ranked["ticker"].iloc[:k], ranked["ticker"].iloc[-k:]
    return pd.concat([pd.Series(0.5 / k, index=longs.to_numpy()), pd.Series(-0.5 / k, index=shorts.to_numpy())])


def run_backtest(pred: pd.DataFrame, dates: pd.DatetimeIndex, quantile: float, min_names: int, cost_bps: float) -> pd.DataFrame:
    """Daily results, indexed by the day the position is opened (at the close).

    gross     return earned from that close to the next
    turnover  how much of the portfolio was traded to get into the position
    net       gross minus trading costs (cost_bps per unit traded)
    """
    by_date = dict(tuple(pred.groupby("date")))
    rows, prev = [], pd.Series(dtype=float)
    for date in dates:
        day = by_date.get(date)
        w = long_short_weights(day, quantile, min_names) if day is not None else pd.Series(dtype=float)
        gross = float((w * day.set_index("ticker")["fwd_ret"].reindex(w.index)).sum()) if len(w) else 0.0
        # Yesterday's position is closed and today's opened; names held in
        # both only trade the difference. (Ignores intraday weight drift.)
        turnover = float(w.sub(prev, fill_value=0.0).abs().sum())
        rows.append({"date": date, "gross": gross, "turnover": turnover, "n_positions": len(w)})
        prev = w
    out = pd.DataFrame(rows).set_index("date")
    out["net"] = out["gross"] - out["turnover"] * cost_bps / 1e4
    return out


def sharpe(returns: np.ndarray) -> float:
    sd = returns.std(ddof=1)
    return float(returns.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def performance(returns: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Annualised return / volatility / Sharpe, worst drawdown, share of winning days.

    The Sharpe interval comes from resampling days with replacement. It
    answers "how different could this number have been with another draw of
    days like these?" and is the honest way to read a short backtest.
    """
    r = returns.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.array([sharpe(r[rng.integers(0, len(r), len(r))]) for _ in range(n_boot)])
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    wealth = np.cumprod(1 + r)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1
    active = r[r != 0]
    return {
        "ann_return": float(r.mean() * TRADING_DAYS),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "sharpe_lo": float(lo),
        "sharpe_hi": float(hi),
        "max_drawdown": float(drawdown.min()),
        "hit_rate": float((active > 0).mean()) if len(active) else float("nan"),
        "n_days": int(len(r)),
    }
