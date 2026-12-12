"""Stage 6: collect every number the earlier stages wrote into results/RESULTS.md
and three figures. Nothing is computed here that is not already on disk."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import ALL_MODELS, Config  # noqa: E402

NAMES = {
    "logreg": "Logistic regression",
    "lstm": "LSTM",
    "bert": "BERT",
    "combined": "All sentiment + price",
    "price_only": "Price only (no tweets)",
    "equal_weight_long_only": "Own every stock (long-only)",
}
# One fixed colour per signal, the same in every figure. The price-only
# baseline is context rather than a contender, so it is drawn in grey.
COLORS = {"logreg": "#257de0", "lstm": "#f47230", "bert": "#00b894", "combined": "#f2a600", "price_only": "#8c8c8c"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 170,
            "savefig.bbox": "tight",
        }
    )


def _title(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="semibold", pad=24)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2, va="bottom")


def _interval_plot(ax, labels, mid, lo, hi, colors, fmt) -> None:
    """A dot for each estimate with a line for its 95% interval."""
    y = np.arange(len(labels))[::-1]
    for yi, m, low, high, c in zip(y, mid, lo, hi, colors):
        ax.plot([low, high], [yi, yi], color=c, linewidth=2, solid_capstyle="round", alpha=0.45)
        ax.plot([m], [yi], "o", color=c, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(fmt(m, low, high), (high, yi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9.5)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_sentiment_metrics(cfg: Config) -> pd.DataFrame:
    rows = []
    for name in ALL_MODELS:
        path = cfg.model_dir(name) / "metrics.json"
        if path.exists():
            m = json.loads(path.read_text())
            m.pop("history", None)
            rows.append(m)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_sentiment(sent: pd.DataFrame, baseline: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 1.3 + 0.55 * len(sent)))
    _interval_plot(
        ax,
        [NAMES[m] for m in sent["model"]],
        sent["test_accuracy"],
        sent["test_accuracy_lo"],
        sent["test_accuracy_hi"],
        [COLORS[m] for m in sent["model"]],
        lambda m, lo, hi: f"{m:.1%}",
    )
    b = baseline["test_accuracy"]
    ax.axvline(b, color=AXIS, linewidth=1)
    ax.annotate(f"always \"{baseline['label']}\": {b:.1%}", (b, len(sent) - 0.45), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK_2, va="top")
    ax.set_xlim(min(0.5, b - 0.02), max(0.9, sent["test_accuracy_hi"].max() + 0.05))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _title(ax, "Sentiment classification accuracy on held-out tweets", f"Test set of {baseline['n_test']:,} labelled tweets; lines show 95% bootstrap intervals")
    fig.savefig(path)
    plt.close(fig)


def fig_equity(daily: pd.DataFrame, signals: list[str], cost_bps: float, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, kind, label in zip(axes, ("gross", "net"), ("Before trading costs", f"After costs of {cost_bps:g} bps per trade")):
        ends = []
        for s in signals:
            wealth = (1 + daily[f"{s}_{kind}"]).cumprod()
            ax.plot(wealth.index, wealth, color=COLORS[s], linewidth=1.3 if s == "price_only" else 2, label=NAMES[s], solid_joinstyle="round")
            ends.append((wealth.iloc[-1], s))
        ax.axhline(1.0, color=AXIS, linewidth=1)
        # End labels, spread apart where lines finish close together, each
        # tied back to its line by a thin leader.
        ends.sort()
        lo, hi = ax.get_ylim()
        gap, placed = (hi - lo) * 0.065, []
        for value, s in ends:
            placed.append(max(value, placed[-1] + gap) if placed else value)
        x_end = daily.index[-1]
        for (value, s), y_text in zip(ends, placed):
            ax.annotate(
                f"{NAMES[s].split(' (')[0]}  {value - 1:+.0%}",
                (x_end, value),
                xytext=(14, (y_text - value) / (hi - lo) * ax.bbox.height * 72 / fig.dpi),
                textcoords="offset points",
                fontsize=8.5,
                va="center",
                arrowprops={"arrowstyle": "-", "color": COLORS[s], "linewidth": 0.8, "shrinkA": 0, "shrinkB": 2},
            )
        ax.set_title(label, loc="left", fontsize=10.5, color=INK, pad=8)
        ax.yaxis.set_major_formatter(lambda v, _: f"${v:.2f}")
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    # One legend for both panels, above them so it never sits on the data.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 1.0), frameon=False, fontsize=9.5, ncols=len(labels), handlelength=1.6, columnspacing=1.8)
    fig.suptitle("Growth of $1 in each long/short portfolio, out of sample", x=0.06, ha="left", fontsize=12, fontweight="semibold", y=1.07)
    fig.subplots_adjust(wspace=0.42, top=0.84)
    fig.savefig(path)
    plt.close(fig)


def fig_sharpe(bt: pd.DataFrame, n_days: int, path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 1.3 + 0.55 * len(bt)))
    _interval_plot(
        ax,
        [NAMES[s] for s in bt["signal"]],
        bt["gross_sharpe"],
        bt["gross_sharpe_lo"],
        bt["gross_sharpe_hi"],
        [COLORS[s] for s in bt["signal"]],
        lambda m, lo, hi: f"{m:+.2f}",
    )
    ax.axvline(0, color=AXIS, linewidth=1)
    pad = 0.12 * (bt["gross_sharpe_hi"].max() - bt["gross_sharpe_lo"].min())
    ax.set_xlim(bt["gross_sharpe_lo"].min() - pad, bt["gross_sharpe_hi"].max() + 4 * pad)
    ax.set_xlabel("Annualised Sharpe ratio before costs")
    _title(ax, "How sure can we be about each strategy's Sharpe ratio?", f"Lines are 95% bootstrap intervals over {n_days} out-of-sample days. Crossing 0: could be luck.")
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------
def md_table(df: pd.DataFrame, formats: dict[str, str]) -> str:
    def cell(col, v):
        if isinstance(v, float) and np.isnan(v):
            return ""
        fmt = formats.get(col)
        return fmt.format(v) if fmt else str(v)

    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join(" --- " if df[c].dtype == object or str(df[c].dtype).startswith("str") else " ---: " for c in df.columns) + "|"
    body = ["| " + " | ".join(cell(c, v) for c, v in row.items()) + " |" for _, row in df.iterrows()]
    return "\n".join([head, rule, *body])


def run_report(cfg: Config) -> None:
    from .sentiment import load_labelled, majority_baseline

    _style()
    res = cfg.results_dir
    res.mkdir(parents=True, exist_ok=True)
    out = ["# Results", "", "Generated by `python -m finsent report`. Every number comes from the files next to this one.", ""]

    # ---- 1. sentiment models -------------------------------------------------
    sent = load_sentiment_metrics(cfg)
    if len(sent):
        baseline = majority_baseline(cfg)
        baseline["n_test"] = len(load_labelled(cfg)[0]["test"])
        sent.to_csv(res / "sentiment_metrics.csv", index=False)
        fig_sentiment(sent, baseline, res / "sentiment_accuracy.png")
        t = pd.DataFrame(
            {
                "Model": sent["model"].map(NAMES),
                "Accuracy": sent["test_accuracy"],
                "95% interval": [f"{lo:.1%} to {hi:.1%}" for lo, hi in zip(sent["test_accuracy_lo"], sent["test_accuracy_hi"])],
                "Macro-F1": sent["test_macro_f1"],
                "AUC": sent["test_auc"],
                "MCC": sent["test_mcc"],
                "Training time": [f"{s:,.0f} s" for s in sent["train_seconds"]],
            }
        )
        out += [
            "## 1. Can the models read sentiment?",
            "",
            f"Held-out test tweets: {baseline['n_test']:,}. Always answering \"{baseline['label']}\" scores {baseline['test_accuracy']:.1%}.",
            "",
            md_table(t, {"Accuracy": "{:.1%}", "Macro-F1": "{:.3f}", "AUC": "{:.3f}", "MCC": "{:.3f}"}),
            "",
            "![Sentiment accuracy](sentiment_accuracy.png)",
            "",
        ]

    # ---- 2. does sentiment line up with returns? ------------------------------
    if (res / "raw_sentiment_ic.csv").exists():
        ic = pd.read_csv(res / "raw_sentiment_ic.csv")
        t = pd.DataFrame({"Model": ic["model"].map(NAMES), "Sentiment measure": ic["sentiment"], "Mean daily rank IC": ic["mean_ic"], "t-statistic": ic["ic_tstat"], "Days": ic["ic_days"]})
        out += [
            "## 2. Does a stock's tweet sentiment line up with its next-day return?",
            "",
            "Rank IC: each day, the Spearman correlation across stocks between sentiment and the next day's return, "
            "then averaged over days. No second-stage model, whole sample. A |t| below about 2 means the average is "
            "not distinguishable from zero.",
            "",
            md_table(t, {"Mean daily rank IC": "{:+.4f}", "t-statistic": "{:+.2f}"}),
            "",
        ]

    # ---- 3. direction model ----------------------------------------------------
    if (res / "direction_metrics.csv").exists():
        dm = pd.read_csv(res / "direction_metrics.csv")
        se = np.sqrt(0.25 / dm["n_predictions"].iloc[0])
        t = pd.DataFrame(
            {"Signal": dm["signal"].map(NAMES), "Accuracy": dm["accuracy"], "AUC": dm["auc"], "MCC": dm["mcc"], "Mean daily rank IC": dm["mean_ic"], "IC t-statistic": dm["ic_tstat"]}
        )
        out += [
            "## 3. Predicting next-day direction (walk-forward, out of sample)",
            "",
            f"{dm['n_predictions'].iloc[0]:,} stock-day predictions. Always guessing the more common direction scores "
            f"{dm['majority_accuracy'].iloc[0]:.1%}. With this many predictions, pure coin-flipping lands within about "
            f"±{1.96 * se:.1%} of 50% (and that band is optimistic, because stocks move together on the same day).",
            "",
            md_table(t, {"Accuracy": "{:.1%}", "AUC": "{:.3f}", "MCC": "{:+.3f}", "Mean daily rank IC": "{:+.4f}", "IC t-statistic": "{:+.2f}"}),
            "",
        ]

    # ---- 4. backtest -----------------------------------------------------------
    if (res / "backtest_metrics.csv").exists():
        bt_all = pd.read_csv(res / "backtest_metrics.csv")
        daily = pd.read_csv(res / "daily_returns.csv", parse_dates=["date"], index_col="date")
        bt = bt_all[bt_all["signal"] != "equal_weight_long_only"].reset_index(drop=True)
        fig_equity(daily, bt["signal"].tolist(), cfg.cost_bps, res / "backtest_equity.png")
        fig_sharpe(bt, int(bt["n_days"].iloc[0]), res / "backtest_sharpe.png")
        t = pd.DataFrame(
            {
                "Signal": bt_all["signal"].map(NAMES),
                "Return / yr": bt_all["gross_ann_return"],
                "Volatility / yr": bt_all["gross_ann_vol"],
                "Sharpe": bt_all["gross_sharpe"],
                "Sharpe 95% interval": [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(bt_all["gross_sharpe_lo"], bt_all["gross_sharpe_hi"])],
                "Worst drawdown": bt_all["gross_max_drawdown"],
                "Daily turnover": bt_all["avg_daily_turnover"],
                "Return / yr after costs": bt_all["net_ann_return"],
                "Sharpe after costs": bt_all["net_sharpe"],
            }
        )
        pct = "{:+.1%}"
        out += [
            "## 4. Long/short backtest",
            "",
            f"{daily.index.min():%Y-%m-%d} to {daily.index.max():%Y-%m-%d}, {len(daily)} trading days. Each day: long the "
            f"top {cfg.quantile:.0%} of predictions, short the bottom {cfg.quantile:.0%}, half the capital on each side, held one day. "
            f"Costs: {cfg.cost_bps:g} basis points per unit traded. The last row is context, not a competitor.",
            "",
            md_table(
                t,
                {"Return / yr": pct, "Volatility / yr": "{:.1%}", "Sharpe": "{:+.2f}", "Worst drawdown": "{:.1%}", "Daily turnover": "{:.0%}", "Return / yr after costs": pct, "Sharpe after costs": "{:+.2f}"},
            ),
            "",
            "![Sharpe intervals](backtest_sharpe.png)",
            "",
            "![Equity curves](backtest_equity.png)",
            "",
        ]

    (res / "RESULTS.md").write_text("\n".join(out))
    print(f"[report] wrote {res / 'RESULTS.md'} and figures")
