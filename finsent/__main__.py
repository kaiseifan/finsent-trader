"""Command line:  python -m finsent <stage> [options]

Stages, in order:
    sentiment   train the sentiment models on labelled tweets and test them
    score       run the trained models over every StockNet tweet
    trade       daily features -> walk-forward direction model -> backtest
    report      figures and results/RESULTS.md
    all         everything above
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import ALL_MODELS, Config

STAGES = ("sentiment", "score", "trade", "report")


def parse_args(argv=None) -> tuple[str, Config]:
    d = Config()
    p = argparse.ArgumentParser(prog="python -m finsent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES + ("all",))
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(d.models), help="which sentiment models to use")
    p.add_argument("--stockemotions-dir", type=Path, default=d.stockemotions_dir)
    p.add_argument("--stocknet-dir", type=Path, default=d.stocknet_dir)
    p.add_argument("--labelled-csv", type=Path, default=None, help="train on your own CSV (columns: text,label) instead of StockEmotions")
    p.add_argument("--artifacts-dir", type=Path, default=d.artifacts_dir)
    p.add_argument("--results-dir", type=Path, default=d.results_dir)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    g = p.add_argument_group("BERT")
    g.add_argument("--bert-model", default=d.bert_model, help="hub id or local directory (default: %(default)s)")
    g.add_argument("--bert-epochs", type=int, default=d.bert_epochs)
    g.add_argument("--bert-batch-size", type=int, default=d.bert_batch_size)
    g.add_argument("--bert-lr", type=float, default=d.bert_lr)
    g.add_argument("--bert-amp", choices=("auto", "on", "off"), default=d.bert_amp)
    g = p.add_argument_group("trading")
    g.add_argument("--cutoff", default=d.cutoff, help="New York time after which a tweet counts for the next day (default: %(default)s)")
    g.add_argument("--first-test-month", default=d.first_test_month)
    g.add_argument("--quantile", type=float, default=d.quantile, help="fraction of stocks held long, and short (default: %(default)s)")
    g.add_argument("--min-names", type=int, default=d.min_names)
    g.add_argument("--cost-bps", type=float, default=d.cost_bps, help="one-way trading cost in basis points (default: %(default)s)")
    a = p.parse_args(argv)

    cfg = Config(
        stockemotions_dir=a.stockemotions_dir,
        stocknet_dir=a.stocknet_dir,
        labelled_csv=a.labelled_csv,
        artifacts_dir=a.artifacts_dir,
        results_dir=a.results_dir,
        models=tuple(a.models),
        seed=a.seed,
        device=a.device,
        bert_model=a.bert_model,
        bert_epochs=a.bert_epochs,
        bert_batch_size=a.bert_batch_size,
        bert_lr=a.bert_lr,
        bert_amp=a.bert_amp,
        cutoff=a.cutoff,
        first_test_month=a.first_test_month,
        quantile=a.quantile,
        min_names=a.min_names,
        cost_bps=a.cost_bps,
    )
    return a.stage, cfg


def main(argv=None) -> None:
    stage, cfg = parse_args(argv)
    for s in STAGES if stage == "all" else (stage,):
        # Imported lazily so that `report` does not need torch, etc.
        if s == "sentiment":
            from .sentiment import run_sentiment

            run_sentiment(cfg)
        elif s == "score":
            from .score import run_score

            run_score(cfg)
        elif s == "trade":
            from .trade import run_trade

            run_trade(cfg)
        elif s == "report":
            from .report import run_report

            run_report(cfg)


if __name__ == "__main__":
    main()
