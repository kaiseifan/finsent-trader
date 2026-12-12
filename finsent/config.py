"""Every knob in one place. The command line (finsent/__main__.py) can
override any of these; the defaults are the settings behind the numbers in
the README."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ALL_MODELS = ("logreg", "lstm", "bert")


@dataclass
class Config:
    # ---- where things live -------------------------------------------------
    stockemotions_dir: Path = Path("data/stockemotions")
    stocknet_dir: Path = Path("data/stocknet-dataset")
    labelled_csv: Path | None = None  # your own text,label CSV instead of StockEmotions
    artifacts_dir: Path = Path("artifacts")  # trained models and cached intermediate tables
    results_dir: Path = Path("results")  # metrics, figures, RESULTS.md

    models: tuple[str, ...] = ALL_MODELS
    seed: int = 13
    device: str | None = None  # None = pick cuda, then mps, then cpu

    # ---- stage 1: sentiment models -----------------------------------------
    # logistic regression: inverse regularisation strengths tried on the validation set
    logreg_c_grid: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0)
    # LSTM
    lstm_emb_dim: int = 128
    lstm_hidden: int = 128
    lstm_dropout: float = 0.5
    lstm_lr: float = 1e-3
    lstm_batch_size: int = 64
    lstm_max_epochs: int = 20
    lstm_patience: int = 3
    lstm_min_freq: int = 2
    # BERT
    bert_model: str = "bert-base-uncased"  # any hub id or a local directory
    bert_lr: float = 2e-5
    bert_epochs: int = 3
    bert_batch_size: int = 32
    bert_amp: str = "auto"  # auto | on | off  (mixed precision)
    max_len: int = 64  # tokens per tweet, LSTM and BERT

    # ---- stage 3: from tweets to daily features ----------------------------
    # A tweet counts towards day d if it was posted before this New York time
    # on day d (and after the same time on the previous trading day). The
    # market closes at 16:00, so 15:30 leaves half an hour to act on it.
    cutoff: str = "15:30"
    timezone: str = "America/New_York"

    # ---- stage 4: walk-forward direction model -----------------------------
    first_test_month: str = "2015-01"  # everything before this is training-only
    direction_c: float = 1.0  # fixed in advance, never tuned on test data

    # ---- stage 5: backtest ---------------------------------------------------
    quantile: float = 0.2  # long the top 20% of that day's predictions, short the bottom 20%
    min_names: int = 10  # stay flat on days with fewer scored stocks than this
    cost_bps: float = 5.0  # charged per unit of portfolio traded (one way)
    n_bootstrap: int = 2000

    # ---- derived paths -------------------------------------------------------
    def model_dir(self, name: str) -> Path:
        return Path(self.artifacts_dir) / "models" / name

    @property
    def tweets_cache(self) -> Path:
        return Path(self.artifacts_dir) / "stocknet_tweets.pkl"

    @property
    def scores_path(self) -> Path:
        return Path(self.artifacts_dir) / "tweet_scores.pkl"

    @property
    def panel_path(self) -> Path:
        return Path(self.artifacts_dir) / "panel.pkl"
