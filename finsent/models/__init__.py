"""The three sentiment models behind one small interface.

Every model has

    fit(train_df, val_df, labels) -> history   (DataFrames with `text` and `label`)
    predict_proba(texts)          -> array [n_texts, n_labels]
    save(directory) / load(directory)

so the rest of the pipeline never needs to know which one it is talking to.
torch and transformers are imported only when the LSTM or BERT is requested.
"""
from __future__ import annotations

from pathlib import Path

from ..config import Config


def build_model(name: str, cfg: Config):
    if name == "logreg":
        from .logreg import LogRegSentiment

        return LogRegSentiment(c_grid=cfg.logreg_c_grid, seed=cfg.seed)
    if name == "lstm":
        from .lstm import LSTMSentiment

        return LSTMSentiment(
            emb_dim=cfg.lstm_emb_dim,
            hidden=cfg.lstm_hidden,
            dropout=cfg.lstm_dropout,
            lr=cfg.lstm_lr,
            batch_size=cfg.lstm_batch_size,
            max_epochs=cfg.lstm_max_epochs,
            patience=cfg.lstm_patience,
            min_freq=cfg.lstm_min_freq,
            max_len=cfg.max_len,
            seed=cfg.seed,
            device=cfg.device,
        )
    if name == "bert":
        from .bert import BertSentiment

        return BertSentiment(
            model_name=cfg.bert_model,
            lr=cfg.bert_lr,
            epochs=cfg.bert_epochs,
            batch_size=cfg.bert_batch_size,
            max_len=cfg.max_len,
            amp=cfg.bert_amp,
            seed=cfg.seed,
            device=cfg.device,
        )
    raise ValueError(f"unknown model {name!r}; choose from logreg, lstm, bert")


def load_model(name: str, directory: str | Path, device: str | None = None):
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"no trained {name} model in {directory} - run the `sentiment` stage first")
    if name == "logreg":
        from .logreg import LogRegSentiment

        return LogRegSentiment.load(directory)
    if name == "lstm":
        from .lstm import LSTMSentiment

        return LSTMSentiment.load(directory, device=device)
    if name == "bert":
        from .bert import BertSentiment

        return BertSentiment.load(directory, device=device)
    raise ValueError(f"unknown model {name!r}")
