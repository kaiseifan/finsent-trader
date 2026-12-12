"""Stage 1: train the sentiment models and measure them on held-out tweets."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .config import Config
from .data import load_labelled_csv, load_stockemotions
from .models import build_model
from .models.common import bootstrap_ci, classification_metrics


def load_labelled(cfg: Config):
    if cfg.labelled_csv is not None:
        return load_labelled_csv(cfg.labelled_csv, seed=cfg.seed)
    return load_stockemotions(cfg.stockemotions_dir)


def run_sentiment(cfg: Config) -> pd.DataFrame:
    splits, labels = load_labelled(cfg)
    train, val, test = splits["train"], splits["val"], splits["test"]
    print(f"[sentiment] {len(train):,} train / {len(val):,} val / {len(test):,} test tweets, labels {labels}")

    rows = []
    for name in cfg.models:
        print(f"[sentiment] training {name}")
        t0 = time.time()
        model = build_model(name, cfg)
        history = model.fit(train, val, labels)
        train_seconds = time.time() - t0
        out_dir = cfg.model_dir(name)
        model.save(out_dir)

        # The validation set chose hyper-parameters / the stopping epoch, so
        # only the test numbers are an honest estimate of accuracy.
        metrics = {"model": name, "train_seconds": round(train_seconds, 1)}
        for split_name, split in (("val", val), ("test", test)):
            proba = model.predict_proba(split["text"])
            for key, value in classification_metrics(split["label"], proba).items():
                metrics[f"{split_name}_{key}"] = value
            if split_name == "test":
                correct = proba.argmax(axis=1) == split["label"].to_numpy()
                metrics["test_accuracy_lo"], metrics["test_accuracy_hi"] = bootstrap_ci(correct, cfg.n_bootstrap)
                pred = pd.DataFrame(proba, columns=[f"p_{label}" for label in labels])
                pred.insert(0, "label", split["label"].to_numpy())
                pred.to_csv(out_dir / "test_predictions.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps({**metrics, "history": history}, indent=2))
        if hasattr(model, "top_terms"):
            (out_dir / "top_terms.json").write_text(json.dumps(model.top_terms(), indent=2, ensure_ascii=False))
        print(
            f"[sentiment] {name}: test accuracy {metrics['test_accuracy']:.3f} "
            f"(95% CI {metrics['test_accuracy_lo']:.3f}-{metrics['test_accuracy_hi']:.3f}), "
            f"macro-F1 {metrics['test_macro_f1']:.3f}, AUC {metrics['test_auc']:.3f}, {train_seconds:.0f}s"
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def majority_baseline(cfg: Config) -> dict:
    """Accuracy of always answering with the most common training label."""
    splits, labels = load_labelled(cfg)
    majority = splits["train"]["label"].mode()[0]
    return {"label": labels[majority], "test_accuracy": float(np.mean(splits["test"]["label"] == majority))}
