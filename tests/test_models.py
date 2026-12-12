"""The logistic-regression model end to end on a toy three-class dataset
(bearish / neutral / bullish), read through the bring-your-own-CSV loader."""
import numpy as np
import pandas as pd

from finsent.data import load_labelled_csv
from finsent.models.common import classification_metrics, sentiment_score
from finsent.models.logreg import LogRegSentiment


def test_three_class_csv_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    words = {
        "bullish": ["buying", "calls", "breakout", "moon", "strong"],
        "bearish": ["selling", "puts", "breakdown", "crash", "weak"],
        "neutral": ["earnings", "report", "tuesday", "conference", "filing"],
    }
    rows = [(f"$AAPL {' '.join(rng.choice(vocab, 3))} today", label) for label, vocab in words.items() for _ in range(80)]
    csv = tmp_path / "tweets.csv"
    pd.DataFrame(rows, columns=["text", "label"]).to_csv(csv, index=False)

    splits, labels = load_labelled_csv(csv)
    assert labels == ["bearish", "neutral", "bullish"]
    assert [len(splits[k]) for k in ("train", "val", "test")] == [192, 24, 24]
    assert splits["train"]["text"].str.startswith("$ticker").all()

    model = LogRegSentiment()
    model.fit(splits["train"], splits["val"], labels)
    model.save(tmp_path / "m")
    proba = LogRegSentiment.load(tmp_path / "m").predict_proba(splits["test"]["text"])
    assert proba.shape == (24, 3) and np.allclose(proba.sum(axis=1), 1)
    assert classification_metrics(splits["test"]["label"], proba)["accuracy"] > 0.9

    # the score is P(bullish) - P(bearish): positive, about zero, negative
    score = pd.Series(sentiment_score(proba, labels)).groupby(splits["test"]["label_name"].to_numpy()).mean()
    assert score["bullish"] > 0.3 and score["bearish"] < -0.3 and abs(score["neutral"]) < 0.2
