"""Model 1: TF-IDF features + logistic regression.

The classical baseline. It has no notion of word order beyond two-word
phrases, trains in seconds, and you can read its coefficients.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion

from ..text import tokenize


class LogRegSentiment:
    name = "logreg"

    def __init__(self, c_grid=(0.3, 1.0, 3.0, 10.0), seed: int = 13):
        self.c_grid = tuple(c_grid)
        self.seed = seed
        self.labels: list[str] = []
        self.features = None
        self.clf = None

    @staticmethod
    def _make_features() -> FeatureUnion:
        # Two views of the same tweet:
        #  - words and two-word phrases ("not good", "going up")
        #  - character n-grams inside words, which catch misspellings and
        #    slang the word view has never seen ("bullish" ~ "bullsh")
        words = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        chars = TfidfVectorizer(analyzer="char_wb", lowercase=True, ngram_range=(2, 5), min_df=3, sublinear_tf=True)
        return FeatureUnion([("words", words), ("chars", chars)])

    def fit(self, train, val, labels: list[str]) -> list[dict]:
        self.labels = list(labels)
        self.features = self._make_features()
        x_train = self.features.fit_transform(train["text"])
        x_val = self.features.transform(val["text"])

        # Pick the regularisation strength on the validation set.
        history, best = [], None
        for c in self.c_grid:
            clf = LogisticRegression(C=c, max_iter=3000, random_state=self.seed).fit(x_train, train["label"])
            f1 = f1_score(val["label"], clf.predict(x_val), average="macro")
            history.append({"C": c, "val_macro_f1": float(f1)})
            print(f"  [logreg] C={c:<5} val macro-F1 {f1:.4f}")
            if best is None or f1 > best[0]:
                best = (f1, clf)
        self.clf = best[1]
        return history

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.features.transform(list(texts)))

    def top_terms(self, k: int = 15) -> dict[str, list[str]]:
        """The most bearish / most bullish features (binary models only)."""
        if len(self.labels) != 2:
            return {}
        names = np.asarray(self.features.get_feature_names_out())
        order = np.argsort(self.clf.coef_[0])
        return {self.labels[0]: names[order[:k]].tolist(), self.labels[1]: names[order[::-1][:k]].tolist()}

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"features": self.features, "clf": self.clf, "labels": self.labels}, directory / "model.joblib")

    @classmethod
    def load(cls, directory: str | Path) -> "LogRegSentiment":
        blob = joblib.load(Path(directory) / "model.joblib")
        model = cls()
        model.features, model.clf, model.labels = blob["features"], blob["clf"], blob["labels"]
        return model
