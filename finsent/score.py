"""Stage 2: run the trained sentiment models over every StockNet tweet.

Output: one row per (ticker, tweet) with a column ``sent_<model>`` in [-1, 1],
where -1 is confidently bearish and +1 confidently bullish.
"""
from __future__ import annotations

import time

import pandas as pd

from .config import Config
from .data import load_stocknet_tweets
from .models import load_model
from .models.common import sentiment_score


def run_score(cfg: Config) -> pd.DataFrame:
    tweets = load_stocknet_tweets(cfg.stocknet_dir, cache=cfg.tweets_cache)
    scores = tweets[["ticker", "tweet_id", "created_at"]].copy()

    # Models can be scored in separate runs (BERT is slow on a CPU); keep the
    # columns that are already there as long as they describe the same tweets.
    if cfg.scores_path.exists():
        old = pd.read_pickle(cfg.scores_path)
        if len(old) == len(scores) and (old["tweet_id"].to_numpy() == scores["tweet_id"].to_numpy()).all():
            for col in old.columns:
                if col.startswith("sent_"):
                    scores[col] = old[col].to_numpy()

    # Retweets and copy-pasted headlines repeat a lot: score each distinct text once.
    unique_texts = tweets["text"].drop_duplicates().tolist()
    print(f"[score] {len(tweets):,} tweets, {len(unique_texts):,} distinct texts")
    for name in cfg.models:
        t0 = time.time()
        model = load_model(name, cfg.model_dir(name), cfg.device)
        by_text = dict(zip(unique_texts, sentiment_score(model.predict_proba(unique_texts), model.labels)))
        scores[f"sent_{name}"] = tweets["text"].map(by_text).to_numpy()
        s = scores[f"sent_{name}"]
        print(f"[score] {name}: mean {s.mean():+.3f}, {(s > 0).mean():.0%} lean bullish, {time.time() - t0:.0f}s")

    cfg.scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_pickle(cfg.scores_path)
    return scores
