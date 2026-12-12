"""Loading the two public datasets the project is built on.

* StockEmotions (github.com/adlnlp/StockEmotions): 10,000 StockTwits messages
  from 2020 that their authors tagged bullish or bearish. Trains the
  sentiment models.
* StockNet (github.com/yumoxu/stocknet-dataset): tweets about 88 US-listed
  stocks from 2014-01 to 2016-03, plus daily prices. The trading backtest
  runs on this.

Nothing in here makes modelling decisions; it only turns files into tidy
DataFrames.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .text import mentions_ticker, normalize

LABELS_BINARY = ["bearish", "bullish"]
LABELS_TERNARY = ["bearish", "neutral", "bullish"]


# --------------------------------------------------------------------------
# Labelled sentiment data
# --------------------------------------------------------------------------
def _finish_labelled(df: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["label_name"] = df["label_name"].astype(str).str.strip().str.lower()
    unknown = sorted(set(df["label_name"]) - set(labels))
    if unknown:
        raise ValueError(f"unexpected labels {unknown}; expected a subset of {labels}")
    df["label"] = df["label_name"].map({name: i for i, name in enumerate(labels)}).astype(int)
    df["text"] = df["raw_text"].map(normalize)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df[["raw_text", "text", "label", "label_name"]]


def load_stockemotions(root: str | Path) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return ``({"train", "val", "test"}, label_names)`` using the authors' own split."""
    root = Path(root)
    splits = {}
    for split in ("train", "val", "test"):
        raw = pd.read_csv(root / "tweet" / f"{split}_stockemo.csv")
        raw = raw.rename(columns={"original": "raw_text", "senti_label": "label_name"})
        splits[split] = _finish_labelled(raw, LABELS_BINARY)
    return splits, LABELS_BINARY


def load_labelled_csv(
    path: str | Path, text_col: str = "text", label_col: str = "label", seed: int = 13
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Bring-your-own data: a CSV with a text column and a label column whose
    values are ``bearish`` / ``bullish`` (optionally also ``neutral``).

    Split 80/10/10, stratified by label.
    """
    from sklearn.model_selection import train_test_split

    raw = pd.read_csv(path).rename(columns={text_col: "raw_text", label_col: "label_name"})
    raw = raw.dropna(subset=["raw_text", "label_name"])
    names = set(raw["label_name"].astype(str).str.strip().str.lower())
    labels = LABELS_TERNARY if "neutral" in names else LABELS_BINARY
    df = _finish_labelled(raw, labels)
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    splits = {"train": train, "val": val, "test": test}
    return {k: v.reset_index(drop=True) for k, v in splits.items()}, labels


# --------------------------------------------------------------------------
# StockNet
# --------------------------------------------------------------------------
def load_stocknet_tweets(root: str | Path, cache: str | Path | None = None) -> pd.DataFrame:
    """All English tweets that really mention their ticker, one row per (ticker, tweet).

    Columns: ticker, tweet_id, created_at (UTC timestamp), raw_text, text (normalised).
    """
    if cache is not None and Path(cache).exists():
        return pd.read_pickle(cache)

    root = Path(root) / "tweet" / "raw"
    if not root.exists():
        raise FileNotFoundError(f"{root} not found - run scripts/get_data.sh first")
    rows = []
    for ticker_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for day_file in sorted(ticker_dir.iterdir()):
            with open(day_file, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    tw = json.loads(line)
                    rows.append((ticker_dir.name, tw["id_str"], tw["created_at"], tw["text"], tw.get("lang")))
    df = pd.DataFrame(rows, columns=["ticker", "tweet_id", "created_at", "raw_text", "lang"])
    n_raw = len(df)

    df = df[df["lang"] == "en"].drop_duplicates(["ticker", "tweet_id"])
    df = df[[mentions_ticker(t, tk) for t, tk in zip(df["raw_text"], df["ticker"])]]
    df["created_at"] = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", utc=True)
    df["text"] = df["raw_text"].map(normalize)
    df = df[df["text"].str.len() > 0]
    df = df.drop(columns="lang").sort_values(["ticker", "created_at"]).reset_index(drop=True)
    print(f"[data] StockNet tweets: {n_raw:,} raw rows -> {len(df):,} English tweets with a real cashtag")

    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return df


def load_stocknet_prices(root: str | Path) -> pd.DataFrame:
    """Daily prices, one row per (ticker, date), sorted. ``ret`` is the
    close-to-close return on adjusted prices, i.e. what you earned on ``date``
    if you held the stock from the previous close."""
    root = Path(root) / "price" / "raw"
    if not root.exists():
        raise FileNotFoundError(f"{root} not found - run scripts/get_data.sh first")
    frames = []
    for csv in sorted(root.glob("*.csv")):
        px = pd.read_csv(csv, parse_dates=["Date"])
        px = px.rename(columns={"Date": "date", "Adj Close": "adj_close", "Close": "close", "Volume": "volume"})
        px = px[["date", "close", "adj_close", "volume"]].sort_values("date")
        px.insert(0, "ticker", csv.stem)
        # fill_method=None: a missing price makes the returns next to it missing
        # too, instead of silently turning into a two-day return.
        px["ret"] = px["adj_close"].pct_change(fill_method=None)
        frames.append(px.dropna(subset=["adj_close"]))
    return pd.concat(frames, ignore_index=True)
