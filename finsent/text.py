"""Tweet cleaning shared by all three sentiment models.

Every model sees the same normalised string, so differences in their scores
come from the models and not from the preprocessing.
"""
from __future__ import annotations

import html
import re

import emoji

URL_RE = re.compile(r"https?://\S+|www\.\S+")
USER_RE = re.compile(r"@\w+")
# $AAPL, $BRK.B, $RDS-B ... but not $1000 and not the middle of "WE$T".
CASHTAG_RE = re.compile(r"(?<![A-Za-z0-9])\$[A-Za-z]{1,6}(?:[.\-][A-Za-z]{1,2})?(?![A-Za-z0-9])")
RETWEET_RE = re.compile(r"^\s*RT\b[\s:]*", flags=re.IGNORECASE)
REPEAT_RE = re.compile(r"([^\d\s])\1{2,}")  # never digits: $1000 must stay $1000
INVISIBLE_RE = re.compile("[​-‍️]")  # zero-width joiners left over from emoji
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})  # curly -> straight
SPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Clean one tweet.

    * URLs, @mentions and cashtags become the placeholders ``url``, ``user`` and
      ``$ticker``. Masking the ticker matters: the labelled data is 43% $TSLA,
      and a model that learns "TSLA means bullish" is useless on other stocks.
    * Emoji are spelled out (a rocket becomes the word "rocket"), because they
      carry a lot of the sentiment on StockTwits and BERT's vocabulary has no
      emoji in it.
    * "soooo" is squeezed to "soo" so that elongated words share a spelling.
    """
    text = html.unescape(str(text)).translate(QUOTES)
    text = RETWEET_RE.sub("", text)
    text = URL_RE.sub(" url ", text)
    text = USER_RE.sub(" user ", text)
    text = CASHTAG_RE.sub(" $ticker ", text)
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = INVISIBLE_RE.sub("", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    return SPACE_RE.sub(" ", text).strip()


# Words (with apostrophes), the ticker placeholder, numbers, and the few
# punctuation marks that carry sentiment in market chatter.
TOKEN_RE = re.compile(r"\$ticker|[a-z]+(?:'[a-z]+)?|\d+(?:[.,]\d+)*|[!?$%+\-]")


def tokenize(normalized: str) -> list[str]:
    """Word-level tokens for the logistic-regression and LSTM models.

    Every number collapses to the single token ``0``: "up 3%" and "up 7%"
    should look alike, and thousands of distinct price levels would only
    bloat the vocabulary.
    """
    tokens = TOKEN_RE.findall(normalized.lower())
    return ["0" if tok[0].isdigit() else tok for tok in tokens]


def mentions_ticker(text: str, ticker: str) -> bool:
    """True if ``text`` contains ``$TICKER`` as a real cashtag.

    StockNet files a tweet under a ticker whenever "$T" or "$D" appears
    anywhere, which sweeps in junk like "WE$T" and "L$D".
    """
    core = re.escape(ticker).replace(r"\-", r"[.\-_]?")
    return re.search(rf"(?<![A-Za-z0-9])\${core}(?![A-Za-z0-9])", html.unescape(text), flags=re.IGNORECASE) is not None
