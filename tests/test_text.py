from finsent.text import mentions_ticker, normalize, tokenize


def test_normalize_masks_tickers_urls_and_users():
    out = normalize("RT @jim: $AAPL &amp; $BRK.B to the moon 🚀 https://t.co/abc soooo good")
    assert out == "user : $ticker & $ticker to the moon rocket url soo good"


def test_prices_are_not_cashtags():
    assert normalize("target $1000 on $TSLA") == "target $1000 on $ticker"


def test_curly_quotes_become_straight():
    assert tokenize(normalize("don’t sell")) == ["don't", "sell"]


def test_tokenize_collapses_numbers_and_keeps_signs():
    assert tokenize("$ticker up +3.5% !! can't lose") == ["$ticker", "up", "+", "0", "%", "!", "!", "can't", "lose"]


def test_mentions_ticker_rejects_lookalikes():
    assert mentions_ticker("long $T into earnings", "T")
    assert mentions_ticker("$t looks cheap", "T")
    assert not mentions_ticker("WE$T coast giveaway", "T")
    assert not mentions_ticker("$TSLA only", "T")
    assert mentions_ticker("buying $BRK.A", "BRK-A")
