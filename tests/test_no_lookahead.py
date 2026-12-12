"""The tests that matter most: a feature for day d must not be able to see
anything that happened after the cutoff on day d."""
import numpy as np
import pandas as pd

from finsent.features import PRICE_FEATURES, VOLUME_FEATURES, build_panel, decision_days, sentiment_features

TZ, CUTOFF = "America/New_York", "15:30"


def ny(stamp: str) -> pd.Timestamp:
    return pd.Timestamp(stamp, tz=TZ).tz_convert("UTC")


def test_decision_day_boundaries():
    # Thu 2015-03-05, Fri 03-06, Mon 03-09 (clocks went forward on Sun 03-08)
    days = pd.DatetimeIndex(["2015-03-05", "2015-03-06", "2015-03-09"])
    stamps = pd.Series(
        [
            ny("2015-03-05 15:29:59"),  # just in time for Thursday
            ny("2015-03-05 15:30:00"),  # exactly at the cutoff still counts
            ny("2015-03-05 15:30:01"),  # one second late -> Friday
            ny("2015-03-06 20:00:00"),  # Friday evening -> Monday
            ny("2015-03-08 12:00:00"),  # Sunday -> Monday
            ny("2015-03-09 15:31:00"),  # after the last cutoff -> nowhere
        ]
    )
    got = decision_days(stamps, days, CUTOFF, TZ)
    want = ["2015-03-05", "2015-03-05", "2015-03-06", "2015-03-09", "2015-03-09", None]
    assert got.isna().tolist() == [w is None for w in want]
    assert got.dropna().dt.strftime("%Y-%m-%d").tolist() == [w for w in want if w]


def _fake_market(seed=0, n_days=80, tickers=("AAA", "BBB", "CCC")):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-05", periods=n_days)
    prices, tweets = [], []
    for tk in tickers:
        ret = rng.normal(0, 0.01, n_days)
        prices.append(pd.DataFrame({"ticker": tk, "date": days, "ret": ret}))
        for i in range(n_days * 6):
            minute = int(rng.integers(0, n_days * 24 * 60))
            tweets.append((tk, f"{tk}{i}", days[0].tz_localize("UTC") + pd.Timedelta(minutes=minute), rng.uniform(-1, 1)))
    scores = pd.DataFrame(tweets, columns=["ticker", "tweet_id", "created_at", "sent_m"])
    return scores, pd.concat(prices, ignore_index=True), days


def test_features_ignore_everything_after_the_cutoff():
    scores, prices, days = _fake_market()
    d = days[50]
    cutoff_utc = ny(f"{d:%Y-%m-%d} {CUTOFF}")
    before = build_panel(scores, prices, ["m"], CUTOFF, TZ)

    # Rewrite the future: every tweet after the cutoff on day d gets a new
    # score, and every return from day d onwards (including d's own close,
    # which has not happened yet at 15:30) is replaced.
    scores2, prices2 = scores.copy(), prices.copy()
    scores2.loc[scores2["created_at"] > cutoff_utc, "sent_m"] = 0.123
    prices2.loc[prices2["date"] >= d, "ret"] = 0.05
    after = build_panel(scores2, prices2, ["m"], CUTOFF, TZ)

    feats = PRICE_FEATURES + VOLUME_FEATURES + sentiment_features("m")
    a = before[before["date"] <= d].set_index(["ticker", "date"])[feats]
    b = after[after["date"] <= d].set_index(["ticker", "date"])[feats]
    assert len(a) > 50
    pd.testing.assert_frame_equal(a, b)

    # ...and the test has teeth: rows after d do change.
    later_a = before[before["date"] > d].set_index(["ticker", "date"])[feats]
    later_b = after[after["date"] > d].set_index(["ticker", "date"])[feats]
    assert not later_a.equals(later_b)


def test_target_is_the_next_days_return():
    scores, prices, _ = _fake_market()
    panel = build_panel(scores, prices, ["m"], CUTOFF, TZ)
    ret = prices.set_index(["ticker", "date"])["ret"]
    row = panel.iloc[40]
    assert row["target_date"] > row["date"]
    assert np.isclose(row["fwd_ret"], ret[(row["ticker"], row["target_date"])])
    assert np.isclose(row["ret_1"], ret[row["ticker"]][ret[row["ticker"]].index < row["date"]].iloc[-1])
