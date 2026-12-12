# finsent-trader

Three sentiment models for financial tweets (TF-IDF + logistic regression, a bidirectional LSTM, fine-tuned BERT) and a walk-forward backtest that asks the question the models exist for: does tweet sentiment predict where a stock goes the next day?

## Pipeline

```
StockEmotions: 10,000 labelled posts         StockNet: ~100,000 tweets + daily prices,
(bullish / bearish), 2020                    87 stocks, 2014-01 to 2016-03
        |                                              |
 1. sentiment  train the 3 models,                     |
        |      test on 1,000 held-out posts            |
        +------------------> 2. score     each tweet gets a score in [-1, +1] from each model
                             3. features  per stock per day: mean sentiment, 5-day sentiment,
                                          change, disagreement, tweet volume
                                          (only tweets posted before 15:30 New York time)
                             4. predict   P(stock closes higher tomorrow); logistic regression,
                                          refitted each month on the past only
                             5. backtest  long the top 20%, short the bottom 20%, hold one day,
                                          pay trading costs
                             6. report    results/RESULTS.md and three figures
```

## Run it

```bash
pip install -e .              # or: pip install -r requirements.txt
bash scripts/get_data.sh      # clones both datasets into data/ (about 700 MB)
python -m finsent all         # every stage, all three models
pytest                        # 14 tests, a few seconds
```

Stages can be run one at a time, and for a subset of models:

```bash
python -m finsent sentiment --models logreg lstm
python -m finsent score     --models logreg lstm
python -m finsent sentiment --models bert --bert-model bert-base-uncased   # use a GPU if you have one
python -m finsent score     --models bert
python -m finsent trade
python -m finsent report
python -m finsent --help      # every option
```

`--bert-model` takes any BERT-style checkpoint from the Hugging Face hub or a local directory. `--labelled-csv my.csv` trains on your own data instead (columns `text`, `label`; labels `bearish` / `bullish`, optionally `neutral`).

Tested with Python 3.13, torch 2.15, transformers 5.24, pandas 3.0, scikit-learn 1.9. The code avoids version-specific APIs, but older versions were not run.

## Results of the run in `results/`

Full tables and figures: [`results/RESULTS.md`](results/RESULTS.md).

**1. The models can read sentiment.** Accuracy on 1,000 held-out StockEmotions posts (always answering "bullish" scores 55.5%):

| Model | Accuracy | 95% interval | Macro-F1 | AUC | Training time (2-core CPU) |
| --- | ---: | --- | ---: | ---: | ---: |
| Logistic regression | 78.5% | 75.8% to 81.0% | 0.782 | 0.857 | 3 s |
| LSTM | 75.3% | 72.6% to 78.0% | 0.752 | 0.835 | 154 s |
| BERT | 78.2% | 75.7% to 80.7% | 0.780 | 0.860 | 33 min |

Logistic regression and BERT are tied within the test set's noise; the LSTM is about three points behind, plausibly because it has to learn its word embeddings from only 8,000 posts.

The BERT row comes with two caveats. The machine this ran on could not reach the Hugging Face hub, so BERT started from the bert-base-uncased weights inside Detoxify's toxicity model (see `scripts/bert_from_detoxify.py`) rather than the standard checkpoint, and it had one seed and three epochs on a CPU with no tuning. (The CPU run used bfloat16 mixed precision; on a 1,600-post subset the loss curve and validation F1 matched a full-precision run, so that is not what holds it back.) The StockEmotions authors report an F1 of 0.81 for BERT and 0.74 for their logistic regression (Table 2 of their paper, averaged over five seeds), so BERT probably has a few points of headroom over this run. Re-run it on a GPU with `--bert-model bert-base-uncased` before drawing conclusions about BERT versus the others.

**2. Their sentiment did not predict next-day returns in this data.** Out of sample, 2015-01-02 to 2016-04-01, 12,653 stock-day predictions:

| Signal | Direction accuracy | Rank IC (t-stat) | Sharpe before costs | 95% interval | Return / yr after 5 bps costs |
| --- | ---: | ---: | ---: | --- | ---: |
| Logistic regression | 50.5% | +0.006 (+0.6) | +0.25 | -1.51 to +2.04 | -17.3% |
| LSTM | 50.1% | -0.008 (-0.7) | -1.26 | -2.83 to +0.54 | -24.2% |
| BERT | 50.4% | -0.000 (-0.0) | -0.16 | -1.75 to +1.65 | -17.9% |
| All sentiment + price | 50.8% | +0.002 (+0.2) | -0.65 | -2.43 to +1.11 | -21.6% |
| Price only (no tweets) | 50.9% | +0.004 (+0.3) | +0.69 | -1.02 to +2.40 | -11.6% |

Always guessing "up" scores 50.8%. No signal beats it by more than a tenth of a point, no rank IC is distinguishable from zero, and every Sharpe interval comfortably includes zero. After costs every strategy loses, because a one-day holding period trades roughly 130-150% of the portfolio every day.

![Sharpe intervals](results/backtest_sharpe.png)

![Equity curves](results/backtest_equity.png)

This is a null result, not proof that sentiment is useless. The pipeline does find a signal when one exists (`scripts/plumbing_check.py` plants a fake "sentiment" that knows tomorrow's return into the real tweets and gets 83% accuracy; a fake one that only knows today's return gets 50%), so the zero is not a wiring bug. But the test is weak, for reasons listed under *Limits* below.

Two things the run shows about why the transfer from sentiment to returns is hard here:

- The models call 82-88% of StockNet tweets bullish-leaning. With no "neutral" label to learn from, a headline or a link ends up on the bullish side by default.
- The logistic regression's strongest bullish word is "bears" and one of its strongest bearish words is "bulls": StockTwits posters taunt the other camp. That is a real cue on 2020 StockTwits and may mean little on 2014 news-style tweets (`artifacts/models/logreg/top_terms.json` after a run).

## What keeps the backtest honest

- **No peeking at the day's close.** A stock's features for day *d* use only tweets posted before 15:30 New York time on *d*, and prices up to the previous close. The position is opened at that day's close and held to the next close. Tweets after 15:30 roll to the next trading day; weekend tweets roll to Monday.
- **Walk-forward.** The direction model for each month is fitted only on rows whose outcome was already known before that month began. 2014 is training-only; 2015-01 onward is out of sample.
- **Nothing tuned on the test period.** The direction model's regularisation, the 20% cut-off, the 15:30 rule and the feature list were fixed before the first backtest was run. The sentiment models' settings were chosen on StockEmotions' validation split, never on returns.
- **Ticker names are masked.** Every `$AAPL` becomes `$ticker` before a model sees it, so a model cannot learn "TSLA means bullish" from labelled data that is 43% Tesla.
- **Same rows for every signal.** All signals are scored on the identical stock-days, so their numbers are comparable.
- **Tests.** `tests/test_no_lookahead.py` rewrites every tweet and price after the cutoff and checks that earlier features do not move. `tests/test_backtest.py` plants a real signal in synthetic data and checks the pipeline finds it, plants noise and checks it finds nothing, and verifies the portfolio arithmetic by hand.

One warning that no code can enforce: each time you change something and re-run the backtest, the 2015-16 period becomes a little less out-of-sample. Decide what you will try before you look.

## Layout

```
finsent/
  text.py        tweet cleaning shared by all models
  data.py        loaders for StockEmotions, StockNet, or your own CSV
  models/        logreg.py, lstm.py, bert.py (same fit / predict_proba / save / load interface)
  sentiment.py   stage 1: train and test the sentiment models
  score.py       stage 2: score every StockNet tweet
  features.py    stage 3: daily features with the 15:30 rule
  predict.py     stage 4: walk-forward direction model, rank IC
  backtest.py    stage 5: long/short portfolio, costs, Sharpe with bootstrap interval
  trade.py       stages 3-5 in order
  report.py      stage 6: tables and figures
  config.py      every setting, with the defaults used here
scripts/         get_data.sh, plumbing_check.py, bert_from_detoxify.py
tests/           14 tests
results/         output of the run described above
```

## Limits of this setup

- **Two labels, no "neutral".** StockEmotions only has bullish and bearish, so the models must call every tweet one or the other. Many StockNet tweets are headlines or link spam with no opinion in them. A three-class dataset would address this; the code already handles one via `--labelled-csv`.
- **Different platform, different years.** The models learn from 2020 StockTwits posts and are applied to 2014-16 Twitter. That cannot leak future returns (the labels are opinions, not price moves), but the language differs, and strictly speaking a model trained on 2020 text could not have existed in 2015.
- **Thin data.** The median stock-day has 2 tweets; almost a third of all tweets are about Apple or Facebook. StockNet also has collection gaps (for example no tweets at all from 2014-11-10 to 2014-11-22).
- **Short test.** With about 15 months out of sample, a Sharpe ratio is known only to within roughly ±1.7, so this data could not confirm a real but modest edge even if one existed.
- **Simplified trading.** Costs are a flat rate on turnover. There is no bid-ask model, borrow cost for shorts, market impact or half-day handling, and entry is assumed at the official close.

## Data

- **StockNet** (MIT licence): Xu and Cohen, "Stock Movement Prediction from Tweets and Historical Prices", ACL 2018. https://github.com/yumoxu/stocknet-dataset
- **StockEmotions**: Lee, Youn, Poon and Han, "StockEmotions: Discover Investor Emotions for Financial Sentiment Analysis and Multivariate Time Series", 2023. https://github.com/adlnlp/StockEmotions. The repository has no licence file; its README says the data follows StockTwits' and Yahoo Finance's terms.

Neither dataset is included here; `scripts/get_data.sh` fetches them from their authors' repositories.

This is a research project, not investment advice. A backtest is a statement about the past under simplifying assumptions.

## License

MIT. See `LICENSE`. The StockNet and StockEmotions datasets are not redistributed here and remain under their own terms.
