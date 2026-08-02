# Volatility Forecasting: GARCH Baseline + ML Comparison

Forecasts short-term realized volatility — a genuine, ongoing use case at trading firms (options
pricing, risk management, position sizing) — and compares a classical GARCH(1,1) baseline against
ML alternatives.

## Why this project (and why it's structured this way)

A very common mistake: jumping straight to a neural network for a volatility forecasting project.
Quant recruiters immediately notice when someone skips the classical baseline. **GARCH(1,1) is the
industry-standard benchmark for volatility forecasting** — if your fancy model can't beat it, that's
an important and honest finding, not a failure.

This project is deliberately built in two tiers:

1. **Core pipeline (no deep learning required)** — GARCH(1,1) baseline vs a Gradient Boosting
   regressor using lagged volatility/return features. Both are simple to run and reason about.
2. **Optional stretch: LSTM** — a PyTorch LSTM for the same task, provided as a separate optional
   script for when you're ready to go deeper into a specific framework. It is NOT required to get
   full value out of this project.

## Project structure

```
3-volatility-forecast/
├── data_loader.py         # Real data (yfinance) or synthetic data with volatility clustering
├── garch_baseline.py       # GARCH(1,1) volatility forecasting using the `arch` library
├── ml_baseline.py           # Gradient Boosting regressor using lagged features (core deliverable)
├── lstm_optional.py          # OPTIONAL: PyTorch LSTM — requires `pip install torch` separately
├── compare_and_plot.py       # Runs GARCH + ML, compares forecasts, produces plots
├── requirements.txt          # Core requirements (does NOT include torch)
└── README.md
```

## How to run (core pipeline — no deep learning needed)

```bash
pip install -r requirements.txt
python compare_and_plot.py --symbol SYNTHETIC
python compare_and_plot.py --symbol SPY --use-real-data     # needs internet
```

## How to run the optional LSTM

```bash
pip install torch          # separate, heavier install — only if you want to try this
python lstm_optional.py --symbol SYNTHETIC
```

## What "realized volatility" means here

At each day (or period) `t`, realized volatility is the rolling standard deviation of returns over
a trailing window (e.g., 20 days). The **forecasting target** is realized volatility over the *next*
window — i.e., can we predict future volatility from past volatility and returns?

## Key design decisions

- **GARCH(1,1)** is fit using the `arch` Python library — a few lines of code, but understanding
  *why* it's the standard (it directly models volatility clustering: today's variance depends on
  yesterday's variance and yesterday's squared return) is what matters for interviews.
- **The ML baseline uses the same information set as GARCH** (lagged returns, lagged volatility) —
  this keeps the comparison fair. Giving the ML model extra features and then claiming it "beats
  GARCH" would be a misleading comparison.
- **Evaluation uses out-of-sample RMSE and QLIKE loss** (QLIKE is the standard volatility-forecast
  loss function in the volatility forecasting literature — it penalizes underforecasting more than
  simple RMSE does, which matters for risk management use cases).

## Honest expected result (say this in your interview, don't hide it)

On real data, GARCH(1,1) is a genuinely strong baseline and frequently performs comparably to or
better than more complex models, especially with limited data. If your ML model "wins," look closely
at whether it's actually more accurate out-of-sample or just fitting to a lucky test window — report
results across multiple time periods, not just one, if you want to make a strong claim either way.

## Extending this project

- Add a GARCH variant (EGARCH, GJR-GARCH) to capture volatility asymmetry (volatility often rises
  more after negative returns than positive ones — the "leverage effect")
- Try the LSTM script and compare it fairly against both baselines using the same loss function
- Apply this to intraday data (5-min bars) instead of daily data for a more HFT-relevant horizon
