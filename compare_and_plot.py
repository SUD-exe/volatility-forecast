"""
Runs the GARCH baseline and Gradient Boosting ML baseline over the same test period,
compares them fairly using RMSE and QLIKE loss, and produces plots.

Usage:
    python compare_and_plot.py --symbol SYNTHETIC
    python compare_and_plot.py --symbol SPY --use-real-data
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_data
from garch_baseline import fit_garch_and_forecast
from ml_baseline import build_features, fit_ml_and_forecast


def qlike_loss(actual_var: np.ndarray, forecast_var: np.ndarray) -> float:
    """
    QLIKE loss — the standard loss function in the volatility forecasting literature.
    Penalizes underforecasting (predicting too little volatility) more heavily than
    simple squared error does, which matters a lot for risk management use cases.
    """
    ratio = actual_var / forecast_var
    return float(np.mean(ratio - np.log(ratio) - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="SYNTHETIC")
    parser.add_argument("--use-real-data", action="store_true")
    parser.add_argument("--test-size", type=int, default=40,
                         help="Larger values take longer since GARCH is refit at every step.")
    args = parser.parse_args()

    os.makedirs("output", exist_ok=True)

    df = load_data(args.symbol, use_real_data=args.use_real_data)
    print(f"Loaded {len(df)} days of data.\n")

    # --- GARCH baseline ---
    garch_forecasts = fit_garch_and_forecast(df["return"], test_size=args.test_size)

    # --- ML baseline (same test window, same target definition) ---
    feat_df, feature_cols = build_features(df, target_window=5)
    ml_forecasts, test_df, model = fit_ml_and_forecast(feat_df, feature_cols, test_size=args.test_size)

    # Align actual realized vol for the test period (use ML's target_vol as ground truth,
    # since it's defined identically for both — forward realized vol over next 5 days)
    actual_vol = test_df["target_vol"].values

    # GARCH forecasts were computed on the full returns series; align to the same tail window
    garch_forecasts_aligned = garch_forecasts[-len(actual_vol):]

    garch_rmse = np.sqrt(np.mean((garch_forecasts_aligned - actual_vol) ** 2))
    ml_rmse = np.sqrt(np.mean((ml_forecasts - actual_vol) ** 2))

    garch_qlike = qlike_loss(actual_vol ** 2, garch_forecasts_aligned ** 2)
    ml_qlike = qlike_loss(actual_vol ** 2, ml_forecasts ** 2)

    print("\n" + "=" * 60)
    print("VOLATILITY FORECAST COMPARISON (out-of-sample)")
    print("=" * 60)
    print(f"{'Model':<25}{'RMSE':<12}{'QLIKE':<12}")
    print(f"{'GARCH(1,1)':<25}{garch_rmse:<12.6f}{garch_qlike:<12.6f}")
    print(f"{'Gradient Boosting':<25}{ml_rmse:<12.6f}{ml_qlike:<12.6f}")

    winner = "GARCH(1,1)" if garch_rmse < ml_rmse else "Gradient Boosting"
    print(f"\nLower RMSE wins this test window: {winner}")
    print("Remember: run this across multiple time periods before drawing strong conclusions —")
    print("a single test window is not enough evidence either way.")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(actual_vol, label="Actual realized volatility", color="black", linewidth=2)
    ax.plot(garch_forecasts_aligned, label="GARCH(1,1) forecast", linestyle="--")
    ax.plot(ml_forecasts, label="Gradient Boosting forecast", linestyle="--")
    ax.set_title("Volatility Forecast Comparison (out-of-sample)")
    ax.set_xlabel("Test period (days)")
    ax.set_ylabel("Volatility (daily return std dev)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/volatility_comparison.png", dpi=120)
    print("\nSaved plot to output/volatility_comparison.png")


if __name__ == "__main__":
    main()
