"""
ML baseline for volatility forecasting: Gradient Boosting regressor using the SAME
information set as GARCH (lagged returns and lagged realized volatility) — this keeps
the comparison against the GARCH baseline fair.

This is the "core deliverable" ML model for this project — no deep learning framework
required. See lstm_optional.py for an optional PyTorch extension.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


def build_features(df: pd.DataFrame, target_window: int = 5, n_lags: int = 10) -> pd.DataFrame:
    """
    target: realized volatility over the NEXT `target_window` days
    features: lagged returns, lagged realized volatility (rolling std), squared lagged returns
    """
    out = df.copy().reset_index(drop=True)

    out["realized_vol"] = out["return"].rolling(target_window).std()
    out["target_vol"] = out["return"].shift(-target_window).rolling(target_window).std()
    # ^ approximation: volatility computed over the window immediately following today

    for lag in range(1, n_lags + 1):
        out[f"ret_lag_{lag}"] = out["return"].shift(lag)
        out[f"ret_sq_lag_{lag}"] = out["return"].shift(lag) ** 2

    out["vol_lag_1"] = out["realized_vol"].shift(1)
    out["vol_lag_5"] = out["realized_vol"].shift(5)

    feature_cols = (
        [f"ret_lag_{i}" for i in range(1, n_lags + 1)]
        + [f"ret_sq_lag_{i}" for i in range(1, n_lags + 1)]
        + ["vol_lag_1", "vol_lag_5"]
    )

    out = out.dropna(subset=feature_cols + ["target_vol"]).reset_index(drop=True)
    return out, feature_cols


def fit_ml_and_forecast(feat_df: pd.DataFrame, feature_cols: list, test_size: int):
    """Time-based split — train on all data before the test window, predict the test window."""
    train_df = feat_df.iloc[:-test_size]
    test_df = feat_df.iloc[-test_size:]

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    model.fit(train_df[feature_cols], train_df["target_vol"])
    preds = model.predict(test_df[feature_cols])

    return preds, test_df, model


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data("SYNTHETIC")
    feat_df, cols = build_features(df)
    preds, test_df, model = fit_ml_and_forecast(feat_df, cols, test_size=20)
    print("Sample ML volatility forecasts:", preds[:5])
    print("Sample actual target vol:      ", test_df["target_vol"].values[:5])
