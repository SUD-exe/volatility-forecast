"""
Data loading for volatility forecasting. Same pattern as Project 1: real data via yfinance,
or a synthetic fallback with realistic volatility clustering (via GARCH-like process) so the
pipeline is fully runnable offline.
"""
import numpy as np
import pandas as pd


def generate_synthetic_daily_data(n_days: int = 2000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    omega, alpha, beta = 2e-6, 0.10, 0.85
    var = np.zeros(n_days)
    var[0] = omega / (1 - alpha - beta)
    returns = np.zeros(n_days)
    returns[0] = rng.normal(0, np.sqrt(var[0]))

    for t in range(1, n_days):
        var[t] = omega + alpha * returns[t - 1] ** 2 + beta * var[t - 1]
        returns[t] = rng.normal(0, np.sqrt(var[t]))

    price = 100 * np.exp(np.cumsum(returns))
    dates = pd.date_range("2018-01-01", periods=n_days, freq="B")

    return pd.DataFrame({"date": dates, "close": price, "return": returns})


def load_real_daily_data(symbol: str, period: str = "5y") -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as e:
        raise ImportError("Run `pip install yfinance` to use real data mode.") from e

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval="1d").reset_index()
    df = df.rename(columns={"Date": "date", "Close": "close"})
    df["return"] = df["close"].pct_change()
    return df[["date", "close", "return"]].dropna().reset_index(drop=True)


def load_data(symbol: str, use_real_data: bool = False) -> pd.DataFrame:
    if use_real_data and symbol.upper() != "SYNTHETIC":
        print(f"Fetching real daily data for {symbol} via yfinance...")
        return load_real_daily_data(symbol)
    print("Generating synthetic daily data with volatility clustering (offline mode)...")
    return generate_synthetic_daily_data()


if __name__ == "__main__":
    df = load_data("SYNTHETIC")
    print(df.head())
    print(f"\n{len(df)} rows generated")
