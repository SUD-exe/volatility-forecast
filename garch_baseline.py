"""
GARCH(1,1) volatility forecasting baseline using the `arch` library.

GARCH is the industry-standard benchmark for volatility forecasting. The model says:
    variance[t] = omega + alpha * return[t-1]^2 + beta * variance[t-1]

i.e. today's variance depends on yesterday's squared return (the "shock") and yesterday's
variance (the "persistence"). This captures volatility clustering: big moves tend to be
followed by big moves, calm periods by calm periods.
"""
import numpy as np
import pandas as pd
from arch import arch_model


def fit_garch_and_forecast(returns: pd.Series, test_size: int, horizon: int = 1):
    """
    Fits GARCH(1,1) on the training portion and produces rolling one-step-ahead (or
    `horizon`-step) volatility forecasts over the test period, refitting at each step
    (a "rolling window" forecast — standard practice for honest out-of-sample evaluation).

    Returns forecasted volatility (annualized-scale-free, same units as input returns) aligned
    with the test period.
    """
    # arch library expects returns scaled up (e.g., in percent) for numerical stability
    scaled_returns = returns * 100

    n = len(scaled_returns)
    train_end = n - test_size

    forecasts = []
    print(f"Fitting rolling GARCH(1,1) forecasts over {test_size} test periods "
          f"(this refits at each step, so it may take a little while)...")

    for i in range(test_size):
        train_data = scaled_returns.iloc[: train_end + i]
        model = arch_model(train_data, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
        fitted = model.fit(disp="off")
        forecast = fitted.forecast(horizon=horizon, reindex=False)
        # variance forecast -> convert back to volatility (std dev), undo the *100 scaling
        vol_forecast = np.sqrt(forecast.variance.values[-1, -1]) / 100
        forecasts.append(vol_forecast)

        if i % 50 == 0:
            print(f"  {i}/{test_size} GARCH refits done...")

    return np.array(forecasts)


if __name__ == "__main__":
    from data_loader import load_data

    df = load_data("SYNTHETIC")
    returns = df["return"]

    # Small test size for a quick smoke test — the real pipeline uses more
    forecasts = fit_garch_and_forecast(returns, test_size=20)
    print("\nSample GARCH volatility forecasts:", forecasts[:5])
