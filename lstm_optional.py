"""
OPTIONAL: LSTM volatility forecaster using PyTorch.

This is a stretch extension, not required for the core project. Install torch separately:
    pip install torch

Uses the same target definition as ml_baseline.py (future realized volatility) so results
are directly comparable against the GARCH and Gradient Boosting baselines.
"""
import argparse
import numpy as np
import pandas as pd


def build_sequences(returns: np.ndarray, target_vol: np.ndarray, seq_len: int = 20):
    """Build (sequence_of_past_returns -> next_target_vol) training pairs."""
    X, y = [], []
    for i in range(seq_len, len(returns)):
        if np.isnan(target_vol[i]):
            continue
        X.append(returns[i - seq_len:i])
        y.append(target_vol[i])
    return np.array(X), np.array(y)


def main():
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch is not installed. Run `pip install torch` to use this optional script.")
        print("The core project (GARCH + Gradient Boosting) does not require this.")
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", type=str, default="SYNTHETIC")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    from data_loader import load_data
    from ml_baseline import build_features

    df = load_data(args.symbol)
    feat_df, _ = build_features(df, target_window=5)

    returns = feat_df["return"].values.astype(np.float32)
    target_vol = feat_df["target_vol"].values.astype(np.float32)

    X, y = build_sequences(returns, target_vol, seq_len=args.seq_len)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train_t = torch.tensor(X_train).unsqueeze(-1)  # (batch, seq_len, 1)
    y_train_t = torch.tensor(y_train).unsqueeze(-1)
    X_test_t = torch.tensor(X_test).unsqueeze(-1)
    y_test_t = torch.tensor(y_test).unsqueeze(-1)

    class VolLSTM(nn.Module):
        def __init__(self, hidden_size=32):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])  # use last timestep's hidden state

    model = VolLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print(f"Training LSTM for {args.epochs} epochs on {len(X_train)} sequences...")
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_train_t)
        loss = loss_fn(preds, y_train_t)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            print(f"  epoch {epoch}: train loss = {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t).squeeze().numpy()

    test_rmse = np.sqrt(np.mean((test_preds - y_test) ** 2))
    print(f"\nLSTM test RMSE: {test_rmse:.6f}")
    print("Compare this against the GARCH and Gradient Boosting RMSE from compare_and_plot.py")
    print("Don't be surprised or discouraged if the LSTM doesn't clearly win — with limited")
    print("financial data, simpler models are often competitive or better. Report this honestly.")


if __name__ == "__main__":
    main()
