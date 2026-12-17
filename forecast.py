"""Chained forecast: each predicted close is fed back as the next input.

python forecast.py DATA_DIR runs/lstm_L50_relative_global_s42
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data import COLS, Scaler, features, load_candles, split_frames, target, window_ends
from models import MODELS
from train import get_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--origin", default="2026-12-05 23:59", help="last real candle used")
    p.add_argument("--end", default="2026-12-18 23:59")
    args = p.parse_args()

    m = re.fullmatch(r"(.+)_L(\d+)_(absolute|relative)_(global|window)_s\d+",
                     args.run_dir.resolve().name)
    if not m:
        p.error("run_dir must be a folder created by train.py")
    name, seq_len, mode, norm = m[1], int(m[2]), m[3], m[4]

    df = load_candles(args.data_dir)
    train = split_frames(df)["train"]
    x_scaler = Scaler(features(train))
    y_scaler = Scaler(target(train, window_ends(train), mode))

    origin = pd.Timestamp(args.origin, tz="UTC")
    history = df[df.timestamp <= origin]
    origin = history.timestamp.iloc[-1]
    times = pd.date_range(origin + pd.Timedelta("1min"),
                          pd.Timestamp(args.end, tz="UTC"), freq="1min")
    if times.empty:
        p.error("--end must be after --origin")

    model = MODELS[name](5)
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()

    window = history[COLS].tail(seq_len).to_numpy(copy=True)
    volume = history.volume.tail(1440).median()  # unknown in the future
    start_close = window[-1, 3]
    t = torch.tensor([seq_len - 1])
    offsets = torch.arange(-seq_len + 1, 1)
    preds = np.empty(len(times))

    with torch.no_grad():
        for i in range(len(times)):
            x = features(pd.DataFrame(window, columns=COLS))
            if norm == "global":
                x = x_scaler.transform(x)
            batch = get_batch(torch.tensor(x, dtype=torch.float64), t, offsets, norm)
            y = y_scaler.inverse(model(batch).item())
            last = window[-1, 3]
            close = y if mode == "absolute" else last * (1 + y)
            preds[i] = close
            # Invented candle: only the close comes from the model.
            candle = [last, max(last, close), min(last, close), close, volume]
            window = np.vstack([window[1:], candle])

    # Range from the last 30 days of real volatility (random-walk assumption).
    sigma = np.log(history.close.tail(30 * 1440)).diff().std()
    spread = 1.96 * sigma * np.sqrt(np.arange(1, len(times) + 1))
    out = pd.DataFrame({"timestamp": times, "predicted_close": preds,
                        "low_95": start_close * np.exp(-spread),
                        "high_95": start_close * np.exp(spread)})
    out.to_csv(args.run_dir / "forecast.csv", index=False)

    fig, ax = plt.subplots(figsize=(14, 6))
    real = history.tail(3 * 1440)
    ax.plot(real.timestamp, real.close, color="black", label="real close")
    ax.plot(times, preds, color="blue", label="chained forecast")
    ax.fill_between(times, out.low_95, out.high_95, alpha=0.2,
                    label="rough 95% range")
    ax.set_title(f"Forecast from {origin} (not validated)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.run_dir / "forecast.png", dpi=120)

    print(f"start close {start_close:,.2f} at {origin}")
    print(out.set_index("timestamp").resample("1D").last().round(2).to_string())


if __name__ == "__main__":
    main()
