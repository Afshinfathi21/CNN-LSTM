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


def draw_candles(ax, df):
    """Green if close >= open, else red."""
    x = np.arange(len(df))
    color = np.where(df.close >= df.open, "green", "red")
    ax.vlines(x, df.low, df.high, color=color, linewidth=0.8)
    ax.vlines(x, df.open, df.close, color=color, linewidth=3)


def plot(path, history, actual, out, origin, zoom):
    fig, ax = plt.subplots(2, 1, figsize=(16, 11))

    real = history.tail(3 * 1440)
    ax[0].plot(real.timestamp, real.close, color="black", label="real close (input)")
    if len(actual):
        ax[0].plot(actual.timestamp, actual.close, color="gray",
                   label="real close (not seen by the model)")
    ax[0].plot(out.timestamp, out.predicted_close, color="blue", label="chained forecast")
    ax[0].fill_between(out.timestamp, out.low_95, out.high_95, alpha=0.15,
                       label="rough 95% range")
    ax[0].axvline(origin, color="red", linestyle="--", linewidth=1)
    ax[0].set_title(f"Forecast from {origin}")
    ax[0].legend()

    # Zoom: 60 real candles, then the first forecast minutes.
    before = history.tail(60)
    head = out.head(zoom)
    after = actual[actual.timestamp <= head.timestamp.iloc[-1]]
    candles = pd.concat([before[["timestamp", *COLS]], after[["timestamp", *COLS]]],
                        ignore_index=True)
    times = pd.concat([before.timestamp, head.timestamp], ignore_index=True)
    # Place real candles by time, so gaps in the data stay empty.
    candles = candles.set_index("timestamp").reindex(times)
    draw_candles(ax[1], candles)
    x = np.arange(len(times))
    ax[1].plot(x[len(before):], head.predicted_close, "b.-", markersize=3,
               label="predicted close")
    ax[1].axvline(len(before) - 0.5, color="red", linestyle="--", linewidth=1)
    step = max(len(times) // 8, 1)
    ax[1].set_xticks(x[::step], times.dt.strftime("%m-%d %H:%M")[::step])
    ax[1].set_title(f"First {len(head)} predicted minutes (UTC)")
    ax[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--origin", default="2026-12-05 23:59", help="last real candle used")
    p.add_argument("--end", default="2026-12-18 23:59")
    p.add_argument("--zoom", type=int, default=240, help="minutes in the zoom chart")
    args = p.parse_args()

    m = re.fullmatch(r"(.+)_L(\d+)_(absolute|relative)_(global|window)_s\d+",
                     args.run_dir.resolve().name)
    if not m:
        p.error("run_dir must be a folder created by train.py")
    name, seq_len, mode, norm = m[1], int(m[2]), m[3], m[4]

    df = load_candles(args.data_dir)
    train = split_frames(df)["train"]
    if train.empty:
        p.error("data_dir also needs the 2022-2025 candles used in training (for scaling)")
    x_scaler = Scaler(features(train))
    y_scaler = Scaler(target(train, window_ends(train), mode))

    origin = pd.Timestamp(args.origin, tz="UTC")
    history = df[df.timestamp <= origin]
    if len(history) < seq_len:
        p.error(f"need at least {seq_len} candles up to --origin")
    if (history.timestamp.tail(seq_len).diff().iloc[1:] != pd.Timedelta("1min")).any():
        p.error(f"the last {seq_len} candles before --origin have gaps")
    if history.timestamp.iloc[-1] != origin:
        print(f"warning: data stops at {history.timestamp.iloc[-1]}, not at {origin}")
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

    # Real candles after the origin, if the folder has them: only for comparison.
    actual = df[(df.timestamp > origin) & (df.timestamp <= times[-1])]
    plot(args.run_dir / "forecast.png", history, actual, out, origin, args.zoom)

    print(f"start close {start_close:,.2f} at {origin}")
    print(out.set_index("timestamp").resample("1D").last().round(2).to_string())
    if len(actual):
        both = actual[["timestamp", "close"]].merge(out, on="timestamp")
        print(f"\ncompared on {len(both):,} real candles up to {both.timestamp.iloc[-1]}")
        print(f"model MAE            {(both.predicted_close - both.close).abs().mean():,.2f}")
        print(f"flat-price MAE       {(start_close - both.close).abs().mean():,.2f}")
    print("saved", args.run_dir / "forecast.csv", "and forecast.png")


if __name__ == "__main__":
    main()
