"""Candle chart of forecast.csv. Run forecast.py first.

python plot_forecast.py DATA_DIR RUN_DIR --start "2026-12-05 22:00" --count 240
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_candles
from predict import draw_candles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--start", default="2026-12-05 22:00")
    p.add_argument("--count", type=int, default=240)
    args = p.parse_args()

    fc = pd.read_csv(args.run_dir / "forecast.csv", parse_dates=["timestamp"])
    origin = fc.timestamp.iloc[0] - pd.Timedelta("1min")
    real = load_candles(args.data_dir)
    real = real[real.timestamp <= origin]

    # Forecast candles: open = previous predicted close. No wicks are predicted.
    opens = np.r_[real.close.iloc[-1], fc.predicted_close.iloc[:-1]]
    made = pd.DataFrame({"timestamp": fc.timestamp, "open": opens,
                         "close": fc.predicted_close})
    made["high"] = made[["open", "close"]].max(axis=1)
    made["low"] = made[["open", "close"]].min(axis=1)

    both = pd.concat([real[made.columns], made], ignore_index=True)
    start = pd.Timestamp(args.start, tz="UTC")
    shown = both[both.timestamp >= start].head(args.count).reset_index(drop=True)
    if shown.empty:
        p.error("--start is after the end of the forecast")

    fig, ax = plt.subplots(figsize=(16, 6))
    draw_candles(ax, shown)
    x = np.arange(len(shown))
    future = (shown.timestamp > origin).to_numpy()
    ax.plot(x[future], shown.close[future], "b.-", label="predicted close")
    if future.any():
        ax.axvspan(x[future][0] - 0.5, x[-1] + 0.5, alpha=0.08, color="blue",
                   label="forecast (no real data)")
        ax.legend()
    step = max(len(shown) // 8, 1)
    ax.set_xticks(x[::step], shown.timestamp.dt.strftime("%m-%d %H:%M")[::step])
    ax.set_title(f"{args.run_dir.name}: 1m candles (UTC)")
    fig.tight_layout()
    path = args.run_dir / "forecast_candles.png"
    fig.savefig(path, dpi=120)
    print("saved", path)


if __name__ == "__main__":
    main()
