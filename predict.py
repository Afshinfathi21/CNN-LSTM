"""One-step-ahead predictions for one year with a saved run, plus candle charts.

python predict.py DATA_DIR runs/lstm_L50_relative_global_s42 --year 2026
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

from baseline import metrics
from data import load_candles, split_frames
from models import MODELS
from train import predict, prepare


def draw_candles(ax, df):
    """Actual candles: green if close >= open, else red."""
    x = np.arange(len(df))
    color = np.where(df.close >= df.open, "green", "red")
    ax.vlines(x, df.low, df.high, color=color, linewidth=0.8)
    ax.vlines(x, df.open, df.close, color=color, linewidth=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--start", help='chart start, e.g. "2026-03-01 12:00" (UTC)')
    p.add_argument("--count", type=int, default=120, help="candles in the chart")
    args = p.parse_args()

    m = re.fullmatch(r"(.+)_L(\d+)_(absolute|relative)_(global|window)_s\d+",
                     args.run_dir.resolve().name)
    if not m:
        p.error("run_dir must be a folder created by train.py")
    cfg = argparse.Namespace(target=m[3], norm=m[4])
    seq_len = int(m[2])

    df = load_candles(args.data_dir)
    part = df[df.timestamp.dt.year == args.year].reset_index(drop=True)
    if part.empty:
        p.error(f"no data for {args.year}")
    # Scalers come from the training years only.
    train = split_frames(df)["train"]
    data, y_scaler = prepare({"train": train, "val": part, "test": part}, cfg, "cpu")
    split = data["test"]

    model = MODELS[m[1]](5)
    model.load_state_dict(torch.load(args.run_dir / "best.pt",
                                     map_location="cpu", weights_only=True))
    offsets = torch.arange(-seq_len + 1, 1)
    pred = predict(model, split, offsets, y_scaler, cfg)

    out = pd.DataFrame({
        "timestamp": part.timestamp.iloc[split["t"].numpy() + 1].to_numpy(),
        "previous_close": split["close"],
        "actual_close": split["next"],
        "predicted_close": pred,
    })
    out["error"] = out.predicted_close - out.actual_close
    out.to_parquet(args.run_dir / f"predictions_{args.year}.parquet", index=False)

    print(f"{len(out):,} predictions for {args.year}")
    for name, values in (("model", pred), ("baseline", split["close"])):
        print(name, {k: round(float(v), 4) for k, v in metrics(split["next"], values).items()})

    times = out.timestamp.dt.tz_localize(None) if out.timestamp.dt.tz else out.timestamp
    start = pd.Timestamp(args.start) if args.start else times.iloc[0]
    first = int(times.searchsorted(start))
    shown = out.iloc[first:first + args.count]
    if shown.empty:
        p.error("--start is after the last prediction")
    candles = part.set_index("timestamp").loc[shown.timestamp]

    fig, ax = plt.subplots(2, 1, figsize=(16, 10))
    draw_candles(ax[0], candles)
    x = np.arange(len(shown))
    ax[0].plot(x, shown.predicted_close, "b.-", label="predicted close")
    ax[0].set_title(f"{args.run_dir.name}: from {shown.timestamp.iloc[0]} (1m candles)")
    ax[0].legend()
    ax[1].plot(x, shown.actual_close - shown.previous_close, label="actual change")
    ax[1].plot(x, shown.predicted_close - shown.previous_close, label="predicted change")
    ax[1].set_title("Change from the previous close")
    ax[1].legend()
    fig.tight_layout()
    chart = args.run_dir / f"candles_{args.year}.png"
    fig.savefig(chart, dpi=120)
    print("saved", chart)


if __name__ == "__main__":
    main()
