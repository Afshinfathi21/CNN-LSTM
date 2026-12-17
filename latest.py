"""Predict the close that follows the latest candle in a new file.

python latest.py TRAIN_DATA_DIR NEW.parquet runs/lstm_L50_relative_global_s42
Add --check to hide the last candle, predict it, and compare.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import torch

from data import COLS, Scaler, features, load_candles, split_frames, target, window_ends
from models import MODELS
from train import get_batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train_dir", help="original data, needed for the scalers")
    p.add_argument("new_file")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    m = re.fullmatch(r"(.+)_L(\d+)_(absolute|relative)_(global|window)_s\d+",
                     args.run_dir.resolve().name)
    if not m:
        p.error("run_dir must be a folder created by train.py")
    name, seq_len, mode, norm = m[1], int(m[2]), m[3], m[4]

    new = pd.read_parquet(args.new_file)
    if "is_closed" in new:
        new = new[new.is_closed]  # an unfinished candle has no final close
    new = new[["timestamp", *COLS]].copy()
    new[COLS] = new[COLS].apply(pd.to_numeric).astype("float64")
    new = new.sort_values("timestamp").reset_index(drop=True)

    actual = None
    if args.check:
        actual, new = new.iloc[-1], new.iloc[:-1]
    window = new.tail(seq_len).reset_index(drop=True)
    if len(window) < seq_len:
        p.error(f"need at least {seq_len} closed candles")
    steps = window.timestamp.diff().iloc[1:]
    if (steps != pd.Timedelta("1min")).any():
        p.error(f"the last {seq_len} candles must be consecutive 1m candles")
    if actual is not None and actual.timestamp - window.timestamp.iloc[-1] != pd.Timedelta("1min"):
        p.error("there is a gap before the last candle")

    train = split_frames(load_candles(args.train_dir))["train"]
    y_scaler = Scaler(target(train, window_ends(train), mode))
    x = features(window)
    if norm == "global":
        x = Scaler(features(train)).transform(x)

    model = MODELS[name](5)
    model.load_state_dict(torch.load(args.run_dir / "best.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    batch = get_batch(torch.tensor(x, dtype=torch.float64),
                      torch.tensor([seq_len - 1]),
                      torch.arange(-seq_len + 1, 1), norm)
    with torch.no_grad():
        y = y_scaler.inverse(float(model(batch)))

    last = window.close.iloc[-1]
    pred = y if mode == "absolute" else last * (1 + y)
    print(f"last candle     {window.timestamp.iloc[-1]}  close {last:,.2f}")
    print(f"predicted close {window.timestamp.iloc[-1] + pd.Timedelta('1min')}  "
          f"{pred:,.2f}  (change {pred - last:+.2f})")
    if actual is not None:
        print(f"actual close    {actual.close:,.2f}  (error {pred - actual.close:+.2f})")


if __name__ == "__main__":
    main()
