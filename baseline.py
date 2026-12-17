"""Naive baseline (next Close = current Close). Run: python baseline.py DATA_DIR"""
import sys

import numpy as np

from data import load_candles, split_frames, window_ends


def metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - true
    return {
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "R2": 1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum(),
        "MAPE_%": 100 * np.abs(err / true).mean(),
    }


if __name__ == "__main__":
    for name, part in split_frames(load_candles(sys.argv[1])).items():
        t = window_ends(part)
        close = part.close.to_numpy()
        scores = metrics(close[t + 1], close[t])
        print(f"{name:8s} n={len(t):>9,d} "
              f"close {close.min():,.0f}-{close.max():,.0f}  "
              + "  ".join(f"{k}={v:.6g}" for k, v in scores.items()))
