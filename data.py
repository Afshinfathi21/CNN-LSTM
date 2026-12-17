"""Load 1m candles, validate them, split chronologically and build windows."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

COLS = ["open", "high", "low", "close", "volume"]
# [start, end). The last 3 months of 2025 only decide when to stop training.
SPLITS = {
    "train": ("2022-01-01", "2025-10-01"),
    "val": ("2025-10-01", "2026-01-01"),
    "test": ("2026-01-01", "2027-01-01"),
}
MAX_LEN = 200  # every sequence length is scored on the same target candles


def load_candles(data_dir: str) -> pd.DataFrame:
    files = sorted(Path(data_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {data_dir}")
    df = pd.concat(
        [pd.read_parquet(f, columns=["timestamp", *COLS]) for f in files],
        ignore_index=True,
    )
    df[COLS] = df[COLS].apply(pd.to_numeric).astype("float64")  # stored as text
    df = df.sort_values("timestamp").reset_index(drop=True)

    if df.timestamp.duplicated().any():
        raise ValueError("Duplicate timestamps")
    if not np.isfinite(df[COLS].to_numpy()).all():
        raise ValueError("Missing or infinite values")
    bad = (
        (df.high < df[["open", "close"]].max(axis=1))
        | (df.low > df[["open", "close"]].min(axis=1))
        | (df.low <= 0)
        | (df.volume < 0)
    )
    if bad.any():
        raise ValueError(f"{bad.sum()} invalid OHLCV rows")
    return df


def window_ends(df: pd.DataFrame) -> np.ndarray:
    """Indices t where t-MAX_LEN+1 .. t+1 are consecutive minutes."""
    broken = df.timestamp.diff() != pd.Timedelta("1min")
    segment = broken.cumsum().to_numpy()
    t = np.arange(MAX_LEN - 1, len(df) - 1)
    return t[segment[t - MAX_LEN + 1] == segment[t + 1]]


def split_frames(df: pd.DataFrame) -> dict:
    # Windows are built inside each split, so none crosses a boundary.
    day = df.timestamp.dt.strftime("%Y-%m-%d")
    return {
        name: df[(day >= start) & (day < end)].reset_index(drop=True)
        for name, (start, end) in SPLITS.items()
    }


def features(df: pd.DataFrame) -> np.ndarray:
    x = df[COLS].to_numpy(copy=True)
    x[:, 4] = np.log1p(x[:, 4])  # volume is very heavy-tailed
    return x


def target(df: pd.DataFrame, t: np.ndarray, mode: str) -> np.ndarray:
    close = df.close.to_numpy()
    if mode == "absolute":
        return close[t + 1]
    return close[t + 1] / close[t] - 1


class Scaler:
    """Standardisation; fit on training data only."""

    def __init__(self, train: np.ndarray):
        self.mean, self.std = train.mean(axis=0), train.std(axis=0)

    def transform(self, a):
        return (a - self.mean) / self.std

    def inverse(self, a):
        return a * self.std + self.mean


class Windows(Dataset):
    def __init__(self, x, y, t, seq_len):
        self.x = torch.from_numpy(x.astype("float32"))
        self.y = torch.from_numpy(y.astype("float32"))
        self.t, self.seq_len = t, seq_len

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        end = self.t[i] + 1
        return self.x[end - self.seq_len:end], self.y[i]
