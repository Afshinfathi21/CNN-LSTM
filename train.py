"""Train one configuration, or the whole raw-OHLCV grid with --all.

python train.py DATA_DIR --model lstm --seq-len 50 --target relative --stride 5
"""
import argparse
import itertools
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from data import Scaler, features, load_candles, split_frames, target, window_ends
from models import MODELS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - true
    return {
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "R2": 1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum(),
        "MAPE_%": 100 * np.abs(err / true).mean(),
    }


def get_batch(x, t, offsets, norm):
    """x: all rows of one split; t: last index of each window in the batch."""
    w = x[t[:, None] + offsets]
    if norm == "window":  # prices relative to the window's last close
        last = w[:, -1:, 3:4]
        price = (w[:, :, :4] / last - 1) * 100
        vol = w[:, :, 4:] - w[:, :, 4:].mean(dim=1, keepdim=True)
        w = torch.cat([price, vol], dim=2)
    return w.float()


def prepare(parts, args, device):
    train = parts["train"]
    x_scaler = Scaler(features(train))
    y_scaler = Scaler(target(train, window_ends(train), args.target))
    out = {}
    for name in ("train", "val", "test"):
        part = parts[name]
        t = window_ends(part)
        x = features(part)
        if args.norm == "global":
            x = x_scaler.transform(x)
        close = part.close.to_numpy()
        out[name] = {
            # float64 so window normalisation keeps small price moves
            "x": torch.tensor(x, dtype=torch.float64, device=device),
            "t": torch.tensor(t, device=device),
            "y": torch.tensor(y_scaler.transform(target(part, t, args.target)),
                              dtype=torch.float32, device=device),
            "close": close[t],
            "next": close[t + 1],
            "time": part.timestamp.to_numpy()[t + 1],
        }
    return out, y_scaler


@torch.no_grad()
def predict(model, split, offsets, y_scaler, args):
    model.eval()
    preds = [model(get_batch(split["x"], t, offsets, args.norm)).cpu()
             for t in split["t"].split(4096)]
    y = y_scaler.inverse(torch.cat(preds).numpy().astype("float64"))
    return y if args.target == "absolute" else split["close"] * (1 + y)


def plots(folder, history, split, pred):
    fig, ax = plt.subplots(4, 1, figsize=(11, 14))
    ax[0].plot(history["train"], label="train")
    ax[0].plot(history["val"], label="validation")
    ax[0].set_title("Loss (Huber, scaled target)")
    ax[0].legend()
    n = slice(0, 500)
    ax[1].plot(split["time"][n], split["next"][n], label="actual")
    ax[1].plot(split["time"][n], pred[n], label="predicted")
    ax[1].set_title("Test: first 500 candles")
    ax[1].legend()
    err = pred - split["next"]
    ax[2].plot(split["time"][::100], err[::100])
    ax[2].set_title("Test error over time (every 100th candle)")
    ax[3].hist(err, bins=200)
    ax[3].set_yscale("log")
    ax[3].set_title("Test error distribution")
    fig.tight_layout()
    fig.savefig(folder / "plots.png", dpi=110)
    plt.close(fig)


def plot_predicted(folder, split, pred):
    """Save the test predictions and draw only the predicted close."""
    out = pd.DataFrame({"timestamp": split["time"], "predicted_close": pred})
    out.to_csv(folder / "test_predictions.csv", index=False)

    # Put missing minutes back as blanks, so gaps are not joined by a line.
    series = out.set_index("timestamp").predicted_close.asfreq("1min")
    fig, ax = plt.subplots(2, 1, figsize=(16, 10))
    ax[0].plot(series.index, series, linewidth=0.6)
    ax[0].set_title("2026: predicted close")
    last = series.tail(240)
    ax[1].plot(last.index, last, ".-")
    ax[1].set_title("Last 240 minutes: predicted close")
    fig.tight_layout()
    fig.savefig(folder / "predicted_close.png", dpi=120)
    plt.close(fig)


def run(parts, args) -> dict:
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = f"{args.model}_L{args.seq_len}_{args.target}_{args.norm}_s{args.seed}"
    folder = Path(args.out) / name
    folder.mkdir(parents=True, exist_ok=True)

    data, y_scaler = prepare(parts, args, device)
    offsets = torch.arange(-args.seq_len + 1, 1, device=device)
    model = MODELS[args.model](5).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss()

    train, val = data["train"], data["val"]
    keep = torch.arange(0, len(train["t"]), args.stride, device=device)
    history = {"train": [], "val": []}
    best, best_epoch = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = keep[torch.randperm(len(keep), device=device)]  # train only
        total = 0.0
        for i in order.split(args.batch):
            opt.zero_grad()
            out = model(get_batch(train["x"], train["t"][i], offsets, args.norm))
            loss = loss_fn(out, train["y"][i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(i)

        pred = predict(model, val, offsets, y_scaler, args)
        mae = np.abs(pred - val["next"]).mean()
        scaled = pred if args.target == "absolute" else pred / val["close"] - 1
        val_loss = loss_fn(torch.tensor(y_scaler.transform(scaled), dtype=torch.float32),
                           val["y"].cpu()).item()
        history["train"].append(total / len(keep))
        history["val"].append(val_loss)
        sched.step(mae)
        print(f"{name} epoch {epoch}: train_loss={total / len(keep):.5f} "
              f"val_loss={val_loss:.5f} val_MAE={mae:.4f}", flush=True)

        if mae < best:
            best, best_epoch = mae, epoch
            torch.save(model.state_dict(), folder / "best.pt")
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(folder / "best.pt", map_location=device))
    row = {"run": name, "model": args.model, "seq_len": args.seq_len,
           "target": args.target, "norm": args.norm, "seed": args.seed,
           "stride": args.stride, "best_epoch": best_epoch}
    for split_name in ("val", "test"):
        split = data[split_name]
        pred = predict(model, split, offsets, y_scaler, args)
        scores = metrics(split["next"], pred)
        base = metrics(split["next"], split["close"])
        row.update({f"{split_name}_{k}": v for k, v in scores.items()})
        # Above 0 means better than the naive baseline.
        row[f"{split_name}_skill_%"] = 100 * (1 - scores["MAE"] / base["MAE"])
    plots(folder, history, data["test"], pred)
    plot_predicted(folder, data["test"], pred)

    results = Path(args.out) / "results.csv"
    pd.DataFrame([row]).to_csv(results, mode="a", header=not results.exists(), index=False)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--model", choices=MODELS, default="lstm")
    p.add_argument("--seq-len", type=int, choices=[20, 50, 100, 200], default=50)
    p.add_argument("--target", choices=["absolute", "relative"], default="relative")
    p.add_argument("--norm", choices=["global", "window"], default="global")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs")
    p.add_argument("--all", action="store_true", help="3 models x 4 lengths x 2 targets")
    args = p.parse_args()
    if args.norm == "window" and args.target == "absolute":
        p.error("window normalisation removes the price level; use --target relative")

    parts = split_frames(load_candles(args.data_dir))
    if not args.all:
        print(pd.Series(run(parts, args)).to_string())
        return
    for model, seq_len, tgt in itertools.product(
            MODELS, [20, 50, 100, 200], ["absolute", "relative"]):
        if args.norm == "window" and tgt == "absolute":
            continue
        args.model, args.seq_len, args.target = model, seq_len, tgt
        run(parts, args)


if __name__ == "__main__":
    main()
