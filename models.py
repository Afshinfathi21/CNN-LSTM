"""1D CNN, LSTM and CNN-LSTM. Input is (batch, seq_len, features)."""
import torch
from torch import nn


def head(width: int) -> nn.Module:
    out = nn.Linear(width, 1)
    # Start at zero: a relative-target model then begins at the naive baseline.
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return out


def conv_block(n_features: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv1d(n_features, 32, 5, padding=2), nn.ReLU(),
        nn.Conv1d(32, 64, 5, padding=4, dilation=2), nn.ReLU(),
    )


class CNN(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.conv = conv_block(n_features)
        self.out = head(128)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        h = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
        return self.out(h).squeeze(1)


class LSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.1)
        self.out = head(64)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1]).squeeze(1)


class CNNLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.conv = conv_block(n_features)
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.out = head(64)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.out(h[:, -1]).squeeze(1)


MODELS = {"cnn": CNN, "lstm": LSTM, "cnn_lstm": CNNLSTM}
