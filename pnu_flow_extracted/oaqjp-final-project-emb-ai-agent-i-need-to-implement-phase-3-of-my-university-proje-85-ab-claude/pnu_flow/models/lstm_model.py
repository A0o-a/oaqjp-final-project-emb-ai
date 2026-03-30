"""
Citations (open-source):
- PyTorch: https://pytorch.org/
- NumPy: https://numpy.org/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pnu_flow.config import MODEL_CFG


class OccupancyLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.reg_head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
        self.conf_head = nn.Sequential(nn.Linear(hidden_size, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        pred = self.reg_head(h)
        conf = self.conf_head(h)
        return pred, conf


@dataclass
class LSTMTrainer:
    hidden_size: int = MODEL_CFG.hidden_size
    num_layers: int = MODEL_CFG.num_layers
    dropout: float = MODEL_CFG.dropout
    lr: float = MODEL_CFG.learning_rate
    batch_size: int = MODEL_CFG.batch_size
    epochs: int = MODEL_CFG.epochs

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> OccupancyLSTM:
        device = torch.device("cpu")
        model = OccupancyLSTM(X_train.shape[-1], self.hidden_size, self.num_layers, self.dropout).to(device)
        ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        model.train()
        for _ in range(self.epochs):
            for xb, yb in dl:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad()
                pred, conf = model(xb)
                confidence_target = 1.0 - torch.clamp(torch.abs(pred.detach() - yb), 0.0, 1.0)
                loss = loss_fn(pred, yb) + 0.2 * loss_fn(conf, confidence_target)
                loss.backward()
                opt.step()
        return model


def predict_with_confidence(model: OccupancyLSTM, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X)
        pred, conf = model(xb)
    return pred.numpy().reshape(-1), conf.numpy().reshape(-1)


def save_model(model: OccupancyLSTM, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)


def load_model(model_path: Path, input_size: int) -> OccupancyLSTM:
    model = OccupancyLSTM(input_size, MODEL_CFG.hidden_size, MODEL_CFG.num_layers, MODEL_CFG.dropout)
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model
