"""PyTorch MLP regressor for ln(IC50) prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from drug_pipeline.logging_conf import get_logger

logger = get_logger(__name__)


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPRegressor:
    """Feed-forward network with standardised inputs and target.

    Inputs and the regression target are standardised internally; saved stats
    are reapplied at inference for reproducible predictions.
    """

    name = "mlp"

    def __init__(
        self,
        hidden: tuple[int, ...] = (1024, 512, 128),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 100,
        patience: int = 12,
        seed: int = 42,
    ):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

        self.device = _device()
        self.net: _MLP | None = None
        self.in_dim: int | None = None
        # Standardisation stats (set during fit).
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0

    # ---- internal helpers ----
    def _standardize_x(self, X: np.ndarray) -> np.ndarray:
        return (X - self.x_mean) / self.x_std

    def fit(self, X: np.ndarray, y: np.ndarray, val_fraction: float = 0.1) -> "MLPRegressor":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.in_dim = X.shape[1]

        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0) + 1e-8
        self.y_mean = float(y.mean())
        self.y_std = float(y.std() + 1e-8)

        Xs = self._standardize_x(X)
        ys = (y - self.y_mean) / self.y_std

        # Train/val split for early stopping.
        n = len(Xs)
        idx = np.random.permutation(n)
        n_val = max(1, int(n * val_fraction))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        train_ds = TensorDataset(
            torch.from_numpy(Xs[tr_idx]), torch.from_numpy(ys[tr_idx])
        )
        # Drop a trailing size-1 batch (BatchNorm cannot compute stats on it),
        # but only when there is more than one full batch to keep.
        drop_last = len(tr_idx) > self.batch_size
        train_dl = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, drop_last=drop_last
        )
        x_val = torch.from_numpy(Xs[val_idx]).to(self.device)
        y_val = torch.from_numpy(ys[val_idx]).to(self.device)

        self.net = _MLP(self.in_dim, self.hidden, self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        epochs_no_improve = 0

        logger.info("Training MLP on %s (%d train / %d val)", self.device, len(tr_idx), len(val_idx))
        for epoch in range(self.max_epochs):
            self.net.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()

            self.net.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.net(x_val), y_val).item())

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch % 10 == 0 or epochs_no_improve >= self.patience:
                logger.info("  epoch %3d | val_mse(std)=%.4f", epoch, val_loss)
            if epochs_no_improve >= self.patience:
                logger.info("  early stopping at epoch %d", epoch)
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.net is not None, "Model is not trained/loaded."
        X = np.asarray(X, dtype=np.float32)
        Xs = self._standardize_x(X)
        self.net.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xs), 4096):
                xb = torch.from_numpy(Xs[i : i + 4096]).to(self.device)
                preds.append(self.net(xb).cpu().numpy())
        out = np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)
        return out * self.y_std + self.y_mean

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "in_dim": self.in_dim,
                "hidden": self.hidden,
                "dropout": self.dropout,
                "x_mean": self.x_mean,
                "x_std": self.x_std,
                "y_mean": self.y_mean,
                "y_std": self.y_std,
            },
            path,
        )
        logger.info("Saved MLP -> %s", path)

    @classmethod
    def load(cls, path: Path) -> "MLPRegressor":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(hidden=tuple(ckpt["hidden"]), dropout=ckpt["dropout"])
        obj.in_dim = ckpt["in_dim"]
        obj.x_mean = ckpt["x_mean"]
        obj.x_std = ckpt["x_std"]
        obj.y_mean = ckpt["y_mean"]
        obj.y_std = ckpt["y_std"]
        obj.net = _MLP(obj.in_dim, obj.hidden, obj.dropout).to(obj.device)
        obj.net.load_state_dict(ckpt["state_dict"])
        obj.net.eval()
        return obj
