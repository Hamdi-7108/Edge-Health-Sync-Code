from __future__ import annotations

import random
from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.cnn import CompactCNN
from src.models.tcn import CompactTCN
from src.training.evaluate import predict_cnn


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_cnn_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    random_seed: int = 42,
    device: str = "cpu",
) -> CompactCNN:
    model = CompactCNN(input_channels=x_train.shape[1])
    return _train_torch_classifier(
        model,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_seed=random_seed,
        device=device,
    )


def train_tcn_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    random_seed: int = 42,
    device: str = "cpu",
) -> CompactTCN:
    model = CompactTCN(input_channels=x_train.shape[1])
    return _train_torch_classifier(
        model,
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_seed=random_seed,
        device=device,
    )


def _train_torch_classifier(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    random_seed: int,
    device: str,
) -> nn.Module:
    set_random_seed(random_seed)
    model = model.to(device)
    class_counts = np.bincount(y_train, minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / np.maximum(class_counts, 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).long()),
        batch_size=batch_size,
        shuffle=True,
    )
    best_state = deepcopy(model.state_dict())
    best_f1 = -1.0

    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            optimizer.step()

        val_predictions, _ = predict_cnn(model, x_val, batch_size=batch_size, device=device)
        val_f1 = f1_score(y_val, val_predictions, zero_division=0)
        if val_f1 > best_f1:
            best_f1 = float(val_f1)
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model
