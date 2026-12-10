from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.baseline import predict_random_forest
from src.utils.metrics import compute_classification_metrics


def evaluate_random_forest(model: object, x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    predictions, probabilities = predict_random_forest(model, x)
    return compute_classification_metrics(y, predictions, probabilities)


@torch.no_grad()
def predict_cnn(
    model: torch.nn.Module,
    x: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device)
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x).float()), batch_size=batch_size)
    probabilities: list[np.ndarray] = []
    for (batch_x,) in loader:
        logits = model(batch_x.to(device))
        batch_probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        probabilities.append(batch_probabilities)
    scores = np.concatenate(probabilities, axis=0)
    return (scores >= 0.5).astype(np.int64), scores


def evaluate_cnn(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> dict[str, object]:
    predictions, probabilities = predict_cnn(model, x, batch_size=batch_size, device=device)
    return compute_classification_metrics(y, predictions, probabilities)


def evaluate_tcn(
    model: torch.nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> dict[str, object]:
    predictions, probabilities = predict_cnn(model, x, batch_size=batch_size, device=device)
    return compute_classification_metrics(y, predictions, probabilities)
