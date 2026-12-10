from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class CompactCNN(nn.Module):
    """Small 1D CNN for edge-friendly multimodal time-series classification."""

    def __init__(self, input_channels: int, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def save_cnn_checkpoint(
    model: CompactCNN,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_channels": model.features[0].in_channels,
            "metadata": metadata or {},
        },
        path,
    )


def load_cnn_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[CompactCNN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location)
    model = CompactCNN(input_channels=int(checkpoint["input_channels"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})

