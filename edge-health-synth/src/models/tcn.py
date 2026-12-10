from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn


class TemporalResidualBlock(nn.Module):
    """Small residual dilated-convolution block for temporal wearable windows."""

    def __init__(self, input_channels: int, output_channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("TemporalResidualBlock expects an odd kernel_size to preserve sequence length.")
        padding = dilation * (kernel_size - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size=kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(output_channels, output_channels, kernel_size=kernel_size, padding=padding, dilation=dilation),
            nn.BatchNorm1d(output_channels),
        )
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.block(x) + self.residual(x))


class CompactTCN(nn.Module):
    """Lightweight TCN classifier for edge-oriented multimodal stress recognition."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int = 2,
        channels: Sequence[int] = (16, 16, 24),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("CompactTCN requires at least one temporal block.")
        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.channels = tuple(int(channel) for channel in channels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        blocks: list[nn.Module] = []
        in_channels = self.input_channels
        for idx, out_channels in enumerate(self.channels):
            blocks.append(
                TemporalResidualBlock(
                    input_channels=in_channels,
                    output_channels=out_channels,
                    kernel_size=self.kernel_size,
                    dilation=2**idx,
                    dropout=self.dropout,
                )
            )
            in_channels = out_channels

        self.temporal = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(self.dropout),
            nn.Linear(self.channels[-1], self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.temporal(x))


def save_tcn_checkpoint(
    model: CompactTCN,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_channels": model.input_channels,
            "num_classes": model.num_classes,
            "channels": model.channels,
            "kernel_size": model.kernel_size,
            "dropout": model.dropout,
            "metadata": metadata or {},
        },
        path,
    )


def load_tcn_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[CompactTCN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location)
    model = CompactTCN(
        input_channels=int(checkpoint["input_channels"]),
        num_classes=int(checkpoint.get("num_classes", 2)),
        channels=tuple(int(channel) for channel in checkpoint.get("channels", (16, 16, 24))),
        kernel_size=int(checkpoint.get("kernel_size", 3)),
        dropout=float(checkpoint.get("dropout", 0.1)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})
