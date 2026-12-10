from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class WindowConvVAE(nn.Module):
    """Compact 1D convolutional VAE for normalized wearable windows."""

    def __init__(
        self,
        input_channels: int = 6,
        window_size: int = 120,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        if window_size % 8 != 0:
            raise ValueError("WindowConvVAE expects window_size to be divisible by 8.")
        self.input_channels = int(input_channels)
        self.window_size = int(window_size)
        self.latent_dim = int(latent_dim)
        self.encoded_size = self.window_size // 8

        self.encoder = nn.Sequential(
            nn.Conv1d(self.input_channels, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        flattened = 64 * self.encoded_size
        self.fc_mu = nn.Linear(flattened, self.latent_dim)
        self.fc_logvar = nn.Linear(flattened, self.latent_dim)
        self.decoder_input = nn.Linear(self.latent_dim, flattened)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, self.encoded_size)),
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(16, self.input_channels, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(x)
        return self.fc_mu(encoded), self.fc_logvar(encoded)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.decoder_input(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return total VAE loss, reconstruction loss, and KL loss."""

    reconstruction_loss = F.mse_loss(reconstruction, target, reduction="mean")
    kl_loss = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    total = reconstruction_loss + float(beta) * kl_loss
    return total, reconstruction_loss, kl_loss


def save_vae_checkpoint(
    model: WindowConvVAE,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "input_channels": model.input_channels,
            "window_size": model.window_size,
            "latent_dim": model.latent_dim,
            "metadata": metadata or {},
        },
        path,
    )


def load_vae_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[WindowConvVAE, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=map_location)
    model = WindowConvVAE(
        input_channels=int(checkpoint["input_channels"]),
        window_size=int(checkpoint["window_size"]),
        latent_dim=int(checkpoint["latent_dim"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})
