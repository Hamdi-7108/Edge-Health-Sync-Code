from __future__ import annotations

import random
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.vae import WindowConvVAE, load_vae_checkpoint, save_vae_checkpoint, vae_loss


LABEL_NAMES = {0: "non_stress", 1: "stress"}


def set_vae_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_vae_for_class(
    x_class: np.ndarray,
    label: int,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    latent_dim: int = 16,
    beta: float = 1.0,
    seed: int = 42,
    device: str = "auto",
    checkpoint_path: str | Path | None = None,
    metadata: dict[str, object] | None = None,
) -> tuple[WindowConvVAE, list[dict[str, object]]]:
    """Train one VAE on training windows from a single class."""

    if x_class.ndim != 3:
        raise ValueError("x_class must have shape (N, channels, samples).")
    if x_class.shape[0] == 0:
        raise ValueError(f"Cannot train a VAE for empty class {label}.")

    set_vae_seed(seed)
    resolved_device = resolve_device(device)
    model = WindowConvVAE(
        input_channels=int(x_class.shape[1]),
        window_size=int(x_class.shape[2]),
        latent_dim=latent_dim,
    ).to(resolved_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_class.astype(np.float32, copy=False)).float()),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    rows: list[dict[str, object]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_reconstruction = 0.0
        total_kl = 0.0
        total_seen = 0
        for (batch_x,) in loader:
            batch_x = batch_x.to(resolved_device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mu, logvar = model(batch_x)
            loss, reconstruction_loss, kl_loss = vae_loss(reconstruction, batch_x, mu, logvar, beta=beta)
            loss.backward()
            optimizer.step()

            batch_size_seen = int(batch_x.shape[0])
            total_seen += batch_size_seen
            total_loss += float(loss.detach().cpu()) * batch_size_seen
            total_reconstruction += float(reconstruction_loss.detach().cpu()) * batch_size_seen
            total_kl += float(kl_loss.detach().cpu()) * batch_size_seen

        denom = max(1, total_seen)
        rows.append(
            {
                "label": int(label),
                "class_name": LABEL_NAMES.get(int(label), str(label)),
                "epoch": epoch,
                "loss": total_loss / denom,
                "reconstruction_loss": total_reconstruction / denom,
                "kl_loss": total_kl / denom,
                "n_train": int(x_class.shape[0]),
                "latent_dim": int(latent_dim),
                "beta": float(beta),
                "device": resolved_device,
            }
        )

    model.eval()
    if checkpoint_path is not None:
        save_vae_checkpoint(
            model,
            checkpoint_path,
            metadata={
                **(metadata or {}),
                "label": int(label),
                "class_name": LABEL_NAMES.get(int(label), str(label)),
                "n_train": int(x_class.shape[0]),
                "latent_dim": int(latent_dim),
                "beta": float(beta),
                "epochs": int(epochs),
            },
        )
    return model, rows


def train_classwise_vaes(
    x_train: np.ndarray,
    y_train: np.ndarray,
    output_dir: str | Path,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    latent_dim: int = 16,
    beta: float = 1.0,
    seed: int = 42,
    device: str = "auto",
    metadata: dict[str, object] | None = None,
) -> tuple[dict[int, Path], list[dict[str, object]]]:
    """Train one VAE per class using training-split windows only."""

    output_dir = Path(output_dir)
    checkpoint_paths: dict[int, Path] = {}
    all_rows: list[dict[str, object]] = []
    for label in sorted(int(value) for value in np.unique(y_train)):
        class_name = LABEL_NAMES.get(label, str(label))
        checkpoint_path = output_dir / "models" / f"vae_{class_name}.pt"
        _, rows = train_vae_for_class(
            x_train[y_train == label],
            label=label,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            latent_dim=latent_dim,
            beta=beta,
            seed=seed + label,
            device=device,
            checkpoint_path=checkpoint_path,
            metadata=metadata,
        )
        checkpoint_paths[label] = checkpoint_path
        all_rows.extend(rows)
    return checkpoint_paths, all_rows


def classwise_synthetic_counts(y_train: np.ndarray, ratio: float) -> dict[int, int]:
    """Allocate exactly round(N * ratio) synthetic labels using train-class proportions."""

    if ratio <= 0:
        return {}
    labels, counts = np.unique(y_train.astype(np.int64), return_counts=True)
    total = int(round(y_train.shape[0] * ratio))
    if total <= 0:
        return {int(label): 0 for label in labels}

    raw = counts.astype(np.float64) / counts.sum() * total
    allocated = np.floor(raw).astype(int)
    remainder = total - int(allocated.sum())
    if remainder > 0:
        order = np.argsort(-(raw - allocated))
        for idx in order[:remainder]:
            allocated[idx] += 1
    return {int(label): int(count) for label, count in zip(labels, allocated)}


@torch.no_grad()
def generate_vae_samples(
    checkpoint_paths: Mapping[int, str | Path],
    counts_by_label: Mapping[int, int],
    seed: int = 42,
    device: str = "auto",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Load class-wise VAE checkpoints and decode class-preserving samples."""

    resolved_device = resolve_device(device)
    set_vae_seed(seed)
    generated_x: list[np.ndarray] = []
    generated_y: list[np.ndarray] = []

    for label, count in sorted((int(label), int(count)) for label, count in counts_by_label.items()):
        if count <= 0:
            continue
        if label not in checkpoint_paths:
            raise ValueError(f"Missing VAE checkpoint for label {label}.")
        model, _ = load_vae_checkpoint(checkpoint_paths[label], map_location="cpu")
        model.to(resolved_device)
        model.eval()
        label_batches: list[np.ndarray] = []
        remaining = count
        while remaining > 0:
            current = min(batch_size, remaining)
            z = torch.randn(current, model.latent_dim, device=resolved_device)
            decoded = model.decode(z).detach().cpu().numpy().astype(np.float32)
            label_batches.append(decoded)
            remaining -= current
        x_label = np.concatenate(label_batches, axis=0)
        generated_x.append(x_label)
        generated_y.append(np.full(x_label.shape[0], label, dtype=np.int64))

    if not generated_x:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    x_synthetic = np.concatenate(generated_x, axis=0).astype(np.float32)
    y_synthetic = np.concatenate(generated_y, axis=0).astype(np.int64)
    rng = np.random.default_rng(seed)
    order = rng.permutation(y_synthetic.shape[0])
    return x_synthetic[order], y_synthetic[order]


def generate_vae_augmented_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    checkpoint_paths: Mapping[int, str | Path],
    ratio: float,
    seed: int = 42,
    device: str = "auto",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Append class-preserving VAE samples to training windows."""

    counts_by_label = classwise_synthetic_counts(y_train, ratio)
    x_synthetic, y_synthetic = generate_vae_samples(
        checkpoint_paths,
        counts_by_label,
        seed=seed,
        device=device,
        batch_size=batch_size,
    )
    if x_synthetic.ndim == 1 or x_synthetic.shape[0] == 0:
        return x_train, y_train
    return (
        np.concatenate([x_train, x_synthetic], axis=0).astype(np.float32),
        np.concatenate([y_train, y_synthetic], axis=0).astype(np.int64),
    )


def sample_vae_examples(
    x_train: np.ndarray,
    y_train: np.ndarray,
    checkpoint_paths: Mapping[int, str | Path],
    ratio: float,
    num_examples: int,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, np.ndarray]:
    """Generate VAE samples plus same-class real reference windows for visualization."""

    n_available = int(round(x_train.shape[0] * ratio))
    n_examples = min(max(0, num_examples), max(0, n_available))
    empty_x = np.empty((0, *x_train.shape[1:]), dtype=np.float32)
    if ratio <= 0 or n_examples == 0:
        return {
            "x_synthetic": empty_x,
            "x_real": empty_x.copy(),
            "y": np.empty((0,), dtype=np.int64),
            "synthetic_ratio": np.empty((0,), dtype=np.float32),
            "augmentation_method": np.empty((0,), dtype="<U16"),
            "source_window_indices": np.empty((0,), dtype=np.int64),
        }

    rng = np.random.default_rng(seed)
    labels, counts = np.unique(y_train.astype(np.int64), return_counts=True)
    sampled_labels = rng.choice(labels, size=n_examples, replace=True, p=counts / counts.sum())
    counts_by_label = {int(label): int(np.sum(sampled_labels == label)) for label in labels}
    x_synthetic, y_synthetic = generate_vae_samples(
        checkpoint_paths,
        counts_by_label,
        seed=seed,
        device=device,
        batch_size=n_examples,
    )

    source_indices = np.empty(y_synthetic.shape[0], dtype=np.int64)
    x_real = np.empty_like(x_synthetic)
    for idx, label in enumerate(y_synthetic):
        candidates = np.flatnonzero(y_train == label)
        source_idx = int(rng.choice(candidates))
        source_indices[idx] = source_idx
        x_real[idx] = x_train[source_idx]

    return {
        "x_synthetic": x_synthetic.astype(np.float32),
        "x_real": x_real.astype(np.float32),
        "y": y_synthetic.astype(np.int64),
        "synthetic_ratio": np.full(y_synthetic.shape[0], ratio, dtype=np.float32),
        "augmentation_method": np.full(y_synthetic.shape[0], "vae", dtype="<U16"),
        "source_window_indices": source_indices,
    }
