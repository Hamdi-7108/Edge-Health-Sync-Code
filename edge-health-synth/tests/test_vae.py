from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import torch

from src.models.vae import WindowConvVAE, vae_loss
from src.training.train_vae import (
    classwise_synthetic_counts,
    generate_vae_augmented_training_data,
    generate_vae_samples,
    sample_vae_examples,
    train_classwise_vaes,
)


def _dummy_windows(n_per_class: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    x0 = rng.normal(-0.2, 0.4, size=(n_per_class, 6, 120)).astype(np.float32)
    x1 = rng.normal(0.2, 0.4, size=(n_per_class, 6, 120)).astype(np.float32)
    x = np.concatenate([x0, x1], axis=0)
    y = np.asarray([0] * n_per_class + [1] * n_per_class, dtype=np.int64)
    return x, y


def test_vae_forward_shape_and_loss_are_finite() -> None:
    model = WindowConvVAE(input_channels=6, window_size=120, latent_dim=8)
    x = torch.randn(4, 6, 120)

    reconstruction, mu, logvar = model(x)
    loss, reconstruction_loss, kl_loss = vae_loss(reconstruction, x, mu, logvar, beta=0.5)

    assert reconstruction.shape == x.shape
    assert mu.shape == (4, 8)
    assert logvar.shape == (4, 8)
    assert torch.isfinite(loss)
    assert torch.isfinite(reconstruction_loss)
    assert torch.isfinite(kl_loss)


def test_classwise_vae_generation_shapes_and_labels(tmp_path: Path) -> None:
    x, y = _dummy_windows()
    checkpoint_paths, loss_rows = train_classwise_vaes(
        x,
        y,
        output_dir=tmp_path,
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        latent_dim=4,
        beta=0.1,
        seed=7,
        device="cpu",
    )
    counts = classwise_synthetic_counts(y, ratio=0.5)
    x_synthetic, y_synthetic = generate_vae_samples(checkpoint_paths, counts, seed=11, device="cpu", batch_size=4)

    assert set(checkpoint_paths) == {0, 1}
    assert all(path.exists() for path in checkpoint_paths.values())
    assert {row["label"] for row in loss_rows} == {0, 1}
    assert x_synthetic.shape == (8, 6, 120)
    assert y_synthetic.shape == (8,)
    assert int(np.sum(y_synthetic == 0)) == counts[0]
    assert int(np.sum(y_synthetic == 1)) == counts[1]


def test_vae_augmented_training_data_and_examples_preserve_labels(tmp_path: Path) -> None:
    x, y = _dummy_windows()
    checkpoint_paths, _ = train_classwise_vaes(
        x,
        y,
        output_dir=tmp_path,
        epochs=1,
        batch_size=4,
        latent_dim=4,
        beta=0.1,
        seed=19,
        device="cpu",
    )

    x_aug, y_aug = generate_vae_augmented_training_data(x, y, checkpoint_paths, ratio=0.25, seed=23, device="cpu")
    examples = sample_vae_examples(x, y, checkpoint_paths, ratio=0.5, num_examples=6, seed=29, device="cpu")

    assert x_aug.shape == (20, 6, 120)
    assert y_aug.shape == (20,)
    assert int(np.sum(y_aug == 0)) == 10
    assert int(np.sum(y_aug == 1)) == 10
    assert examples["x_synthetic"].shape == (6, 6, 120)
    assert examples["x_real"].shape == (6, 6, 120)
    assert set(examples["y"].tolist()).issubset({0, 1})
    assert set(examples["augmentation_method"].astype(str).tolist()) == {"vae"}


def test_run_vae_aug_import_does_not_execute_experiment() -> None:
    module = importlib.import_module("src.experiments.run_vae_aug")

    assert hasattr(module, "main")
    assert hasattr(module, "parse_args")


def test_vae_support_scripts_import_without_running() -> None:
    for module_name in (
        "src.experiments.run_rf_vae_repeated_seeds",
        "src.experiments.run_vae_limited_data",
    ):
        module = importlib.import_module(module_name)

        assert hasattr(module, "main")
        assert hasattr(module, "parse_args")
