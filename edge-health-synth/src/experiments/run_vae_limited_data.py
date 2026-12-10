from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.utils.runtime import configure_headless_runtime

configure_headless_runtime()

import numpy as np
import pandas as pd

from src.data.preprocess import load_processed
from src.models.augment import same_class_mixup
from src.training.evaluate import evaluate_cnn
from src.training.train_classifier import train_cnn_classifier
from src.training.train_vae import generate_vae_augmented_training_data, train_classwise_vaes
from src.utils.config import PipelineConfig
from src.utils.metrics import count_parameters, flatten_metrics

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a narrow fixed-split Compact CNN limited-data comparison for real-only, mixup, and VAE augmentation."
    )
    parser.add_argument("--processed_path", type=Path, default=Path("data/processed/wesad_4hz_30s_50ov.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_vae_limited"))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--vae_epochs", type=int, default=20)
    parser.add_argument("--vae_batch_size", type=int, default=64)
    parser.add_argument("--vae_learning_rate", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--mixup_ratio", type=float, default=1.0)
    parser.add_argument("--vae_ratio", type=float, default=1.0)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _stratified_fraction_indices(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for label in np.unique(y):
        label_indices = np.flatnonzero(y == label)
        n_keep = max(1, int(round(label_indices.size * fraction)))
        selected.append(rng.choice(label_indices, size=n_keep, replace=False))
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices


def _mixup_training_data(x_train: np.ndarray, y_train: np.ndarray, ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if ratio <= 0:
        return x_train, y_train
    rng = np.random.default_rng(seed)
    n_augmented = int(round(x_train.shape[0] * ratio))
    indices = rng.choice(x_train.shape[0], size=n_augmented, replace=True)
    x_seed = x_train[indices].copy()
    y_seed = y_train[indices].copy()
    x_aug, y_aug = same_class_mixup(x_seed, y_seed, rng)
    return (
        np.concatenate([x_train, x_aug.astype(np.float32)], axis=0),
        np.concatenate([y_train, y_aug.astype(np.int64)], axis=0),
    )


def _evaluate_cnn_strategy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    dataset: object,
    config: PipelineConfig,
    seed: int,
    prefix: dict[str, object],
    epochs: int,
) -> dict[str, object]:
    model = train_cnn_classifier(
        x_train,
        y_train,
        dataset.x_val,
        dataset.y_val,
        epochs=epochs,
        batch_size=config.cnn_batch_size,
        learning_rate=config.cnn_learning_rate,
        random_seed=seed,
        device="cpu",
    )
    metrics = evaluate_cnn(model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
    return {
        "model": "compact_cnn",
        "parameter_count": count_parameters(model),
        **prefix,
        **flatten_metrics(metrics),
    }


def _fraction_label(fraction: float) -> str:
    return f"{fraction:.2f}".replace(".", "p")


def _write_outputs(rows: list[dict[str, object]], output_dir: Path) -> None:
    table_path = output_dir / "tables" / "vae_limited_data_metrics.csv"
    json_path = output_dir / "tables" / "vae_limited_data_metrics.json"
    frame = pd.DataFrame(rows)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    _plot_f1_vs_fraction(frame, output_dir / "figures" / "vae_limited_data_f1.png")
    _plot_f1_vs_fraction(frame, output_dir / "figures" / "vae_limited_data_f1.pdf")


def _plot_f1_vs_fraction(frame: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6.6, 4.0))
    for strategy, group in frame.groupby("training_strategy"):
        ordered = group.sort_values("real_fraction")
        label = {
            "real_only": "Real-only",
            "same_class_mixup": "Same-class mixup",
            "vae_augmentation": "VAE augmentation",
        }.get(str(strategy), str(strategy))
        plt.plot(ordered["real_fraction"] * 100.0, ordered["f1"], marker="o", linewidth=1.8, label=label)
    plt.xlabel("Real training data used (%)")
    plt.ylabel("Test F1-score")
    plt.title("Compact CNN limited-data augmentation support")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    metrics_path = args.output_dir / "tables" / "vae_limited_data_metrics.csv"
    if not args.overwrite and metrics_path.exists():
        LOGGER.error("Output already exists under %s. Use --overwrite to replace it.", args.output_dir)
        return 1

    dataset = load_processed(args.processed_path)
    config = PipelineConfig(random_seed=args.seed)
    rows: list[dict[str, object]] = []

    for fraction in args.fractions:
        LOGGER.info("Running VAE limited-data fraction %.2f", fraction)
        subset_seed = args.seed + int(fraction * 1000)
        indices = _stratified_fraction_indices(dataset.y_train, fraction, subset_seed)
        x_limited = dataset.x_train[indices]
        y_limited = dataset.y_train[indices]
        common_prefix = {
            "real_fraction": float(fraction),
            "n_real_train": int(x_limited.shape[0]),
            "latent_dim": int(args.latent_dim),
            "beta": float(args.beta),
            "vae_epochs": int(args.vae_epochs),
            "seed": int(args.seed),
            "processed_path": str(args.processed_path),
        }

        rows.append(
            _evaluate_cnn_strategy(
                x_limited,
                y_limited,
                dataset,
                config,
                args.seed,
                {
                    **common_prefix,
                    "training_strategy": "real_only",
                    "synthetic_ratio": 0.0,
                    "n_train": int(x_limited.shape[0]),
                },
                args.cnn_epochs,
            )
        )

        x_mixup, y_mixup = _mixup_training_data(x_limited, y_limited, args.mixup_ratio, subset_seed + 100)
        rows.append(
            _evaluate_cnn_strategy(
                x_mixup,
                y_mixup,
                dataset,
                config,
                args.seed,
                {
                    **common_prefix,
                    "training_strategy": "same_class_mixup",
                    "synthetic_ratio": float(args.mixup_ratio),
                    "n_train": int(x_mixup.shape[0]),
                },
                args.cnn_epochs,
            )
        )

        fraction_dir = args.output_dir / f"fraction_{_fraction_label(fraction)}"
        checkpoint_paths, loss_rows = train_classwise_vaes(
            x_limited,
            y_limited,
            output_dir=fraction_dir,
            epochs=args.vae_epochs,
            batch_size=args.vae_batch_size,
            learning_rate=args.vae_learning_rate,
            latent_dim=args.latent_dim,
            beta=args.beta,
            seed=subset_seed,
            device=args.device,
            metadata={
                "channel_names": dataset.channel_names,
                "target_hz": dataset.target_hz,
                "window_samples": int(dataset.x_train.shape[2]),
                "source_split": "train_subset",
                "real_fraction": float(fraction),
                "n_real_train": int(x_limited.shape[0]),
            },
        )
        loss_path = fraction_dir / "tables" / "vae_training_losses.csv"
        loss_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(loss_rows).to_csv(loss_path, index=False)

        x_vae, y_vae = generate_vae_augmented_training_data(
            x_limited,
            y_limited,
            checkpoint_paths,
            ratio=args.vae_ratio,
            seed=subset_seed + int(args.vae_ratio * 1000),
            device=args.device,
        )
        rows.append(
            _evaluate_cnn_strategy(
                x_vae,
                y_vae,
                dataset,
                config,
                args.seed,
                {
                    **common_prefix,
                    "training_strategy": "vae_augmentation",
                    "synthetic_ratio": float(args.vae_ratio),
                    "n_train": int(x_vae.shape[0]),
                },
                args.cnn_epochs,
            )
        )

    _write_outputs(rows, args.output_dir)
    LOGGER.info("Saved VAE limited-data support outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
