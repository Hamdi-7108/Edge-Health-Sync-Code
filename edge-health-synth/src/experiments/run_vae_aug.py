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

from src.data.load_wesad import WesadFormatError, WesadNotFoundError
from src.data.preprocess import load_experiment_dataset
from src.models.baseline import train_random_forest
from src.training.evaluate import evaluate_cnn, evaluate_random_forest
from src.training.train_classifier import train_cnn_classifier
from src.training.train_vae import (
    generate_vae_augmented_training_data,
    sample_vae_examples,
    train_classwise_vaes,
)
from src.utils.config import ensure_output_dirs, make_config
from src.utils.metrics import count_parameters, flatten_metrics

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate optional class-wise VAE synthetic augmentation on WESAD windows.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--processed_path", type=Path, default=Path("data/processed/wesad_4hz_30s_50ov.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_vae"))
    parser.add_argument("--synthetic_ratios", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--label_purity_threshold", type=float, default=0.8)
    parser.add_argument("--max_duration_mismatch_seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vae_epochs", type=int, default=20)
    parser.add_argument("--vae_batch_size", type=int, default=64)
    parser.add_argument("--vae_learning_rate", type=float, default=1e-3)
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--models", choices=["rf", "cnn", "both"], default="both")
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--num_synthetic_examples", type=int, default=24)
    parser.add_argument("--force_preprocess", action="store_true")
    return parser.parse_args()


def _evaluate_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    dataset: object,
    config: object,
    args: argparse.Namespace,
    prefix: dict[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if args.models in {"rf", "both"}:
        LOGGER.info("Training Random Forest for %s", prefix)
        rf_model = train_random_forest(
            x_train,
            y_train,
            n_estimators=config.rf_estimators,
            random_seed=config.random_seed,
            n_jobs=args.rf_n_jobs,
        )
        metrics = evaluate_random_forest(rf_model, dataset.x_test, dataset.y_test)
        rows.append({"model": "random_forest", **prefix, **flatten_metrics(metrics)})
    if args.models in {"cnn", "both"}:
        LOGGER.info("Training Compact CNN for %s", prefix)
        cnn_model = train_cnn_classifier(
            x_train,
            y_train,
            dataset.x_val,
            dataset.y_val,
            epochs=args.cnn_epochs,
            batch_size=config.cnn_batch_size,
            learning_rate=config.cnn_learning_rate,
            random_seed=config.random_seed,
            device="cpu",
        )
        metrics = evaluate_cnn(cnn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
        rows.append(
            {
                "model": "compact_cnn",
                "parameter_count": count_parameters(cnn_model),
                **prefix,
                **flatten_metrics(metrics),
            }
        )
    return rows


def _save_vae_examples(
    examples: dict[str, np.ndarray],
    channel_names: list[str],
    target_hz: float,
    output_dir: Path,
) -> Path | None:
    if examples["x_synthetic"].shape[0] == 0:
        return None
    output_path = output_dir / "synthetic" / "vae_examples.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **examples,
        labels=examples["y"],
        channel_names=np.asarray(channel_names),
        modality_names=np.asarray(channel_names),
        target_hz=np.asarray(target_hz),
        source_split=np.asarray("train"),
    )
    return output_path


def _plot_vae_examples(
    examples: dict[str, np.ndarray],
    channel_names: list[str],
    target_hz: float,
    output_path: Path,
) -> Path | None:
    if examples["x_synthetic"].shape[0] == 0:
        return None

    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_real = examples["x_real"][0]
    x_synthetic = examples["x_synthetic"][0]
    time_axis = np.arange(x_synthetic.shape[1]) / target_hz if target_hz else np.arange(x_synthetic.shape[1])
    n_channels = min(x_synthetic.shape[0], len(channel_names))
    fig, axes = plt.subplots(n_channels, 1, figsize=(8, 1.4 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes]
    for channel_idx, axis in enumerate(axes):
        axis.plot(time_axis, x_real[channel_idx], label="Real reference", linewidth=1.0)
        axis.plot(time_axis, x_synthetic[channel_idx], label="VAE synthetic", linewidth=1.0)
        axis.set_ylabel(channel_names[channel_idx], rotation=0, ha="right", va="center")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Seconds")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = make_config(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        target_hz=args.target_hz,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        label_purity_threshold=args.label_purity_threshold,
        max_duration_mismatch_seconds=args.max_duration_mismatch_seconds,
        random_seed=args.seed,
    )
    ensure_output_dirs(config.output_dir)
    (config.output_dir / "synthetic").mkdir(parents=True, exist_ok=True)

    try:
        dataset = load_experiment_dataset(config, processed_path=args.processed_path, force=args.force_preprocess)
    except (WesadNotFoundError, WesadFormatError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    LOGGER.info(
        "Loaded processed data: train=%s val=%s test=%s channels=%s",
        dataset.x_train.shape,
        dataset.x_val.shape,
        dataset.x_test.shape,
        dataset.channel_names,
    )
    checkpoint_paths, loss_rows = train_classwise_vaes(
        dataset.x_train,
        dataset.y_train,
        output_dir=config.output_dir,
        epochs=args.vae_epochs,
        batch_size=args.vae_batch_size,
        learning_rate=args.vae_learning_rate,
        latent_dim=args.latent_dim,
        beta=args.beta,
        seed=config.random_seed,
        device=args.device,
        metadata={
            "channel_names": dataset.channel_names,
            "target_hz": dataset.target_hz,
            "window_samples": int(dataset.x_train.shape[2]),
            "source_split": "train",
        },
    )
    losses_path = config.output_dir / "tables" / "vae_training_losses.csv"
    pd.DataFrame(loss_rows).to_csv(losses_path, index=False)
    LOGGER.info("Saved VAE training losses to %s", losses_path)

    rows: list[dict[str, object]] = []
    common_prefix = {
        "latent_dim": int(args.latent_dim),
        "beta": float(args.beta),
        "vae_epochs": int(args.vae_epochs),
    }
    rows.extend(
        _evaluate_models(
            dataset.x_train,
            dataset.y_train,
            dataset,
            config,
            args,
            {
                "synthetic_method": "real_only",
                "synthetic_ratio": 0.0,
                "n_train": int(dataset.x_train.shape[0]),
                **common_prefix,
            },
        )
    )

    for ratio in args.synthetic_ratios:
        LOGGER.info("Generating VAE-augmented training data for ratio %.2f", ratio)
        x_aug, y_aug = generate_vae_augmented_training_data(
            dataset.x_train,
            dataset.y_train,
            checkpoint_paths,
            ratio=ratio,
            seed=config.random_seed + int(ratio * 1000),
            device=args.device,
        )
        rows.extend(
            _evaluate_models(
                x_aug,
                y_aug,
                dataset,
                config,
                args,
                {
                    "synthetic_method": "vae",
                    "synthetic_ratio": float(ratio),
                    "n_train": int(x_aug.shape[0]),
                    **common_prefix,
                },
            )
        )

    metrics_path = config.output_dir / "tables" / "vae_aug_metrics.csv"
    metrics_json_path = config.output_dir / "tables" / "vae_aug_metrics.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(metrics_path, index=False)
    metrics_json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    LOGGER.info("Saved VAE augmentation metrics to %s", metrics_path)

    example_ratio = max([ratio for ratio in args.synthetic_ratios if ratio > 0], default=0.0)
    examples = sample_vae_examples(
        dataset.x_train,
        dataset.y_train,
        checkpoint_paths,
        ratio=example_ratio,
        num_examples=args.num_synthetic_examples,
        seed=config.random_seed + 909,
        device=args.device,
    )
    examples_path = _save_vae_examples(examples, dataset.channel_names, dataset.target_hz, config.output_dir)
    if examples_path:
        LOGGER.info("Saved VAE synthetic examples to %s", examples_path)
        figure_path = _plot_vae_examples(
            examples,
            dataset.channel_names,
            dataset.target_hz,
            config.output_dir / "figures" / "vae_real_vs_synthetic_examples.png",
        )
        if figure_path:
            LOGGER.info("Saved VAE example figure to %s", figure_path)
    else:
        LOGGER.warning("No VAE examples were saved. Use positive ratios and --num_synthetic_examples > 0.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
