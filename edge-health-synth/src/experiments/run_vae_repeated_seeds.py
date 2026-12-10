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
        description="Run a narrow repeated-seed Compact CNN comparison for real-only, mixup, and VAE augmentation."
    )
    parser.add_argument("--processed_path", type=Path, default=Path("data/processed/wesad_4hz_30s_50ov.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_vae_repeated"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--vae_epochs", type=int, default=20)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--mixup_ratio", type=float, default=1.0)
    parser.add_argument("--vae_ratio", type=float, default=1.0)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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


def _evaluate_strategy(
    x_train: np.ndarray,
    y_train: np.ndarray,
    dataset: object,
    config: PipelineConfig,
    seed: int,
    strategy: str,
    ratio: float,
    cnn_epochs: int,
) -> dict[str, object]:
    model = train_cnn_classifier(
        x_train,
        y_train,
        dataset.x_val,
        dataset.y_val,
        epochs=cnn_epochs,
        batch_size=config.cnn_batch_size,
        learning_rate=config.cnn_learning_rate,
        random_seed=seed,
        device="cpu",
    )
    metrics = evaluate_cnn(model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
    return {
        "seed": seed,
        "model": "compact_cnn",
        "training_strategy": strategy,
        "ratio": ratio,
        "n_train": int(x_train.shape[0]),
        "parameter_count": count_parameters(model),
        **flatten_metrics(metrics),
    }


def _write_frame(frame: pd.DataFrame, csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records")), indent=2),
        encoding="utf-8",
    )


def _aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        col
        for col in frame.select_dtypes(include="number").columns
        if col not in {"seed", "ratio"} and col not in {"parameter_count"}
    ]
    grouped = frame.groupby(["model", "training_strategy", "ratio"], dropna=False)[metric_cols].agg(["mean", "std"])
    grouped.columns = ["_".join(part for part in col if part) for col in grouped.columns]
    grouped = grouped.reset_index()
    grouped["n_seeds"] = frame.groupby(["model", "training_strategy", "ratio"], dropna=False)["seed"].nunique().to_numpy()
    grouped["parameter_count"] = frame.groupby(["model", "training_strategy", "ratio"], dropna=False)[
        "parameter_count"
    ].first().to_numpy()
    return grouped


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    runs_path = args.output_dir / "tables" / "vae_repeated_seed_runs.csv"
    summary_path = args.output_dir / "tables" / "vae_repeated_seed_summary.csv"
    if not args.overwrite and (runs_path.exists() or summary_path.exists()):
        LOGGER.error("Output already exists under %s. Use --overwrite to replace it.", args.output_dir)
        return 1

    dataset = load_processed(args.processed_path)
    config = PipelineConfig()
    rows: list[dict[str, object]] = []

    for seed in args.seeds:
        LOGGER.info("Running seed %d", seed)
        rows.append(
            _evaluate_strategy(
                dataset.x_train,
                dataset.y_train,
                dataset,
                config,
                seed,
                "real_only",
                0.0,
                args.cnn_epochs,
            )
        )

        x_mixup, y_mixup = _mixup_training_data(dataset.x_train, dataset.y_train, args.mixup_ratio, seed + 100)
        rows.append(
            _evaluate_strategy(
                x_mixup,
                y_mixup,
                dataset,
                config,
                seed,
                "same_class_mixup",
                args.mixup_ratio,
                args.cnn_epochs,
            )
        )

        seed_dir = args.output_dir / f"seed_{seed}"
        checkpoint_paths, loss_rows = train_classwise_vaes(
            dataset.x_train,
            dataset.y_train,
            output_dir=seed_dir,
            epochs=args.vae_epochs,
            batch_size=config.cnn_batch_size,
            learning_rate=config.cnn_learning_rate,
            latent_dim=args.latent_dim,
            beta=args.beta,
            seed=seed,
            device=args.device,
            metadata={
                "channel_names": dataset.channel_names,
                "target_hz": dataset.target_hz,
                "window_samples": int(dataset.x_train.shape[2]),
                "source_split": "train",
                "repeated_seed": seed,
            },
        )
        loss_path = seed_dir / "tables" / "vae_training_losses.csv"
        loss_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(loss_rows).to_csv(loss_path, index=False)

        x_vae, y_vae = generate_vae_augmented_training_data(
            dataset.x_train,
            dataset.y_train,
            checkpoint_paths,
            ratio=args.vae_ratio,
            seed=seed + int(args.vae_ratio * 1000),
            device=args.device,
        )
        rows.append(
            _evaluate_strategy(
                x_vae,
                y_vae,
                dataset,
                config,
                seed,
                "vae_augmentation",
                args.vae_ratio,
                args.cnn_epochs,
            )
        )

    runs = pd.DataFrame(rows)
    summary = _aggregate(runs)
    _write_frame(runs, runs_path, runs_path.with_suffix(".json"))
    _write_frame(summary, summary_path, summary_path.with_suffix(".json"))
    LOGGER.info("Saved repeated-seed VAE/mixup outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
