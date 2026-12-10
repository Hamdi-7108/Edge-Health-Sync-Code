from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.utils.runtime import configure_headless_runtime

configure_headless_runtime()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.preprocess import load_processed
from src.models.augment import jitter, same_class_mixup, scaling, window_permutation, augment_training_data
from src.training.evaluate import evaluate_cnn
from src.training.train_classifier import train_cnn_classifier
from src.utils.config import PipelineConfig
from src.utils.metrics import flatten_metrics

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate compact CNN augmentation-method ablations.")
    parser.add_argument("--processed_path", type=Path, default=Path("data/processed/wesad_4hz_30s_50ov.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_ablation"))
    parser.add_argument("--real_fraction", type=float, default=0.5)
    parser.add_argument("--synthetic_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn_epochs", type=int, default=20)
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


def _single_method_aug(
    x_train: np.ndarray,
    y_train: np.ndarray,
    method: str,
    ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "real_only" or ratio <= 0:
        return x_train, y_train
    if method == "all_combined":
        return augment_training_data(x_train, y_train, ratio=ratio, random_seed=seed)

    rng = np.random.default_rng(seed)
    n_augmented = int(round(x_train.shape[0] * ratio))
    indices = rng.choice(x_train.shape[0], size=n_augmented, replace=True)
    x_seed = x_train[indices].copy()
    y_seed = y_train[indices].copy()
    if method == "jitter":
        x_aug = jitter(x_seed, rng)
        y_aug = y_seed
    elif method == "scaling":
        x_aug = scaling(x_seed, rng)
        y_aug = y_seed
    elif method == "mixup":
        x_aug, y_aug = same_class_mixup(x_seed, y_seed, rng)
    elif method == "permutation":
        x_aug = window_permutation(x_seed, rng)
        y_aug = y_seed
    else:
        raise ValueError(f"Unsupported ablation method: {method}")
    return (
        np.concatenate([x_train, x_aug.astype(np.float32)], axis=0),
        np.concatenate([y_train, y_aug.astype(np.int64)], axis=0),
    )


def _save_rows(rows: list[dict[str, object]], table_path: Path, json_path: Path) -> pd.DataFrame:
    table_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(table_path, index=False)
    json_path.write_text(
        json.dumps(json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records")), indent=2),
        encoding="utf-8",
    )
    return frame


def _plot(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_methods = ["real_only", "jitter", "scaling", "mixup", "permutation", "all_combined"]
    labels = {
        "real_only": "Real only",
        "jitter": "Jitter",
        "scaling": "Scaling",
        "mixup": "Mixup",
        "permutation": "Permutation",
        "all_combined": "All combined",
    }
    plot_frame = frame.set_index("augmentation_method").loc[ordered_methods].reset_index()
    plt.figure(figsize=(7.2, 4.2))
    bars = plt.bar([labels[item] for item in plot_frame["augmentation_method"]], plot_frame["f1"], color="#4c78a8")
    plt.title("WESAD augmentation ablation")
    plt.ylabel("Test F1-score")
    plt.ylim(max(0.0, plot_frame["f1"].min() - 0.08), min(1.0, plot_frame["f1"].max() + 0.05))
    plt.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=20, ha="right")
    for bar, value in zip(bars, plot_frame["f1"]):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _write_report(frame: pd.DataFrame, output_path: Path) -> None:
    best = frame.sort_values("f1", ascending=False).iloc[0]
    text = f"""# Augmentation Ablation Report

This experiment uses the existing compact CNN and existing lightweight augmentation methods only.

## Setup

- Processed dataset: `{frame['processed_path'].iloc[0]}`
- Real training fraction: `{frame['real_fraction'].iloc[0]}`
- Synthetic ratio: `{frame['synthetic_ratio'].iloc[0]}`
- Model: Compact CNN

## Best Method

Best method by F1-score: `{best['augmentation_method']}`, F1 = `{best['f1']:.4f}`.

## Notes

This is a supervised WESAD ablation. It does not introduce new augmentation methods or learned generative models.
"""
    output_path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    dataset = load_processed(args.processed_path)
    config = PipelineConfig()
    indices = _stratified_fraction_indices(dataset.y_train, args.real_fraction, args.seed)
    x_limited = dataset.x_train[indices]
    y_limited = dataset.y_train[indices]

    rows: list[dict[str, object]] = []
    for method in ["real_only", "jitter", "scaling", "mixup", "permutation", "all_combined"]:
        LOGGER.info("Running augmentation ablation: %s", method)
        x_train, y_train = _single_method_aug(
            x_limited,
            y_limited,
            method=method,
            ratio=args.synthetic_ratio,
            seed=args.seed + 100,
        )
        model = train_cnn_classifier(
            x_train,
            y_train,
            dataset.x_val,
            dataset.y_val,
            epochs=args.cnn_epochs,
            batch_size=config.cnn_batch_size,
            learning_rate=config.cnn_learning_rate,
            random_seed=args.seed,
            device="cpu",
        )
        metrics = evaluate_cnn(model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
        rows.append(
            {
                "augmentation_method": method,
                "model": "compact_cnn",
                "real_fraction": args.real_fraction,
                "synthetic_ratio": 0.0 if method == "real_only" else args.synthetic_ratio,
                "n_train": int(x_train.shape[0]),
                "processed_path": str(args.processed_path),
                **flatten_metrics(metrics),
            }
        )

    table_path = args.output_dir / "tables" / "augmentation_ablation_metrics.csv"
    json_path = args.output_dir / "tables" / "augmentation_ablation_metrics.json"
    frame = _save_rows(rows, table_path, json_path)
    _plot(frame, args.output_dir / "figures" / "augmentation_ablation_f1.png")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_report(frame, args.output_dir / "augmentation_ablation_report.md")
    LOGGER.info("Saved augmentation ablation outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
