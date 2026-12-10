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
from src.models.augment import augment_training_data
from src.models.baseline import train_random_forest
from src.training.evaluate import evaluate_cnn, evaluate_random_forest, evaluate_tcn
from src.training.train_classifier import train_cnn_classifier, train_tcn_classifier
from src.utils.config import ensure_output_dirs, make_config
from src.utils.metrics import count_parameters, flatten_metrics
from src.utils.plots import plot_f1_vs_fraction

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate low-data training settings on WESAD.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--processed_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--synthetic_ratio", type=float, default=1.0)
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--label_purity_threshold", type=float, default=0.8)
    parser.add_argument("--max_duration_mismatch_seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--models", choices=["rf", "cnn", "tcn", "both", "all"], default="rf")
    parser.add_argument("--force_preprocess", action="store_true")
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


def _evaluate_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    dataset: object,
    config: object,
    args: argparse.Namespace,
    model_prefix: dict[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if args.models in {"rf", "both", "all"}:
        rf_model = train_random_forest(x_train, y_train, random_seed=config.random_seed, n_jobs=args.rf_n_jobs)
        metrics = evaluate_random_forest(rf_model, dataset.x_test, dataset.y_test)
        rows.append({"model": "random_forest", **model_prefix, **flatten_metrics(metrics)})
    if args.models in {"cnn", "both", "all"}:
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
                **model_prefix,
                **flatten_metrics(metrics),
            }
        )
    if args.models in {"tcn", "all"}:
        tcn_model = train_tcn_classifier(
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
        metrics = evaluate_tcn(tcn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
        rows.append(
            {
                "model": "compact_tcn",
                "parameter_count": count_parameters(tcn_model),
                **model_prefix,
                **flatten_metrics(metrics),
            }
        )
    return rows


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

    try:
        dataset = load_experiment_dataset(config, processed_path=args.processed_path, force=args.force_preprocess)
    except (WesadNotFoundError, WesadFormatError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1

    rows: list[dict[str, object]] = []
    for fraction in args.fractions:
        LOGGER.info("Evaluating real-data fraction %.2f", fraction)
        indices = _stratified_fraction_indices(dataset.y_train, fraction, config.random_seed + int(fraction * 1000))
        x_limited = dataset.x_train[indices]
        y_limited = dataset.y_train[indices]

        rows.extend(
            _evaluate_models(
                x_limited,
                y_limited,
                dataset,
                config,
                args,
                {
                    "real_fraction": fraction,
                    "training_mode": "real_only",
                    "synthetic_ratio": 0.0,
                    "n_train": int(x_limited.shape[0]),
                },
            )
        )

        x_aug, y_aug = augment_training_data(
            x_limited,
            y_limited,
            ratio=args.synthetic_ratio,
            random_seed=config.random_seed + 7 + int(fraction * 1000),
        )
        rows.extend(
            _evaluate_models(
                x_aug,
                y_aug,
                dataset,
                config,
                args,
                {
                    "real_fraction": fraction,
                    "training_mode": "real_plus_synthetic",
                    "synthetic_ratio": args.synthetic_ratio,
                    "n_train": int(x_aug.shape[0]),
                },
            )
        )

    frame = pd.DataFrame(rows)
    table_path = config.output_dir / "tables" / "limited_data_metrics.csv"
    json_path = config.output_dir / "tables" / "limited_data_metrics.json"
    figure_path = config.output_dir / "figures" / "f1_vs_real_fraction.png"
    frame.to_csv(table_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_f1_vs_fraction(frame, figure_path)
    LOGGER.info("Saved limited-data results to %s", table_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
