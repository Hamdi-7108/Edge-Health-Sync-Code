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
from src.models.augment import augment_training_data, sample_synthetic_examples
from src.models.baseline import train_random_forest
from src.training.evaluate import evaluate_cnn, evaluate_random_forest, evaluate_tcn
from src.training.train_classifier import train_cnn_classifier, train_tcn_classifier
from src.utils.config import ensure_output_dirs, make_config
from src.utils.metrics import count_parameters, flatten_metrics
from src.utils.plots import plot_f1_vs_ratio

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate synthetic augmentation ratios on WESAD.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--processed_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--label_purity_threshold", type=float, default=0.8)
    parser.add_argument("--max_duration_mismatch_seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--models", choices=["rf", "cnn", "tcn", "both", "all"], default="both")
    parser.add_argument("--force_preprocess", action="store_true")
    parser.add_argument("--save_synthetic_examples", action="store_true")
    parser.add_argument("--num_synthetic_examples", type=int, default=50)
    return parser.parse_args()


def _save_synthetic_examples(
    batches: list[dict[str, np.ndarray]],
    channel_names: list[str],
    target_hz: float,
    output_dir: Path,
) -> Path | None:
    if not batches:
        return None

    LOGGER.info("Saving synthetic examples from %d batch(es)", len(batches))
    keys = batches[0].keys()
    examples = {key: np.concatenate([batch[key] for batch in batches], axis=0) for key in keys}
    output_path = output_dir / "synthetic" / "synthetic_examples.npz"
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
    LOGGER.info("Finished saving synthetic examples to %s", output_path)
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

    LOGGER.info("Loading processed data")
    try:
        dataset = load_experiment_dataset(config, processed_path=args.processed_path, force=args.force_preprocess)
    except (WesadNotFoundError, WesadFormatError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    LOGGER.info(
        "Loaded processed data: train=%s val=%s test=%s channels=%d",
        dataset.x_train.shape,
        dataset.x_val.shape,
        dataset.x_test.shape,
        len(dataset.channel_names),
    )

    rows: list[dict[str, object]] = []
    synthetic_example_batches: list[dict[str, np.ndarray]] = []
    positive_ratios = [ratio for ratio in args.ratios if ratio > 0]
    examples_per_ratio: dict[float, int] = {}
    if args.save_synthetic_examples and positive_ratios:
        base_examples = max(0, args.num_synthetic_examples) // len(positive_ratios)
        extra_examples = max(0, args.num_synthetic_examples) % len(positive_ratios)
        examples_per_ratio = {
            ratio: base_examples + (1 if idx < extra_examples else 0)
            for idx, ratio in enumerate(positive_ratios)
        }
    for ratio in args.ratios:
        LOGGER.info("Evaluating synthetic ratio %.2f", ratio)
        LOGGER.info("Generating augmented training data for ratio %.2f", ratio)
        x_train_aug, y_train_aug = augment_training_data(
            dataset.x_train,
            dataset.y_train,
            ratio=ratio,
            random_seed=config.random_seed + int(ratio * 1000),
        )
        LOGGER.info(
            "Finished augmentation for ratio %.2f: train=%s labels=%s",
            ratio,
            x_train_aug.shape,
            y_train_aug.shape,
        )
        example_quota = examples_per_ratio.get(ratio, 0)
        if args.save_synthetic_examples and example_quota > 0:
            LOGGER.info("Sampling %d synthetic visualization example(s) for ratio %.2f", example_quota, ratio)
            example_batch = sample_synthetic_examples(
                dataset.x_train,
                dataset.y_train,
                ratio=ratio,
                num_examples=example_quota,
                random_seed=config.random_seed + int(ratio * 1000),
            )
            if example_batch["x_synthetic"].shape[0] > 0:
                synthetic_example_batches.append(example_batch)
            LOGGER.info(
                "Finished sampling synthetic visualization examples for ratio %.2f: saved_for_later=%d",
                ratio,
                example_batch["x_synthetic"].shape[0],
            )

        if args.models in {"rf", "both", "all"}:
            LOGGER.info("Training random forest for ratio %.2f", ratio)
            rf_model = train_random_forest(
                x_train_aug,
                y_train_aug,
                n_estimators=config.rf_estimators,
                random_seed=config.random_seed,
                n_jobs=args.rf_n_jobs,
            )
            LOGGER.info("Evaluating random forest for ratio %.2f", ratio)
            metrics = evaluate_random_forest(rf_model, dataset.x_test, dataset.y_test)
            rows.append(
                {
                    "model": "random_forest",
                    "synthetic_ratio": ratio,
                    "n_train": int(x_train_aug.shape[0]),
                    **flatten_metrics(metrics),
                }
            )
            LOGGER.info("Finished random forest for ratio %.2f", ratio)

        if args.models in {"cnn", "both", "all"}:
            LOGGER.info("Training compact CNN for ratio %.2f", ratio)
            cnn_model = train_cnn_classifier(
                x_train_aug,
                y_train_aug,
                dataset.x_val,
                dataset.y_val,
                epochs=args.cnn_epochs,
                batch_size=config.cnn_batch_size,
                learning_rate=config.cnn_learning_rate,
                random_seed=config.random_seed,
                device="cpu",
            )
            LOGGER.info("Finished CNN training for ratio %.2f", ratio)
            LOGGER.info("Evaluating compact CNN for ratio %.2f", ratio)
            metrics = evaluate_cnn(cnn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
            rows.append(
                {
                    "model": "compact_cnn",
                    "synthetic_ratio": ratio,
                    "n_train": int(x_train_aug.shape[0]),
                    "parameter_count": count_parameters(cnn_model),
                    **flatten_metrics(metrics),
                }
            )
            LOGGER.info("Finished compact CNN for ratio %.2f", ratio)

        if args.models in {"tcn", "all"}:
            LOGGER.info("Training compact TCN for ratio %.2f", ratio)
            tcn_model = train_tcn_classifier(
                x_train_aug,
                y_train_aug,
                dataset.x_val,
                dataset.y_val,
                epochs=args.cnn_epochs,
                batch_size=config.cnn_batch_size,
                learning_rate=config.cnn_learning_rate,
                random_seed=config.random_seed,
                device="cpu",
            )
            LOGGER.info("Finished TCN training for ratio %.2f", ratio)
            LOGGER.info("Evaluating compact TCN for ratio %.2f", ratio)
            metrics = evaluate_tcn(tcn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
            rows.append(
                {
                    "model": "compact_tcn",
                    "synthetic_ratio": ratio,
                    "n_train": int(x_train_aug.shape[0]),
                    "parameter_count": count_parameters(tcn_model),
                    **flatten_metrics(metrics),
                }
            )
            LOGGER.info("Finished compact TCN for ratio %.2f", ratio)

    frame = pd.DataFrame(rows)
    table_path = config.output_dir / "tables" / "synthetic_aug_metrics.csv"
    json_path = config.output_dir / "tables" / "synthetic_aug_metrics.json"
    figure_path = config.output_dir / "figures" / "f1_vs_synthetic_ratio.png"
    LOGGER.info("Saving metrics to %s and %s", table_path, json_path)
    frame.to_csv(table_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    LOGGER.info("Finished saving metrics")
    LOGGER.info("Generating synthetic augmentation plot at %s", figure_path)
    plot_f1_vs_ratio(frame, figure_path)
    LOGGER.info("Finished plot generation")
    if args.save_synthetic_examples:
        examples_path = _save_synthetic_examples(
            synthetic_example_batches,
            dataset.channel_names,
            dataset.target_hz,
            config.output_dir,
        )
        if examples_path is None:
            LOGGER.warning("No synthetic examples were saved. Use a positive ratio and --num_synthetic_examples > 0.")
        else:
            LOGGER.info("Saved synthetic examples to %s", examples_path)
    LOGGER.info("Saved synthetic augmentation results to %s", table_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
