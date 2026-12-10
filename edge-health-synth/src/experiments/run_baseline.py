from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.data.load_wesad import WesadFormatError, WesadNotFoundError
from src.data.preprocess import load_experiment_dataset
from src.models.baseline import train_random_forest
from src.models.cnn import save_cnn_checkpoint
from src.models.tcn import save_tcn_checkpoint
from src.training.evaluate import evaluate_cnn, evaluate_random_forest, evaluate_tcn
from src.training.train_classifier import train_cnn_classifier, train_tcn_classifier
from src.utils.config import ensure_output_dirs, make_config
from src.utils.metrics import count_parameters, flatten_metrics

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WESAD Random Forest, compact CNN, and optional compact TCN baselines.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--processed_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--processed_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--label_purity_threshold", type=float, default=0.8)
    parser.add_argument("--max_duration_mismatch_seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--tcn_epochs", type=int, default=None)
    parser.add_argument("--models", choices=["rf", "cnn", "tcn", "both", "all"], default="both")
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--force_preprocess", action="store_true")
    return parser.parse_args()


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

    if args.models in {"rf", "both", "all"}:
        LOGGER.info("Training Random Forest baseline")
        rf_model = train_random_forest(
            dataset.x_train,
            dataset.y_train,
            n_estimators=config.rf_estimators,
            random_seed=config.random_seed,
            n_jobs=args.rf_n_jobs,
        )
        rf_path = config.output_dir / "models" / "random_forest.joblib"
        joblib.dump(rf_model, rf_path)
        rf_metrics = evaluate_random_forest(rf_model, dataset.x_test, dataset.y_test)
        rows.append({"model": "random_forest", "model_path": str(rf_path), **flatten_metrics(rf_metrics)})

    if args.models in {"cnn", "both", "all"}:
        LOGGER.info("Training compact CNN baseline")
        cnn_model = train_cnn_classifier(
            dataset.x_train,
            dataset.y_train,
            dataset.x_val,
            dataset.y_val,
            epochs=args.cnn_epochs,
            batch_size=config.cnn_batch_size,
            learning_rate=config.cnn_learning_rate,
            random_seed=config.random_seed,
            device="cpu",
        )
        cnn_path = config.output_dir / "models" / "cnn.pt"
        cnn_metrics = evaluate_cnn(cnn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
        save_cnn_checkpoint(
            cnn_model,
            cnn_path,
            metadata={
                "channel_names": dataset.channel_names,
                "target_hz": dataset.target_hz,
                "window_samples": dataset.x_train.shape[2],
                "window_seconds": config.window_seconds,
                "test_metrics": cnn_metrics,
            },
        )
        rows.append(
            {
                "model": "compact_cnn",
                "model_path": str(cnn_path),
                "parameter_count": count_parameters(cnn_model),
                "model_size_bytes": cnn_path.stat().st_size,
                **flatten_metrics(cnn_metrics),
            }
        )

    if args.models in {"tcn", "all"}:
        LOGGER.info("Training compact TCN baseline")
        tcn_model = train_tcn_classifier(
            dataset.x_train,
            dataset.y_train,
            dataset.x_val,
            dataset.y_val,
            epochs=args.tcn_epochs if args.tcn_epochs is not None else args.cnn_epochs,
            batch_size=config.cnn_batch_size,
            learning_rate=config.cnn_learning_rate,
            random_seed=config.random_seed,
            device="cpu",
        )
        tcn_path = config.output_dir / "models" / "tcn.pt"
        tcn_metrics = evaluate_tcn(tcn_model, dataset.x_test, dataset.y_test, batch_size=config.cnn_batch_size, device="cpu")
        save_tcn_checkpoint(
            tcn_model,
            tcn_path,
            metadata={
                "channel_names": dataset.channel_names,
                "target_hz": dataset.target_hz,
                "window_samples": dataset.x_train.shape[2],
                "window_seconds": config.window_seconds,
                "test_metrics": tcn_metrics,
                "optional_baseline": True,
            },
        )
        rows.append(
            {
                "model": "compact_tcn",
                "model_path": str(tcn_path),
                "parameter_count": count_parameters(tcn_model),
                "model_size_bytes": tcn_path.stat().st_size,
                **flatten_metrics(tcn_metrics),
            }
        )

    table_path = config.output_dir / "tables" / "baseline_metrics.csv"
    json_path = config.output_dir / "tables" / "baseline_metrics.json"
    frame = pd.DataFrame(rows)
    frame.to_csv(table_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    LOGGER.info("Saved baseline metrics to %s", table_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
