from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

from src.utils.runtime import configure_headless_runtime

configure_headless_runtime()

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from src.data.preprocess import load_processed
from src.models.baseline import extract_window_features
from src.models.cnn import load_cnn_checkpoint
from src.utils.metrics import count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark saved RF/CNN models on processed windows without retraining.")
    parser.add_argument("--processed_path", type=Path, default=Path("data/processed/wesad_4hz_30s_50ov.npz"))
    parser.add_argument("--cnn_model_path", type=Path, default=Path("results/wesad/models/cnn.pt"))
    parser.add_argument("--rf_model_path", type=Path, default=Path("results/wesad/models/random_forest.joblib"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/edge_benchmark"))
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--max_windows", type=int, default=256)
    parser.add_argument("--resource_extended_path", type=Path, default=None)
    return parser.parse_args()


def _platform_info() -> dict[str, str]:
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
    }


def _time_call(fn: Any, repeats: int) -> tuple[float, int]:
    for _ in range(5):
        fn()
    tracemalloc.start()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, int(peak)


@torch.no_grad()
def _benchmark_cnn(model_path: Path, x_eval: np.ndarray, repeats: int) -> dict[str, Any]:
    model, metadata = load_cnn_checkpoint(model_path, map_location="cpu")
    model.eval()
    sample = torch.from_numpy(x_eval).float()

    def infer() -> None:
        _ = model(sample)

    elapsed, peak = _time_call(infer, repeats)
    latency_ms = elapsed / repeats / x_eval.shape[0] * 1000.0
    return {
        "model": "compact_cnn",
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "parameter_count": count_parameters(model),
        "feature_latency_ms": None,
        "prediction_latency_ms": latency_ms,
        "total_latency_ms": latency_ms,
        "latency_ms": latency_ms,
        "peak_memory_bytes": peak,
        "device": "cpu",
        "repeats": repeats,
        "benchmark_windows": int(x_eval.shape[0]),
        "window_samples": int(x_eval.shape[-1]),
        "input_channels": int(x_eval.shape[1]),
        "checkpoint_window_samples": metadata.get("window_samples"),
    }


def _benchmark_rf(model_path: Path, x_eval: np.ndarray, repeats: int) -> dict[str, Any]:
    model = joblib.load(model_path)

    def extract() -> None:
        _ = extract_window_features(x_eval)

    feature_elapsed, feature_peak = _time_call(extract, repeats)
    features = extract_window_features(x_eval)

    def predict() -> None:
        _ = model.predict_proba(features)

    predict_elapsed, predict_peak = _time_call(predict, repeats)
    feature_latency_ms = feature_elapsed / repeats / x_eval.shape[0] * 1000.0
    prediction_latency_ms = predict_elapsed / repeats / x_eval.shape[0] * 1000.0
    total_latency_ms = feature_latency_ms + prediction_latency_ms
    return {
        "model": "random_forest",
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "parameter_count": None,
        "feature_latency_ms": feature_latency_ms,
        "prediction_latency_ms": prediction_latency_ms,
        "total_latency_ms": total_latency_ms,
        "latency_ms": total_latency_ms,
        "peak_memory_bytes": max(feature_peak, predict_peak),
        "device": "cpu",
        "repeats": repeats,
        "benchmark_windows": int(x_eval.shape[0]),
        "window_samples": int(x_eval.shape[-1]),
        "input_channels": int(x_eval.shape[1]),
        "n_estimators": getattr(model, "n_estimators", None),
    }


def _write_table(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records")), indent=2),
        encoding="utf-8",
    )


def _write_report(rows: list[dict[str, Any]], path: Path) -> None:
    cnn = next(row for row in rows if row["model"] == "compact_cnn")
    rf = next(row for row in rows if row["model"] == "random_forest")
    text = f"""# Edge Benchmark Report

This benchmark uses saved models and a processed `.npz` dataset only. It does not require raw WESAD data and does not retrain models.

## Inputs

- Processed data: `{rows[0]['processed_path']}`
- CNN model: `{cnn['model_path']}`
- Random Forest model: `{rf['model_path']}`
- Repeats: `{cnn['repeats']}`
- Benchmark windows: `{cnn['benchmark_windows']}`

## Platform

- OS: `{cnn['os']}`
- Machine: `{cnn['machine']}`
- Processor: `{cnn['processor']}`
- Python: `{cnn['python_version']}`
- PyTorch: `{cnn['torch_version']}`
- scikit-learn: `{cnn['sklearn_version']}`

## Results

| Model | Size KB | Parameters | Feature latency ms/window | Prediction latency ms/window | Total latency ms/window |
|---|---:|---:|---:|---:|---:|
| Compact CNN | {cnn['model_size_bytes'] / 1024:.2f} | {int(cnn['parameter_count'])} | n/a | {cnn['prediction_latency_ms']:.6f} | {cnn['total_latency_ms']:.6f} |
| Random Forest | {rf['model_size_bytes'] / 1024:.2f} | n/a | {rf['feature_latency_ms']:.6f} | {rf['prediction_latency_ms']:.6f} | {rf['total_latency_ms']:.6f} |

These values are an edge-proxy laptop benchmark, not embedded hardware deployment measurements.
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    dataset = load_processed(args.processed_path)
    x_eval = dataset.x_test[: max(1, min(args.max_windows, dataset.x_test.shape[0]))]
    platform_info = _platform_info()
    rows = [
        _benchmark_cnn(args.cnn_model_path, x_eval, args.repeats),
        _benchmark_rf(args.rf_model_path, x_eval, args.repeats),
    ]
    for row in rows:
        row.update(platform_info)
        row["processed_path"] = str(args.processed_path)

    table_dir = args.output_dir / "tables"
    _write_table(rows, table_dir / "edge_benchmark_metrics.csv", table_dir / "edge_benchmark_metrics.json")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_report(rows, args.output_dir / "edge_benchmark_report.md")

    if args.resource_extended_path is not None:
        csv_path = args.resource_extended_path
        json_path = csv_path.with_suffix(".json")
        _write_table(rows, csv_path, json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
