from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd
import torch

from src.data.preprocess import load_processed
from src.models.cnn import load_cnn_checkpoint
from src.models.tcn import load_tcn_checkpoint
from src.training.evaluate import evaluate_cnn, evaluate_tcn
from src.utils.config import ensure_output_dirs
from src.utils.metrics import count_parameters, flatten_metrics

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate compact CNN/TCN resource metrics on CPU.")
    parser.add_argument("--model_type", choices=["cnn", "tcn"], default="cnn")
    parser.add_argument("--model_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--processed_path", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--output_filename", default=None)
    return parser.parse_args()


@torch.no_grad()
def _measure_latency_and_memory(model: torch.nn.Module, sample: torch.Tensor, repeats: int) -> tuple[float, int]:
    model.eval()
    for _ in range(10):
        _ = model(sample)

    tracemalloc.start()
    start = time.perf_counter()
    for _ in range(repeats):
        _ = model(sample)
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return (elapsed / repeats) * 1000.0, int(peak)


def _default_model_path(model_type: str) -> Path:
    if model_type == "tcn":
        return Path("results/wesad_tcn/models/tcn.pt")
    return Path("results/models/cnn.pt")


def _output_filename(model_type: str, requested: str | None) -> str:
    if requested:
        return requested
    if model_type == "tcn":
        return "resource_metrics_tcn.csv"
    return "resource_metrics.csv"


def _load_model(model_type: str, model_path: Path) -> tuple[torch.nn.Module, dict[str, object]]:
    if model_type == "tcn":
        return load_tcn_checkpoint(model_path, map_location="cpu")
    return load_cnn_checkpoint(model_path, map_location="cpu")


def _input_channels(model: torch.nn.Module, metadata: dict[str, object]) -> int:
    channel_names = metadata.get("channel_names")
    if isinstance(channel_names, list) and channel_names:
        return len(channel_names)
    if hasattr(model, "input_channels"):
        return int(getattr(model, "input_channels"))
    if hasattr(model, "features"):
        return int(model.features[0].in_channels)
    raise ValueError("Could not infer model input channel count.")


def _evaluate_model(
    model_type: str,
    model: torch.nn.Module,
    x_test: object,
    y_test: object,
) -> dict[str, object]:
    if model_type == "tcn":
        return evaluate_tcn(model, x_test, y_test, device="cpu")
    return evaluate_cnn(model, x_test, y_test, device="cpu")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ensure_output_dirs(args.output_dir)
    model_path = args.model_path or _default_model_path(args.model_type)
    if not model_path.exists():
        LOGGER.error("Model checkpoint not found: %s. Run run_baseline.py first.", model_path)
        return 1

    model, metadata = _load_model(args.model_type, model_path)
    window_samples = int(metadata.get("window_samples", 120))
    sample = torch.zeros((1, _input_channels(model, metadata), window_samples), dtype=torch.float32)
    latency_ms, peak_memory_bytes = _measure_latency_and_memory(model, sample, args.repeats)
    parameter_count = count_parameters(model)
    checkpoint_size_bytes = model_path.stat().st_size
    checkpoint_size_kb = checkpoint_size_bytes / 1024.0

    row: dict[str, object] = {
        "model": "compact_tcn" if args.model_type == "tcn" else "compact_cnn",
        "model_path": str(model_path),
        "parameter_count": parameter_count,
        "params": parameter_count,
        "model_size_bytes": checkpoint_size_bytes,
        "model_size_kb": checkpoint_size_kb,
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "checkpoint_size_kb": checkpoint_size_kb,
        "latency_ms": latency_ms,
        "latency_ms_per_window": latency_ms,
        "peak_memory_bytes": peak_memory_bytes,
        "device": "cpu",
        "repeats": args.repeats,
        "caveat": "Local CPU/laptop edge-proxy measurement; not true embedded deployment.",
    }

    if args.processed_path is not None and args.processed_path.exists():
        dataset = load_processed(args.processed_path)
        metrics = _evaluate_model(args.model_type, model, dataset.x_test, dataset.y_test)
        row.update(flatten_metrics(metrics))

    table_path = args.output_dir / "tables" / _output_filename(args.model_type, args.output_filename)
    json_path = table_path.with_suffix(".json")
    frame = pd.DataFrame([row])
    frame.to_csv(table_path, index=False)
    json_path.write_text(json.dumps([row], indent=2), encoding="utf-8")
    LOGGER.info("Saved resource metrics to %s", table_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
