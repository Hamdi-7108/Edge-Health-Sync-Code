from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run repeated-seed smoke experiments and aggregate metrics.")
    parser.add_argument("--processed_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_repeated"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--synthetic_ratios", type=float, nargs="+", default=[0.0, 0.25])
    parser.add_argument("--limited_fraction", type=float, default=0.5)
    parser.add_argument("--synthetic_ratio", type=float, default=1.0)
    return parser.parse_args()


def _run(command: list[str]) -> None:
    LOGGER.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def _read_table(path: Path, seed: int, experiment: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.insert(0, "seed", seed)
    frame.insert(1, "experiment", experiment)
    return frame


def _aggregate(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = [
        col
        for col in frame.select_dtypes(include="number").columns
        if col not in {"seed"} and col not in group_cols
    ]
    grouped = frame.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        "_".join(part for part in col if part) if isinstance(col, tuple) else col
        for col in grouped.columns
    ]
    return grouped


def _save_frame(frame: pd.DataFrame, csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records")), indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    baseline_frames: list[pd.DataFrame] = []
    synthetic_frames: list[pd.DataFrame] = []
    limited_frames: list[pd.DataFrame] = []

    for seed in args.seeds:
        seed_dir = args.output_dir / f"seed_{seed}"

        baseline_dir = seed_dir / "baseline"
        _run(
            [
                sys.executable,
                "-m",
                "src.experiments.run_baseline",
                "--processed_path",
                str(args.processed_path),
                "--output_dir",
                str(baseline_dir),
                "--seed",
                str(seed),
                "--cnn_epochs",
                str(args.cnn_epochs),
                "--rf_n_jobs",
                str(args.rf_n_jobs),
            ]
        )
        baseline_frames.append(_read_table(baseline_dir / "tables" / "baseline_metrics.csv", seed, "baseline"))

        synthetic_dir = seed_dir / "synthetic"
        _run(
            [
                sys.executable,
                "-m",
                "src.experiments.run_synthetic_aug",
                "--processed_path",
                str(args.processed_path),
                "--ratios",
                *[str(ratio) for ratio in args.synthetic_ratios],
                "--output_dir",
                str(synthetic_dir),
                "--seed",
                str(seed),
                "--cnn_epochs",
                str(args.cnn_epochs),
                "--models",
                "both",
                "--rf_n_jobs",
                str(args.rf_n_jobs),
            ]
        )
        synthetic_frames.append(_read_table(synthetic_dir / "tables" / "synthetic_aug_metrics.csv", seed, "synthetic_aug"))

        limited_dir = seed_dir / "limited"
        _run(
            [
                sys.executable,
                "-m",
                "src.experiments.run_limited_data",
                "--processed_path",
                str(args.processed_path),
                "--fractions",
                str(args.limited_fraction),
                "--synthetic_ratio",
                str(args.synthetic_ratio),
                "--output_dir",
                str(limited_dir),
                "--seed",
                str(seed),
                "--cnn_epochs",
                str(args.cnn_epochs),
                "--models",
                "both",
                "--rf_n_jobs",
                str(args.rf_n_jobs),
            ]
        )
        limited_frames.append(_read_table(limited_dir / "tables" / "limited_data_metrics.csv", seed, "limited_data"))

    tables_dir = args.output_dir / "tables"
    baseline_all = pd.concat(baseline_frames, ignore_index=True)
    synthetic_all = pd.concat(synthetic_frames, ignore_index=True)
    limited_all = pd.concat(limited_frames, ignore_index=True)

    _save_frame(baseline_all, tables_dir / "baseline_repeated_runs.csv", tables_dir / "baseline_repeated_runs.json")
    _save_frame(synthetic_all, tables_dir / "synthetic_repeated_runs.csv", tables_dir / "synthetic_repeated_runs.json")
    _save_frame(limited_all, tables_dir / "limited_repeated_runs.csv", tables_dir / "limited_repeated_runs.json")

    _save_frame(
        _aggregate(baseline_all, ["model"]),
        tables_dir / "baseline_repeated_summary.csv",
        tables_dir / "baseline_repeated_summary.json",
    )
    _save_frame(
        _aggregate(synthetic_all, ["model", "synthetic_ratio"]),
        tables_dir / "synthetic_repeated_summary.csv",
        tables_dir / "synthetic_repeated_summary.json",
    )
    _save_frame(
        _aggregate(limited_all, ["model", "real_fraction", "training_mode", "synthetic_ratio"]),
        tables_dir / "limited_repeated_summary.csv",
        tables_dir / "limited_repeated_summary.json",
    )
    LOGGER.info("Saved repeated-seed summaries to %s", tables_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
