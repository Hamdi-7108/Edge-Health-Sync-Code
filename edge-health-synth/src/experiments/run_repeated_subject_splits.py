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
    parser = argparse.ArgumentParser(description="Repeat WESAD subject-wise splits with different split seeds.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/wesad_subject_splits"))
    parser.add_argument("--split_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--cnn_epochs", type=int, default=20)
    parser.add_argument("--models", choices=["rf", "cnn", "both"], default="both")
    parser.add_argument("--rf_n_jobs", type=int, default=1)
    parser.add_argument("--run_limited_cnn", action="store_true")
    parser.add_argument("--limited_fraction", type=float, default=0.5)
    parser.add_argument("--synthetic_ratio", type=float, default=1.0)
    return parser.parse_args()


def _run(command: list[str]) -> None:
    LOGGER.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def _read(path: Path, seed: int, experiment: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.insert(0, "split_seed", seed)
    frame.insert(1, "experiment", experiment)
    return frame


def _aggregate(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = [
        col
        for col in frame.select_dtypes(include="number").columns
        if col not in {"split_seed"} and col not in group_cols
    ]
    grouped = frame.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        "_".join(part for part in col if part) if isinstance(col, tuple) else col
        for col in grouped.columns
    ]
    return grouped


def _write(frame: pd.DataFrame, csv_path: Path, json_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records")), indent=2),
        encoding="utf-8",
    )


def _write_report(args: argparse.Namespace, baseline_summary: pd.DataFrame, limited_summary: pd.DataFrame | None) -> None:
    def as_text_table(frame: pd.DataFrame) -> str:
        return "```text\n" + frame.to_string(index=False) + "\n```"

    report = args.output_dir / "subject_split_report.md"
    lines = [
        "# Repeated Subject-Split Report",
        "",
        "This report summarizes repeated WESAD subject-wise split runs. It uses the existing WESAD preprocessing, Random Forest, and compact CNN code paths.",
        "",
        "## Configuration",
        "",
        f"- Data directory: `{args.data_dir}`",
        f"- Split seeds: `{', '.join(str(seed) for seed in args.split_seeds)}`",
        f"- CNN epochs: `{args.cnn_epochs}`",
        f"- Models: `{args.models}`",
        f"- Limited CNN setting enabled: `{args.run_limited_cnn}`",
        "",
        "## Outputs",
        "",
        "- `tables/baseline_subject_split_runs.csv`",
        "- `tables/baseline_subject_split_summary.csv`",
    ]
    if limited_summary is not None:
        lines.extend([
            "- `tables/limited_cnn_subject_split_runs.csv`",
            "- `tables/limited_cnn_subject_split_summary.csv`",
        ])
    lines.extend([
        "",
        "## Baseline Summary Preview",
        "",
        as_text_table(baseline_summary),
    ])
    if limited_summary is not None:
        lines.extend(["", "## Limited CNN Summary Preview", "", as_text_table(limited_summary)])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    baseline_frames: list[pd.DataFrame] = []
    limited_frames: list[pd.DataFrame] = []

    for seed in args.split_seeds:
        seed_dir = args.output_dir / f"split_seed_{seed}"
        processed_dir = seed_dir / "processed"
        processed_path = processed_dir / "wesad_4hz_30s_50ov.npz"
        baseline_dir = seed_dir / "baseline"
        _run(
            [
                sys.executable,
                "-m",
                "src.experiments.run_baseline",
                "--data_dir",
                str(args.data_dir),
                "--processed_dir",
                str(processed_dir),
                "--output_dir",
                str(baseline_dir),
                "--seed",
                str(seed),
                "--cnn_epochs",
                str(args.cnn_epochs),
                "--rf_n_jobs",
                str(args.rf_n_jobs),
                "--force_preprocess",
            ]
        )
        baseline_frames.append(_read(baseline_dir / "tables" / "baseline_metrics.csv", seed, "baseline"))

        if args.run_limited_cnn:
            limited_dir = seed_dir / "limited_cnn"
            _run(
                [
                    sys.executable,
                    "-m",
                    "src.experiments.run_limited_data",
                    "--processed_path",
                    str(processed_path),
                    "--output_dir",
                    str(limited_dir),
                    "--fractions",
                    str(args.limited_fraction),
                    "--synthetic_ratio",
                    str(args.synthetic_ratio),
                    "--seed",
                    str(seed),
                    "--cnn_epochs",
                    str(args.cnn_epochs),
                    "--models",
                    "cnn",
                    "--rf_n_jobs",
                    str(args.rf_n_jobs),
                ]
            )
            limited_frames.append(_read(limited_dir / "tables" / "limited_data_metrics.csv", seed, "limited_cnn"))

    tables_dir = args.output_dir / "tables"
    baseline_runs = pd.concat(baseline_frames, ignore_index=True)
    baseline_summary = _aggregate(baseline_runs, ["model"])
    _write(baseline_runs, tables_dir / "baseline_subject_split_runs.csv", tables_dir / "baseline_subject_split_runs.json")
    _write(baseline_summary, tables_dir / "baseline_subject_split_summary.csv", tables_dir / "baseline_subject_split_summary.json")

    limited_summary = None
    if limited_frames:
        limited_runs = pd.concat(limited_frames, ignore_index=True)
        limited_summary = _aggregate(limited_runs, ["model", "real_fraction", "training_mode", "synthetic_ratio"])
        _write(limited_runs, tables_dir / "limited_cnn_subject_split_runs.csv", tables_dir / "limited_cnn_subject_split_runs.json")
        _write(limited_summary, tables_dir / "limited_cnn_subject_split_summary.csv", tables_dir / "limited_cnn_subject_split_summary.json")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_report(args, baseline_summary, limited_summary)
    LOGGER.info("Saved repeated subject-split outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
