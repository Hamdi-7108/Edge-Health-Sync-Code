from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.load_wesad import (
    BINARY_LABEL_MAP,
    WESAD_LABELS,
    WesadFormatError,
    WesadNotFoundError,
    load_wesad,
)
from src.data.preprocess import PreprocessingError, window_subject
from src.utils.config import make_config

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect local WESAD subject files and preprocessing readiness.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw/WESAD"))
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--label_purity_threshold", type=float, default=0.8)
    parser.add_argument("--max_duration_mismatch_seconds", type=float, default=10.0)
    parser.add_argument("--lenient", action="store_true", help="Skip malformed subjects instead of failing immediately.")
    return parser.parse_args()


def _format_label_counts(labels: np.ndarray) -> str:
    counts = Counter(labels.astype(int).tolist())
    parts = []
    for label in sorted(counts):
        name = WESAD_LABELS.get(label, "unknown")
        mapped = BINARY_LABEL_MAP.get(label)
        binary = f" -> binary {mapped}" if mapped is not None else " -> ignored"
        parts.append(f"{label} ({name}{binary}): {counts[label]}")
    return "; ".join(parts)


def _format_modalities(signals: dict[str, np.ndarray], rates: dict[str, float]) -> str:
    parts = []
    for name in sorted(signals):
        array = signals[name]
        duration = array.shape[0] / rates[name]
        parts.append(f"{name}: shape={array.shape}, rate={rates[name]:g}Hz, duration={duration:.1f}s")
    return "; ".join(parts)


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = make_config(
        data_dir=args.data_dir,
        target_hz=args.target_hz,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        label_purity_threshold=args.label_purity_threshold,
        max_duration_mismatch_seconds=args.max_duration_mismatch_seconds,
    )

    try:
        subjects = load_wesad(args.data_dir, strict=not args.lenient)
    except (WesadNotFoundError, WesadFormatError) as exc:
        LOGGER.error("%s", exc)
        return 1

    print(f"Detected subjects: {len(subjects)}")
    total_windows = 0
    failed_subjects: list[str] = []
    for subject in subjects:
        print(f"\nSubject {subject.subject_id}")
        if subject.source_path is not None:
            print(f"  file: {subject.source_path}")
        print(f"  modalities: {_format_modalities(subject.signals, subject.sampling_rates)}")
        print(f"  labels: {_format_label_counts(subject.labels)}")
        print(f"  label_rate: {subject.label_hz:g}Hz, label_duration={subject.labels.size / subject.label_hz:.1f}s")
        try:
            windows, labels, _, channel_names = window_subject(subject, config)
            counts = Counter(labels.astype(int).tolist())
            total_windows += windows.shape[0]
            print(f"  windows: {windows.shape[0]} valid, shape={windows.shape}, channels={channel_names}")
            print(f"  window_labels: non_stress={counts.get(0, 0)}, stress={counts.get(1, 0)}")
        except PreprocessingError as exc:
            failed_subjects.append(subject.subject_id)
            print(f"  preprocessing_error: {exc}")

    print(f"\nTotal valid windows: {total_windows}")
    if failed_subjects:
        print(f"Subjects with preprocessing errors: {', '.join(failed_subjects)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
