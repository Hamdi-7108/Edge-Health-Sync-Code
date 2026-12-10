from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from src.data.preprocess import ProcessedDataset, save_processed

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a dummy processed wearable dataset.")
    parser.add_argument("--output_path", type=Path, default=Path("data/processed/dummy/dummy_processed.npz"))
    parser.add_argument("--n_subjects", type=int, default=12)
    parser.add_argument("--windows_per_subject", type=int, default=24)
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--window_seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cardiac_signal", choices=["BVP", "ECG"], default="BVP")
    return parser.parse_args()


def _make_window(label: int, subject_offset: np.ndarray, rng: np.random.Generator, samples: int) -> np.ndarray:
    time = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    noise = rng.normal(0.0, 0.08, size=(6, samples)).astype(np.float32)

    stress = float(label)
    eda = 0.35 + 0.65 * stress + 0.10 * time * stress
    temp = 0.55 - 0.12 * stress + 0.02 * np.sin(2 * np.pi * time)
    acc_x = 0.08 * np.sin(2 * np.pi * (2 + stress) * time)
    acc_y = 0.08 * np.cos(2 * np.pi * (2 + stress) * time)
    acc_z = 0.15 + 0.10 * stress * np.sin(2 * np.pi * 5 * time)
    cardiac = np.sin(2 * np.pi * (3 + 2 * stress) * time) * (0.35 + 0.15 * stress)

    signal = np.vstack([eda, temp, acc_x, acc_y, acc_z, cardiac]).astype(np.float32)
    signal += subject_offset[:, None]
    signal += noise * (1.0 + 0.5 * stress)
    return signal.astype(np.float32)


def _split_subjects(subject_ids: np.ndarray, seed: int) -> tuple[set[str], set[str], set[str]]:
    rng = np.random.default_rng(seed)
    shuffled = subject_ids.copy()
    rng.shuffle(shuffled)
    n_test = max(1, int(round(0.2 * shuffled.size)))
    n_val = max(1, int(round(0.2 * shuffled.size)))
    test_subjects = set(shuffled[:n_test])
    val_subjects = set(shuffled[n_test : n_test + n_val])
    train_subjects = set(shuffled[n_test + n_val :])
    if not train_subjects:
        raise ValueError("Increase --n_subjects; at least 3 subjects are required.")
    return train_subjects, val_subjects, test_subjects


def _normalize(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=(0, 2), keepdims=True)
    std = x_train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        ((x_train - mean) / std).astype(np.float32),
        ((x_val - mean) / std).astype(np.float32),
        ((x_test - mean) / std).astype(np.float32),
    )


def generate_dummy_dataset(
    n_subjects: int,
    windows_per_subject: int,
    target_hz: float,
    window_seconds: float,
    seed: int,
    cardiac_signal: str,
) -> ProcessedDataset:
    if n_subjects < 3:
        raise ValueError("Dummy data needs at least 3 subjects for subject-wise train/val/test splits.")

    rng = np.random.default_rng(seed)
    samples = int(round(target_hz * window_seconds))
    subject_ids = np.asarray([f"D{idx:02d}" for idx in range(1, n_subjects + 1)])
    channel_names = ["EDA", "TEMP", "ACC_0", "ACC_1", "ACC_2", cardiac_signal]

    windows: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []
    for subject_id in subject_ids:
        subject_offset = rng.normal(0.0, 0.08, size=6).astype(np.float32)
        subject_labels = np.tile([0, 1], int(np.ceil(windows_per_subject / 2)))[:windows_per_subject]
        rng.shuffle(subject_labels)
        for label in subject_labels:
            windows.append(_make_window(int(label), subject_offset, rng, samples))
            labels.append(int(label))
            groups.append(str(subject_id))

    x_all = np.stack(windows).astype(np.float32)
    y_all = np.asarray(labels, dtype=np.int64)
    groups_all = np.asarray(groups)
    train_subjects, val_subjects, test_subjects = _split_subjects(subject_ids, seed)

    train_mask = np.isin(groups_all, list(train_subjects))
    val_mask = np.isin(groups_all, list(val_subjects))
    test_mask = np.isin(groups_all, list(test_subjects))
    x_train, x_val, x_test = _normalize(x_all[train_mask], x_all[val_mask], x_all[test_mask])

    return ProcessedDataset(
        x_train=x_train,
        y_train=y_all[train_mask],
        groups_train=groups_all[train_mask],
        x_val=x_val,
        y_val=y_all[val_mask],
        groups_val=groups_all[val_mask],
        x_test=x_test,
        y_test=y_all[test_mask],
        groups_test=groups_all[test_mask],
        channel_names=channel_names,
        target_hz=target_hz,
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    dataset = generate_dummy_dataset(
        n_subjects=args.n_subjects,
        windows_per_subject=args.windows_per_subject,
        target_hz=args.target_hz,
        window_seconds=args.window_seconds,
        seed=args.seed,
        cardiac_signal=args.cardiac_signal,
    )
    save_processed(dataset, args.output_path)
    LOGGER.info(
        "Saved dummy processed dataset to %s (train=%d val=%d test=%d, channels=%d)",
        args.output_path,
        dataset.x_train.shape[0],
        dataset.x_val.shape[0],
        dataset.x_test.shape[0],
        dataset.x_train.shape[1],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
