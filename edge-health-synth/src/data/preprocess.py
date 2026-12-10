from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.model_selection import train_test_split

from src.data.load_wesad import BINARY_LABEL_MAP, SubjectSignals, load_wesad
from src.utils.config import PipelineConfig

LOGGER = logging.getLogger(__name__)


class PreprocessingError(ValueError):
    """Raised when WESAD data cannot be converted into valid windows."""


@dataclass
class ProcessedDataset:
    x_train: np.ndarray
    y_train: np.ndarray
    groups_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    groups_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    groups_test: np.ndarray
    channel_names: list[str]
    target_hz: float


def _resample_array(array: np.ndarray, source_hz: float, target_hz: float) -> np.ndarray:
    if np.isclose(source_hz, target_hz):
        return array.astype(np.float32, copy=False)
    source_len = array.shape[0]
    target_len = max(1, int(round(source_len * target_hz / source_hz)))
    return signal.resample(array, target_len, axis=0).astype(np.float32)


def _resample_labels(labels: np.ndarray, source_hz: float, target_hz: float, target_len: int) -> np.ndarray:
    sample_times = np.arange(target_len, dtype=np.float64) / target_hz
    source_indices = np.minimum((sample_times * source_hz).astype(int), labels.size - 1)
    return labels[source_indices]


def _subject_to_common_rate(
    subject: SubjectSignals,
    target_hz: float,
    max_duration_mismatch_seconds: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ordered_signal_names = ["EDA", "TEMP", "ACC", "BVP" if "BVP" in subject.signals else "ECG"]
    resampled: list[np.ndarray] = []
    channel_names: list[str] = []
    durations = [subject.labels.size / subject.label_hz]

    for name in ordered_signal_names:
        raw = subject.signals[name]
        durations.append(raw.shape[0] / subject.sampling_rates[name])
        array = _resample_array(raw, subject.sampling_rates[name], target_hz)
        resampled.append(array)
        if array.shape[1] == 1:
            channel_names.append(name)
        else:
            channel_names.extend(f"{name}_{axis}" for axis in range(array.shape[1]))

    duration_span = max(durations) - min(durations)
    if duration_span > max_duration_mismatch_seconds:
        details = ", ".join(f"{name}={subject.signals[name].shape[0] / subject.sampling_rates[name]:.1f}s" for name in ordered_signal_names)
        details = f"labels={subject.labels.size / subject.label_hz:.1f}s, {details}"
        raise PreprocessingError(
            f"Subject {subject.subject_id} signal durations differ by {duration_span:.1f}s, "
            f"which exceeds the allowed {max_duration_mismatch_seconds:.1f}s. Durations: {details}"
        )

    resampled_lengths = [array.shape[0] for array in resampled]
    common_len = int(np.floor(min(durations) * target_hz))
    if common_len <= 0:
        raise PreprocessingError(f"Subject {subject.subject_id} has no overlapping signal duration.")
    if any(length < common_len for length in resampled_lengths):
        raise PreprocessingError(
            f"Subject {subject.subject_id} has a resampled signal shorter than the common length. "
            f"Common length={common_len}, resampled lengths={resampled_lengths}."
        )
    signals = np.concatenate([array[:common_len] for array in resampled], axis=1)
    labels = _resample_labels(subject.labels, subject.label_hz, target_hz, common_len)
    if signals.shape[0] != labels.shape[0]:
        raise PreprocessingError(
            f"Subject {subject.subject_id} signal/label length mismatch after resampling: "
            f"signals={signals.shape[0]}, labels={labels.shape[0]}."
        )
    return signals, labels, channel_names


def _majority_binary_label(labels: np.ndarray, purity_threshold: float) -> tuple[int | None, str]:
    binary_mask = np.isin(labels, list(BINARY_LABEL_MAP))
    if not binary_mask.any():
        return None, "no_binary_labels"

    binary_labels = labels[binary_mask]
    values, counts = np.unique(binary_labels, return_counts=True)
    dominant_raw_label = int(values[np.argmax(counts)])
    dominant_count = int(counts.max())
    purity = dominant_count / labels.size
    if purity < purity_threshold:
        return None, "mixed_or_low_purity"
    return BINARY_LABEL_MAP[dominant_raw_label], "kept"


def window_subject(
    subject: SubjectSignals,
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    signals, labels, channel_names = _subject_to_common_rate(
        subject,
        config.target_hz,
        config.max_duration_mismatch_seconds,
    )
    windows: list[np.ndarray] = []
    window_labels: list[int] = []
    groups: list[str] = []
    skipped_counts = {"no_binary_labels": 0, "mixed_or_low_purity": 0}

    for start in range(0, signals.shape[0] - config.window_samples + 1, config.step_samples):
        end = start + config.window_samples
        label, reason = _majority_binary_label(labels[start:end], config.label_purity_threshold)
        if label is None:
            skipped_counts[reason] += 1
            continue
        windows.append(signals[start:end].T)
        window_labels.append(label)
        groups.append(subject.subject_id)

    if not windows:
        raise PreprocessingError(
            f"Subject {subject.subject_id} produced no valid binary stress windows. "
            f"Skipped windows: {skipped_counts}."
        )
    if any(skipped_counts.values()):
        LOGGER.info("Subject %s skipped windows during label validation: %s", subject.subject_id, skipped_counts)
    return (
        np.stack(windows).astype(np.float32),
        np.asarray(window_labels, dtype=np.int64),
        np.asarray(groups),
        channel_names,
    )


def _subject_split(
    subjects: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    unique = np.asarray(sorted(set(subjects)))
    if unique.size < 3:
        raise PreprocessingError("At least 3 usable WESAD subjects are required for subject-wise train/val/test splits.")

    train_val, test = train_test_split(unique, test_size=test_fraction, random_state=seed)
    relative_val = val_fraction / max(1e-8, 1.0 - test_fraction)
    train, val = train_test_split(train_val, test_size=relative_val, random_state=seed)
    if train.size == 0 or val.size == 0 or test.size == 0:
        raise PreprocessingError(
            f"Empty subject split produced: train={train.size}, val={val.size}, test={test.size}. "
            "Adjust val/test fractions or add more subjects."
        )
    return set(train), set(val), set(test)


def _normalize_with_train_stats(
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


def preprocess_subjects(subjects: list[SubjectSignals], config: PipelineConfig) -> ProcessedDataset:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    channel_names: list[str] | None = None

    for subject in subjects:
        x_subject, y_subject, groups_subject, names = window_subject(subject, config)
        xs.append(x_subject)
        ys.append(y_subject)
        groups.append(groups_subject)
        channel_names = names if channel_names is None else channel_names

    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    groups_all = np.concatenate(groups, axis=0)
    train_subjects, val_subjects, test_subjects = _subject_split(
        groups_all.tolist(),
        config.val_subject_fraction,
        config.test_subject_fraction,
        config.random_seed,
    )

    train_mask = np.isin(groups_all, list(train_subjects))
    val_mask = np.isin(groups_all, list(val_subjects))
    test_mask = np.isin(groups_all, list(test_subjects))
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise PreprocessingError(
            f"Empty window split produced: train={int(train_mask.sum())}, "
            f"val={int(val_mask.sum())}, test={int(test_mask.sum())}."
        )

    x_train, x_val, x_test = _normalize_with_train_stats(x_all[train_mask], x_all[val_mask], x_all[test_mask])
    LOGGER.info(
        "Processed windows: train=%d val=%d test=%d channels=%d samples/window=%d",
        x_train.shape[0],
        x_val.shape[0],
        x_test.shape[0],
        x_train.shape[1],
        x_train.shape[2],
    )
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
        channel_names=channel_names or [],
        target_hz=config.target_hz,
    )


def save_processed(dataset: ProcessedDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x_train=dataset.x_train,
        y_train=dataset.y_train,
        groups_train=dataset.groups_train,
        x_val=dataset.x_val,
        y_val=dataset.y_val,
        groups_val=dataset.groups_val,
        x_test=dataset.x_test,
        y_test=dataset.y_test,
        groups_test=dataset.groups_test,
        channel_names=np.asarray(dataset.channel_names),
        target_hz=np.asarray(dataset.target_hz),
    )


def load_processed(path: Path) -> ProcessedDataset:
    with np.load(path, allow_pickle=False) as data:
        return ProcessedDataset(
            x_train=data["x_train"],
            y_train=data["y_train"],
            groups_train=data["groups_train"],
            x_val=data["x_val"],
            y_val=data["y_val"],
            groups_val=data["groups_val"],
            x_test=data["x_test"],
            y_test=data["y_test"],
            groups_test=data["groups_test"],
            channel_names=data["channel_names"].astype(str).tolist(),
            target_hz=float(data["target_hz"]),
        )


def processed_cache_path(config: PipelineConfig) -> Path:
    name = f"wesad_{config.target_hz:g}hz_{config.window_seconds:g}s_{int(config.overlap * 100)}ov.npz"
    return config.processed_dir / name


def load_or_preprocess_wesad(config: PipelineConfig, force: bool = False) -> ProcessedDataset:
    cache_path = processed_cache_path(config)
    if cache_path.exists() and not force:
        LOGGER.info("Loading cached processed data from %s", cache_path)
        return load_processed(cache_path)

    subjects = load_wesad(config.data_dir)
    dataset = preprocess_subjects(subjects, config)
    save_processed(dataset, cache_path)
    LOGGER.info("Saved processed data to %s", cache_path)
    return dataset


def load_experiment_dataset(
    config: PipelineConfig,
    processed_path: Path | None = None,
    force: bool = False,
) -> ProcessedDataset:
    """Load an explicit processed dataset or build/load the WESAD cache."""

    if processed_path is not None:
        if not processed_path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: {processed_path}. "
                "Generate dummy data with `python -m src.experiments.make_dummy_data` "
                "or omit --processed_path to load/preprocess WESAD."
            )
        LOGGER.info("Loading processed dataset from %s", processed_path)
        return load_processed(processed_path)
    return load_or_preprocess_wesad(config, force=force)
