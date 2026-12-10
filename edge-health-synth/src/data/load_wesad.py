from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


class WesadNotFoundError(FileNotFoundError):
    """Raised when the expected WESAD files are unavailable."""


class WesadFormatError(ValueError):
    """Raised when a WESAD subject file does not match the expected schema."""


WRIST_RATES = {"ACC": 32.0, "BVP": 64.0, "EDA": 4.0, "TEMP": 4.0}
CHEST_RATE = 700.0
WESAD_LABELS = {
    0: "undefined/transient",
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
    5: "ignored/transient",
    6: "ignored/transient",
    7: "ignored/transient",
}
BINARY_LABEL_MAP = {1: 0, 2: 1}


@dataclass
class SubjectSignals:
    """Loaded raw WESAD signals for one subject.

    WESAD stores chest signals at 700 Hz, wrist ACC at 32 Hz, wrist BVP at
    64 Hz, and wrist EDA/TEMP at 4 Hz. Labels are aligned to the chest stream.
    """

    subject_id: str
    signals: dict[str, np.ndarray]
    sampling_rates: dict[str, float]
    labels: np.ndarray
    label_hz: float
    source_path: Path | None = None


def discover_subject_pickles(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        raise WesadNotFoundError(
            f"WESAD directory not found: {data_dir}. Place subject folders under data/raw/WESAD/."
        )
    pickles = sorted(data_dir.glob("S*/S*.pkl"))
    if not pickles:
        pickles = sorted(data_dir.glob("**/*.pkl"))
    if not pickles:
        raise WesadNotFoundError(
            f"No WESAD subject pickle files found under {data_dir}. Expected files like S2/S2.pkl."
        )
    return pickles


def _as_2d(signal: Any, name: str) -> np.ndarray:
    array = np.asarray(signal, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise WesadFormatError(f"Signal {name} must be 1D or 2D, got shape {array.shape}.")
    if array.shape[0] == 0:
        raise WesadFormatError(f"Signal {name} is empty.")
    if not np.isfinite(array).all():
        raise WesadFormatError(f"Signal {name} contains NaN or infinite values.")
    return array


def available_modalities(payload: dict[str, Any]) -> dict[str, list[str]]:
    signal_tree = payload.get("signal", {})
    return {
        "wrist": sorted(signal_tree.get("wrist", {}).keys()),
        "chest": sorted(signal_tree.get("chest", {}).keys()),
    }


def _select_wearable_signals(payload: dict[str, Any], subject_id: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    signals: dict[str, np.ndarray] = {}
    rates: dict[str, float] = {}
    signal_tree = payload.get("signal", {})
    if not isinstance(signal_tree, dict):
        raise WesadFormatError(f"Subject {subject_id}: expected payload['signal'] to be a dictionary.")
    wrist = signal_tree.get("wrist", {})
    chest = signal_tree.get("chest", {})
    if not isinstance(wrist, dict) or not isinstance(chest, dict):
        raise WesadFormatError(f"Subject {subject_id}: expected 'wrist' and 'chest' signal dictionaries.")

    if "EDA" in wrist:
        signals["EDA"] = _as_2d(wrist["EDA"], "wrist/EDA")
        rates["EDA"] = WRIST_RATES["EDA"]
    elif "EDA" in chest:
        signals["EDA"] = _as_2d(chest["EDA"], "chest/EDA")
        rates["EDA"] = CHEST_RATE

    if "TEMP" in wrist:
        signals["TEMP"] = _as_2d(wrist["TEMP"], "wrist/TEMP")
        rates["TEMP"] = WRIST_RATES["TEMP"]
    elif "TEMP" in chest or "Temp" in chest:
        temp_key = "TEMP" if "TEMP" in chest else "Temp"
        signals["TEMP"] = _as_2d(chest[temp_key], f"chest/{temp_key}")
        rates["TEMP"] = CHEST_RATE

    if "ACC" in wrist:
        signals["ACC"] = _as_2d(wrist["ACC"], "wrist/ACC")
        rates["ACC"] = WRIST_RATES["ACC"]
    elif "ACC" in chest:
        signals["ACC"] = _as_2d(chest["ACC"], "chest/ACC")
        rates["ACC"] = CHEST_RATE

    if "BVP" in wrist:
        signals["BVP"] = _as_2d(wrist["BVP"], "wrist/BVP")
        rates["BVP"] = WRIST_RATES["BVP"]
    elif "ECG" in chest:
        signals["ECG"] = _as_2d(chest["ECG"], "chest/ECG")
        rates["ECG"] = CHEST_RATE

    required = {"EDA", "TEMP", "ACC"}
    missing = sorted(required.difference(signals))
    if missing:
        raise WesadFormatError(
            f"Subject {subject_id} is missing required WESAD signals: {', '.join(missing)}. "
            f"Available modalities: {available_modalities(payload)}"
        )
    if "BVP" not in signals and "ECG" not in signals:
        raise WesadFormatError(
            f"Subject {subject_id} is missing both wrist BVP and chest ECG; one cardiac signal is required."
        )
    if signals["ACC"].shape[1] != 3:
        raise WesadFormatError(f"Subject {subject_id}: ACC must have 3 channels, got {signals['ACC'].shape[1]}.")

    return signals, rates


def load_subject_pickle(path: Path) -> SubjectSignals:
    with path.open("rb") as handle:
        payload = pickle.load(handle, encoding="latin1")
    if not isinstance(payload, dict):
        raise WesadFormatError(f"{path} did not contain the expected WESAD dictionary payload.")

    subject_id = str(payload.get("subject", path.stem))
    if "label" not in payload:
        raise WesadFormatError(f"No 'label' array found in {path}.")
    labels = np.asarray(payload.get("label"), dtype=np.int16)
    if labels.ndim != 1:
        raise WesadFormatError(f"Labels for {subject_id} must be 1D, got shape {labels.shape}.")
    if labels.size == 0:
        raise WesadFormatError(f"No labels found in {path}.")
    unknown_labels = sorted(set(np.unique(labels).astype(int)).difference(WESAD_LABELS))
    if unknown_labels:
        raise WesadFormatError(f"Subject {subject_id}: unexpected WESAD labels found: {unknown_labels}.")

    signals, rates = _select_wearable_signals(payload, subject_id)
    return SubjectSignals(
        subject_id=subject_id,
        signals=signals,
        sampling_rates=rates,
        labels=labels,
        label_hz=CHEST_RATE,
        source_path=path,
    )


def load_wesad(data_dir: str | Path, strict: bool = True) -> list[SubjectSignals]:
    """Load all available WESAD subjects from a local dataset directory."""

    root = Path(data_dir)
    subject_paths = discover_subject_pickles(root)
    subjects: list[SubjectSignals] = []
    for path in subject_paths:
        try:
            subjects.append(load_subject_pickle(path))
        except Exception as exc:
            message = f"Failed to load WESAD subject file {path}: {exc}"
            if strict:
                raise WesadFormatError(message) from exc
            LOGGER.warning("%s", message)

    if not subjects:
        raise WesadNotFoundError(f"No usable WESAD subjects loaded from {root}.")
    LOGGER.info("Loaded %d WESAD subjects from %s", len(subjects), root)
    return subjects
