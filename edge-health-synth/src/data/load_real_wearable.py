from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


SIGNAL_ALIASES = {
    "EDA": ("eda", "gsr", "electrodermal", "skin_conductance"),
    "TEMP": ("temp", "temperature", "skin_temp"),
    "BVP": ("bvp", "ppg", "blood_volume"),
    "HR": ("hr", "heart_rate", "heartrate", "pulse"),
    "ACC_0": ("acc_x", "accel_x", "accelerometer_x", "x"),
    "ACC_1": ("acc_y", "accel_y", "accelerometer_y", "y"),
    "ACC_2": ("acc_z", "accel_z", "accelerometer_z", "z"),
}

TIME_ALIASES = ("timestamp", "time", "datetime", "date_time", "unix_time", "seconds", "t")


@dataclass
class RealWearableData:
    frame: pd.DataFrame
    signal_columns: list[str]
    channel_names: list[str]
    target_hz: float
    source_path: Path
    labeled: bool = False


def _normalized(value: str) -> str:
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def detect_time_column(columns: list[str]) -> str | None:
    normalized = {_normalized(column): column for column in columns}
    for alias in TIME_ALIASES:
        if alias in normalized:
            return normalized[alias]
    return None


def detect_signal_columns(columns: list[str]) -> dict[str, str]:
    normalized = {_normalized(column): column for column in columns}
    detected: dict[str, str] = {}
    for canonical, aliases in SIGNAL_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                detected[canonical] = normalized[alias]
                break
    return detected


def _time_index(frame: pd.DataFrame, time_column: str | None, sample_hz: float | None) -> pd.TimedeltaIndex:
    if time_column is None:
        if sample_hz is None or sample_hz <= 0:
            raise ValueError("A timestamp column or positive --sample_hz is required.")
        seconds = np.arange(frame.shape[0], dtype=np.float64) / sample_hz
        return pd.to_timedelta(seconds, unit="s")

    series = frame[time_column]
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        values = numeric.astype(float).to_numpy()
        if values.size > 1 and np.nanmedian(np.diff(values)) > 1e3:
            values = values / 1000.0
        values = values - values[0]
        return pd.to_timedelta(values, unit="s")

    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Could not parse timestamp column: {time_column}")
    return parsed - parsed.iloc[0]


def load_real_wearable_csv(
    csv_path: str | Path,
    target_hz: float = 4.0,
    sample_hz: float | None = None,
    time_column: str | None = None,
    signal_columns: dict[str, str] | None = None,
) -> RealWearableData:
    path = Path(csv_path)
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"CSV file is empty: {path}")

    time_column = time_column or detect_time_column(frame.columns.tolist())
    detected = signal_columns or detect_signal_columns(frame.columns.tolist())
    if not detected:
        raise ValueError("No wearable signal columns were detected. Provide columns named like EDA/GSR, TEMP, BVP/PPG/HR, ACC_X/Y/Z.")

    index = _time_index(frame, time_column, sample_hz)
    values = pd.DataFrame(index=index)
    channel_names: list[str] = []
    for canonical, column in detected.items():
        values[canonical] = pd.to_numeric(frame[column], errors="coerce")
        channel_names.append(canonical)
    values = values.sort_index().interpolate(limit_direction="both").dropna()
    if values.empty:
        raise ValueError("No finite wearable signal values remained after parsing.")

    resampled = values.resample(pd.Timedelta(seconds=1.0 / target_hz)).mean().interpolate(limit_direction="both")
    resampled.insert(0, "time_seconds", resampled.index.total_seconds())
    return RealWearableData(
        frame=resampled.reset_index(drop=True),
        signal_columns=[detected[name] for name in channel_names],
        channel_names=channel_names,
        target_hz=target_hz,
        source_path=path,
        labeled="label" in {_normalized(column) for column in frame.columns},
    )


def save_unlabeled_npz(data: RealWearableData, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = data.frame[data.channel_names].to_numpy(dtype=np.float32).T[None, :, :]
    np.savez_compressed(
        output_path,
        x_unlabeled=x,
        channel_names=np.asarray(data.channel_names),
        target_hz=np.asarray(data.target_hz),
        source_path=np.asarray(str(data.source_path)),
        labeled=np.asarray(data.labeled),
    )
