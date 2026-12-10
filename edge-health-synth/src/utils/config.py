from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    """Central configuration for the first WESAD milestone."""

    data_dir: Path = Path("data/raw/WESAD")
    processed_dir: Path = Path("data/processed")
    output_dir: Path = Path("results")
    target_hz: float = 4.0
    window_seconds: float = 30.0
    overlap: float = 0.5
    label_purity_threshold: float = 0.8
    max_duration_mismatch_seconds: float = 10.0
    val_subject_fraction: float = 0.2
    test_subject_fraction: float = 0.2
    random_seed: int = 42
    modalities: tuple[str, ...] = ("EDA", "TEMP", "ACC", "BVP_OR_ECG")
    rf_estimators: int = 300
    cnn_epochs: int = 20
    cnn_batch_size: int = 64
    cnn_learning_rate: float = 1e-3
    synthetic_ratios: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)
    limited_data_fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
    channel_names: tuple[str, ...] = field(default_factory=tuple)

    @property
    def window_samples(self) -> int:
        return int(round(self.target_hz * self.window_seconds))

    @property
    def step_samples(self) -> int:
        return max(1, int(round(self.window_samples * (1.0 - self.overlap))))


def ensure_output_dirs(output_dir: Path) -> None:
    for subdir in ("tables", "figures", "logs", "models"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def make_config(
    data_dir: str | Path = "data/raw/WESAD",
    processed_dir: str | Path = "data/processed",
    output_dir: str | Path = "results",
    target_hz: float = 4.0,
    window_seconds: float = 30.0,
    overlap: float = 0.5,
    label_purity_threshold: float = 0.8,
    max_duration_mismatch_seconds: float = 10.0,
    random_seed: int = 42,
) -> PipelineConfig:
    return PipelineConfig(
        data_dir=Path(data_dir),
        processed_dir=Path(processed_dir),
        output_dir=Path(output_dir),
        target_hz=target_hz,
        window_seconds=window_seconds,
        overlap=overlap,
        label_purity_threshold=label_purity_threshold,
        max_duration_mismatch_seconds=max_duration_mismatch_seconds,
        random_seed=random_seed,
    )
