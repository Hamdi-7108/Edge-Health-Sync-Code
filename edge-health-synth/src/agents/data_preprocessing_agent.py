from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from src.agents.base_agent import BaseAgent
from src.data.preprocess import ProcessedDataset, load_experiment_dataset
from src.utils.config import PipelineConfig


@dataclass(frozen=True)
class DataPreprocessingAgent(BaseAgent):
    """Agent-style facade for WESAD loading, validation, resampling, and windowing."""

    name: ClassVar[str] = "data_preprocessing_agent"
    description: ClassVar[str] = "Prepare WESAD wearable windows for binary stress/non-stress experiments."
    config: PipelineConfig

    role: str = "Prepare subject-wise WESAD windows for stress vs non-stress experiments."

    def run(self, processed_path: Path | None = None, force: bool = False) -> ProcessedDataset:
        return self.load_dataset(processed_path=processed_path, force=force)

    def load_dataset(self, processed_path: Path | None = None, force: bool = False) -> ProcessedDataset:
        return load_experiment_dataset(self.config, processed_path=processed_path, force=force)

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "agent": self.__class__.__name__,
            "role": self.role,
            "dataset": "WESAD binary stress vs non-stress",
            "signals": ["EDA", "TEMP", "ACC_0", "ACC_1", "ACC_2", "BVP"],
            "target_hz": self.config.target_hz,
            "window_seconds": self.config.window_seconds,
            "overlap": self.config.overlap,
            "label_purity_threshold": self.config.label_purity_threshold,
            "split": "subject-wise train/validation/test",
        }

    def describe(self) -> dict[str, object]:
        return self.summarize()
