from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from src.agents.base_agent import BaseAgent
from src.models.augment import augment_training_data, sample_synthetic_examples


@dataclass(frozen=True)
class AugmentationAgent(BaseAgent):
    """Agent-style facade for the existing lightweight synthetic augmentation policy."""

    name: ClassVar[str] = "augmentation_agent"
    description: ClassVar[str] = "Apply scoped training-only lightweight wearable-window augmentation."
    role: str = "Apply training-only heuristic synthetic augmentation without changing labels or test data."

    def run(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        ratio: float,
        random_seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.augment(x_train=x_train, y_train=y_train, ratio=ratio, random_seed=random_seed)

    def augment(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        ratio: float,
        random_seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        return augment_training_data(x_train, y_train, ratio=ratio, random_seed=random_seed)

    def examples(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        ratio: float,
        num_examples: int,
        random_seed: int = 42,
    ) -> dict[str, np.ndarray]:
        return sample_synthetic_examples(x_train, y_train, ratio, num_examples, random_seed)

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "agent": self.__class__.__name__,
            "role": self.role,
            "methods": ["jitter", "scaling", "same-class mixup", "temporal permutation"],
            "optional_generative_baselines": ["class-wise compact VAE"],
            "scope": "training split only",
            "not_included": ["GAN", "diffusion", "foundation model"],
        }

    def describe(self) -> dict[str, object]:
        return self.summarize()
