from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from src.agents.base_agent import BaseAgent
from src.models.baseline import train_random_forest
from src.training.evaluate import evaluate_cnn, evaluate_random_forest
from src.training.train_classifier import train_cnn_classifier


@dataclass(frozen=True)
class TrainingEvaluationAgent(BaseAgent):
    """Agent facade for Random Forest and compact CNN training/evaluation."""

    name: ClassVar[str] = "training_evaluation_agent"
    description: ClassVar[str] = "Train and evaluate the scoped Random Forest and Compact CNN baselines."
    role: str = "Train the scoped WESAD baselines and evaluate held-out test performance."

    def run(self, model_name: str, **kwargs: object) -> object:
        normalized = model_name.lower().replace("-", "_").replace(" ", "_")
        if normalized in {"random_forest", "rf"}:
            return self.train_random_forest(
                kwargs["x_train"],
                kwargs["y_train"],
                random_seed=int(kwargs.get("random_seed", 42)),
                n_jobs=int(kwargs.get("n_jobs", 1)),
            )
        if normalized in {"compact_cnn", "cnn"}:
            return self.train_compact_cnn(
                kwargs["x_train"],
                kwargs["y_train"],
                kwargs["x_val"],
                kwargs["y_val"],
                epochs=int(kwargs.get("epochs", 20)),
                random_seed=int(kwargs.get("random_seed", 42)),
            )
        raise ValueError("model_name must be 'random_forest' or 'compact_cnn'.")

    def train_random_forest(self, x_train: np.ndarray, y_train: np.ndarray, random_seed: int = 42, n_jobs: int = 1):
        return train_random_forest(x_train, y_train, random_seed=random_seed, n_jobs=n_jobs)

    def evaluate_random_forest(self, model: object, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        return evaluate_random_forest(model, x_test, y_test)

    def train_compact_cnn(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 20,
        random_seed: int = 42,
    ):
        return train_cnn_classifier(x_train, y_train, x_val, y_val, epochs=epochs, random_seed=random_seed, device="cpu")

    def evaluate_compact_cnn(self, model: object, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, object]:
        return evaluate_cnn(model, x_test, y_test, device="cpu")

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "agent": self.__class__.__name__,
            "role": self.role,
            "models": ["Random Forest", "Compact CNN"],
            "metrics": ["accuracy", "precision", "recall", "F1", "AUROC", "confusion matrix"],
            "validation_policy": "CNN checkpoint selected by validation F1; final metrics on held-out test subjects",
        }

    def describe(self) -> dict[str, object]:
        return self.summarize()
