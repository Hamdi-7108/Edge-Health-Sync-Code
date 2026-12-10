from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier


FEATURE_NAMES = ("mean", "std", "min", "max", "range", "median", "energy")


def extract_window_features(x: np.ndarray) -> np.ndarray:
    """Extract simple per-channel features from windows shaped (N, C, T)."""

    mean = x.mean(axis=2)
    std = x.std(axis=2)
    min_value = x.min(axis=2)
    max_value = x.max(axis=2)
    value_range = max_value - min_value
    median = np.median(x, axis=2)
    energy = np.mean(np.square(x), axis=2)
    return np.concatenate([mean, std, min_value, max_value, value_range, median, energy], axis=1)


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 300,
    random_seed: int = 42,
    n_jobs: int = 1,
) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_seed,
        class_weight="balanced",
        n_jobs=n_jobs,
    )
    model.fit(extract_window_features(x_train), y_train)
    return model


def predict_random_forest(model: RandomForestClassifier, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = extract_window_features(x)
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return predictions, probabilities
