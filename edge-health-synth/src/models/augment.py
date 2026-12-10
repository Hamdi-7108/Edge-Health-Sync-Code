from __future__ import annotations

import numpy as np


def jitter(x: np.ndarray, rng: np.random.Generator, sigma: float = 0.03) -> np.ndarray:
    return x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)


def scaling(x: np.ndarray, rng: np.random.Generator, sigma: float = 0.1) -> np.ndarray:
    factors = rng.normal(1.0, sigma, size=(x.shape[0], x.shape[1], 1)).astype(np.float32)
    return x * factors


def window_permutation(x: np.ndarray, rng: np.random.Generator, segments: int = 4) -> np.ndarray:
    if x.shape[-1] < segments:
        return x.copy()
    split = np.array_split(np.arange(x.shape[-1]), segments)
    output = np.empty_like(x)
    for idx in range(x.shape[0]):
        order = rng.permutation(segments)
        output[idx] = np.concatenate([x[idx][:, split[pos]] for pos in order], axis=1)
    return output


def same_class_mixup(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    alpha: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.empty_like(x)
    for idx, label in enumerate(y):
        candidates = np.flatnonzero(y == label)
        partner = int(rng.choice(candidates))
        lam = float(rng.beta(alpha, alpha))
        output[idx] = lam * x[idx] + (1.0 - lam) * x[partner]
    return output, y.copy()


def augment_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    ratio: float,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Append synthetic windows to the training set only."""

    if ratio <= 0:
        return x_train, y_train

    rng = np.random.default_rng(random_seed)
    n_augmented = int(round(x_train.shape[0] * ratio))
    indices = rng.choice(x_train.shape[0], size=n_augmented, replace=True)
    x_seed = x_train[indices].copy()
    y_seed = y_train[indices].copy()

    augmented_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    methods = rng.choice(["jitter", "scaling", "mixup", "permutation"], size=n_augmented, replace=True)

    for method in np.unique(methods):
        mask = methods == method
        x_method = x_seed[mask]
        y_method = y_seed[mask]
        if method == "jitter":
            augmented_parts.append(jitter(x_method, rng))
            label_parts.append(y_method)
        elif method == "scaling":
            augmented_parts.append(scaling(x_method, rng))
            label_parts.append(y_method)
        elif method == "mixup":
            mixed, labels = same_class_mixup(x_method, y_method, rng)
            augmented_parts.append(mixed)
            label_parts.append(labels)
        else:
            augmented_parts.append(window_permutation(x_method, rng))
            label_parts.append(y_method)

    x_augmented = np.concatenate(augmented_parts, axis=0).astype(np.float32)
    y_augmented = np.concatenate(label_parts, axis=0).astype(np.int64)
    return np.concatenate([x_train, x_augmented], axis=0), np.concatenate([y_train, y_augmented], axis=0)


def sample_synthetic_examples(
    x_train: np.ndarray,
    y_train: np.ndarray,
    ratio: float,
    num_examples: int,
    random_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a small sample of training-only synthetic examples for visualization."""

    n_available = int(round(x_train.shape[0] * ratio))
    n_examples = min(max(0, num_examples), n_available)
    empty_x = np.empty((0, *x_train.shape[1:]), dtype=np.float32)
    if ratio <= 0 or n_examples == 0:
        return {
            "x_synthetic": empty_x,
            "x_real": empty_x.copy(),
            "y": np.empty((0,), dtype=np.int64),
            "synthetic_ratio": np.empty((0,), dtype=np.float32),
            "augmentation_method": np.empty((0,), dtype="<U16"),
            "source_window_indices": np.empty((0,), dtype=np.int64),
            "mixup_partner_indices": np.empty((0,), dtype=np.int64),
            "mixup_lambda": np.empty((0,), dtype=np.float32),
        }

    rng = np.random.default_rng(random_seed)
    source_indices = rng.choice(x_train.shape[0], size=n_examples, replace=True)
    methods = rng.choice(["jitter", "scaling", "mixup", "permutation"], size=n_examples, replace=True)

    x_real = x_train[source_indices].copy().astype(np.float32)
    y = y_train[source_indices].copy().astype(np.int64)
    x_synthetic = np.empty_like(x_real, dtype=np.float32)
    partner_indices = np.full(n_examples, -1, dtype=np.int64)
    mixup_lambdas = np.full(n_examples, np.nan, dtype=np.float32)

    for idx, method in enumerate(methods):
        source = x_real[idx : idx + 1]
        if method == "jitter":
            x_synthetic[idx] = jitter(source, rng)[0]
        elif method == "scaling":
            x_synthetic[idx] = scaling(source, rng)[0]
        elif method == "mixup":
            candidates = np.flatnonzero(y_train == y[idx])
            partner = int(rng.choice(candidates))
            lam = float(rng.beta(0.2, 0.2))
            partner_indices[idx] = partner
            mixup_lambdas[idx] = lam
            x_synthetic[idx] = (lam * source[0] + (1.0 - lam) * x_train[partner]).astype(np.float32)
        else:
            x_synthetic[idx] = window_permutation(source, rng)[0]

    return {
        "x_synthetic": x_synthetic.astype(np.float32),
        "x_real": x_real,
        "y": y,
        "synthetic_ratio": np.full(n_examples, ratio, dtype=np.float32),
        "augmentation_method": methods.astype("<U16"),
        "source_window_indices": source_indices.astype(np.int64),
        "mixup_partner_indices": partner_indices,
        "mixup_lambda": mixup_lambdas,
    }
