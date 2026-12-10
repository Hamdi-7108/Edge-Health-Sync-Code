from __future__ import annotations

import numpy as np
import torch

from src.models.tcn import CompactTCN, load_tcn_checkpoint, save_tcn_checkpoint
from src.training.evaluate import evaluate_tcn
from src.training.train_classifier import train_tcn_classifier
from src.utils.metrics import count_parameters, flatten_metrics


def test_compact_tcn_forward_and_parameter_count() -> None:
    model = CompactTCN(input_channels=6)
    x = torch.randn(4, 6, 120)

    logits = model(x)

    assert logits.shape == (4, 2)
    assert 0 < count_parameters(model) < 20_000


def test_compact_tcn_checkpoint_round_trip(tmp_path) -> None:
    model = CompactTCN(input_channels=6)
    path = tmp_path / "tcn.pt"

    save_tcn_checkpoint(model, path, metadata={"window_samples": 120})
    loaded, metadata = load_tcn_checkpoint(path)

    assert path.stat().st_size > 0
    assert metadata["window_samples"] == 120
    assert loaded(torch.randn(2, 6, 120)).shape == (2, 2)


def test_train_and_evaluate_tcn_on_dummy_windows() -> None:
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(12, 6, 120)).astype(np.float32)
    y_train = np.asarray([0, 1] * 6, dtype=np.int64)
    x_val = rng.normal(size=(6, 6, 120)).astype(np.float32)
    y_val = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int64)
    x_test = rng.normal(size=(6, 6, 120)).astype(np.float32)
    y_test = np.asarray([0, 1, 0, 1, 0, 1], dtype=np.int64)

    model = train_tcn_classifier(
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=1,
        batch_size=4,
        learning_rate=1e-3,
        random_seed=3,
        device="cpu",
    )
    metrics = flatten_metrics(evaluate_tcn(model, x_test, y_test, batch_size=4, device="cpu"))

    for key in ("accuracy", "precision", "recall", "f1", "auroc", "tn", "fp", "fn", "tp"):
        assert key in metrics
