from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend import services
from backend.models import ExperimentCreate, JobStatus


def write_processed_dataset(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x_train = np.zeros((2, 2, 4), dtype=np.float32)
    y_train = np.asarray([0, 1], dtype=np.int64)
    groups_train = np.asarray(["S1", "S2"])
    x_val = np.ones((1, 2, 4), dtype=np.float32)
    y_val = np.asarray([0], dtype=np.int64)
    groups_val = np.asarray(["S3"])
    x_test = np.ones((1, 2, 4), dtype=np.float32) * 2
    y_test = np.asarray([1], dtype=np.int64)
    groups_test = np.asarray(["S4"])
    np.savez_compressed(
        path,
        x_train=x_train,
        y_train=y_train,
        groups_train=groups_train,
        x_val=x_val,
        y_val=y_val,
        groups_val=groups_val,
        x_test=x_test,
        y_test=y_test,
        groups_test=groups_test,
        channel_names=np.asarray(["EDA", "BVP"]),
        target_hz=np.asarray(4.0),
    )


def configure_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    project_root = tmp_path / "project"
    processed_root = project_root / "data" / "processed"
    results_root = project_root / "results"
    uploads_root = processed_root / "uploads"
    jobs_root = results_root / "jobs"
    monkeypatch.setattr(services, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(services, "PROCESSED_ROOT", processed_root)
    monkeypatch.setattr(services, "RESULTS_ROOT", results_root)
    monkeypatch.setattr(services, "UPLOADS_ROOT", uploads_root)
    monkeypatch.setattr(services, "JOBS_ROOT", jobs_root)
    return processed_root, results_root


def test_list_datasets_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    processed_root, _ = configure_roots(monkeypatch, tmp_path)
    dataset_path = processed_root / "dummy" / "dummy_processed.npz"
    write_processed_dataset(dataset_path)

    services.validate_processed_dataset(dataset_path)
    datasets = services.list_datasets()

    assert len(datasets) == 1
    assert datasets[0].samples == 4
    assert datasets[0].channels == ["EDA", "BVP"]


def test_invalid_dataset_validation_fails(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.npz"
    np.savez_compressed(invalid_path, x_train=np.zeros((1, 2, 3)))

    with pytest.raises(ValueError, match="Missing required arrays"):
        services.validate_processed_dataset(invalid_path)


def test_experiment_results_and_synthetic_examples(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, results_root = configure_roots(monkeypatch, tmp_path)
    run_dir = results_root / "dummy"
    tables_dir = run_dir / "tables"
    synthetic_dir = run_dir / "synthetic"
    tables_dir.mkdir(parents=True)
    synthetic_dir.mkdir(parents=True)
    (tables_dir / "synthetic_aug_metrics.csv").write_text(
        "model,synthetic_ratio,accuracy,precision,recall,f1\nrandom_forest,0.25,1.0,1.0,1.0,1.0\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        synthetic_dir / "synthetic_examples.npz",
        x_synthetic=np.zeros((1, 2, 4), dtype=np.float32),
        x_real=np.ones((1, 2, 4), dtype=np.float32),
        labels=np.asarray([1]),
        channel_names=np.asarray(["EDA", "BVP"]),
        synthetic_ratio=np.asarray([0.25]),
        augmentation_method=np.asarray(["jitter"]),
        source_window_indices=np.asarray([3]),
        target_hz=np.asarray(4.0),
    )

    experiment_id = services.stable_id(run_dir)
    results = services.experiment_results(experiment_id)
    sample = services.synthetic_examples(experiment_id, 0)

    assert results["experiment"]["has_synthetic_samples"] is True
    assert results["experiment"]["has_tcn_checkpoint"] is False
    assert results["tables"]["synthetic_aug"][0]["f1"] == 1.0
    assert sample["count"] == 1
    assert sample["channels"] == ["EDA", "BVP"]
    assert sample["real"] is not None


def test_build_command() -> None:
    payload = ExperimentCreate(
        experiment_type="synthetic_aug",
        dataset_path="data/processed/dummy/dummy_processed.npz",
        output_dir="results/web",
        ratios=[0.0, 0.25],
        epochs=1,
        model="rf",
        rf_n_jobs=1,
        save_synthetic_examples=True,
        num_synthetic_examples=4,
    )

    command = services.build_command(payload)

    assert "src.experiments.run_synthetic_aug" in command
    assert "--save_synthetic_examples" in command
    assert command[command.index("--rf_n_jobs") + 1] == "1"


def test_build_baseline_command_allows_optional_tcn() -> None:
    payload = ExperimentCreate(
        experiment_type="baseline",
        dataset_path="data/processed/dummy/dummy_processed.npz",
        output_dir="results/wesad_tcn",
        model="tcn",
        epochs=1,
    )

    command = services.build_command(payload)

    assert "src.experiments.run_baseline" in command
    assert command[command.index("--models") + 1] == "tcn"


def test_build_resource_eval_command_allows_optional_tcn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, results_root = configure_roots(monkeypatch, tmp_path)
    checkpoint_path = results_root / "wesad_tcn" / "models" / "tcn.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(b"checkpoint")
    payload = ExperimentCreate(
        experiment_type="resource_eval",
        dataset_path="data/processed/dummy/dummy_processed.npz",
        output_dir="results/wesad_tcn",
        model="tcn",
        epochs=1,
    )

    command = services.build_command(payload)

    assert "src.experiments.run_resource_eval" in command
    assert command[command.index("--model_type") + 1] == "tcn"
    assert command[command.index("--model_path") + 1] == str(checkpoint_path)
    assert command[command.index("--output_filename") + 1] == "resource_metrics_tcn.csv"


def test_build_commands_allow_tcn_synthetic_and_limited_data() -> None:
    synthetic_payload = ExperimentCreate(
        experiment_type="synthetic_aug",
        dataset_path="data/processed/dummy/dummy_processed.npz",
        output_dir="results/web",
        model="tcn",
        epochs=1,
    )
    limited_payload = ExperimentCreate(
        experiment_type="limited_data",
        dataset_path="data/processed/dummy/dummy_processed.npz",
        output_dir="results/web",
        model="all",
        epochs=1,
    )

    synthetic_command = services.build_command(synthetic_payload)
    limited_command = services.build_command(limited_payload)

    assert "src.experiments.run_synthetic_aug" in synthetic_command
    assert synthetic_command[synthetic_command.index("--models") + 1] == "tcn"
    assert "src.experiments.run_limited_data" in limited_command
    assert limited_command[limited_command.index("--models") + 1] == "all"


def test_experiment_summary_reports_tcn_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, results_root = configure_roots(monkeypatch, tmp_path)
    run_dir = results_root / "wesad_tcn"
    tables_dir = run_dir / "tables"
    models_dir = run_dir / "models"
    tables_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)
    (tables_dir / "baseline_metrics.csv").write_text(
        "model,f1,accuracy\ncompact_tcn,0.9556,0.9668\n",
        encoding="utf-8",
    )
    (models_dir / "tcn.pt").write_bytes(b"checkpoint")

    summary = services.experiment_summary(run_dir)

    assert summary.has_tcn_checkpoint is True
    assert summary.model == "compact_tcn"


def test_model_to_dict_compatibility() -> None:
    payload = services.model_to_dict(ExperimentCreate())

    assert isinstance(payload, dict)
    assert payload["experiment_type"] == "synthetic_aug"


def test_persisted_jobs_are_loaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, results_root = configure_roots(monkeypatch, tmp_path)
    services.JOBS.clear()
    services.JOB_QUEUES.clear()
    job = JobStatus(
        id="job123",
        status="complete",
        command=["python", "-m", "src.experiments.run_baseline"],
        output_dir="results/web",
        return_code=0,
        started_at=10.0,
        ended_at=12.0,
        log_path="results/jobs/job123.log",
        events=[{"type": "status", "status": "complete"}],
    )
    jobs_root = results_root / "jobs"
    jobs_root.mkdir(parents=True)
    (jobs_root / "job123.json").write_text(json.dumps(services.model_to_dict(job)), encoding="utf-8")

    services.load_persisted_jobs()

    assert services.JOBS["job123"].status == "complete"
    assert services.JOB_QUEUES["job123"] == []
    assert services.list_jobs()[0].id == "job123"


def test_list_jobs_sorts_recent_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_roots(monkeypatch, tmp_path)
    services.JOBS.clear()
    services.JOB_QUEUES.clear()
    services.JOBS["old"] = JobStatus(id="old", status="complete", command=[], output_dir="results/old", started_at=10.0)
    services.JOBS["new"] = JobStatus(id="new", status="running", command=[], output_dir="results/new", started_at=20.0)

    assert [job.id for job in services.list_jobs()] == ["new", "old"]
