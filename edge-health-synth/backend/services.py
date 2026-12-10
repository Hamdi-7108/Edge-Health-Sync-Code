from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import HTTPException, UploadFile

from backend.models import DatasetPreview, DatasetSummary, ExperimentCreate, ExperimentSummary, JobStatus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
PROCESSED_ROOT = DATA_ROOT / "processed"
RESULTS_ROOT = PROJECT_ROOT / "results"
JOBS_ROOT = RESULTS_ROOT / "jobs"
UPLOADS_ROOT = PROCESSED_ROOT / "uploads"

LABEL_NAMES = {0: "non-stress", 1: "stress"}
TABLE_FILES = {
    "baseline": "baseline_metrics.csv",
    "synthetic_aug": "synthetic_aug_metrics.csv",
    "vae_aug": "vae_aug_metrics.csv",
    "vae_training_losses": "vae_training_losses.csv",
    "limited_data": "limited_data_metrics.csv",
    "augmentation_ablation": "augmentation_ablation_metrics.csv",
    "resource": "resource_metrics.csv",
    "resource_tcn": "resource_metrics_tcn.csv",
    "edge_benchmark": "edge_benchmark_metrics.csv",
}
SYNTHETIC_EXAMPLE_FILES = ("synthetic_examples.npz", "vae_examples.npz")
HIDDEN_RESULT_DIR_NAMES = {"wesad_vae_smoke", "wesad_vae_smoke_stronger"}

JOBS: dict[str, JobStatus] = {}
JOB_QUEUES: dict[str, list[asyncio.Queue[dict[str, str | int | float | None]]]] = {}


REQUIRED_DATASET_KEYS = {
    "x_train",
    "y_train",
    "groups_train",
    "x_val",
    "y_val",
    "groups_val",
    "x_test",
    "y_test",
    "groups_test",
    "channel_names",
    "target_hz",
}


def model_to_dict(model: Any) -> dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    if PROJECT_ROOT.resolve() not in resolved.parents and resolved != PROJECT_ROOT.resolve():
        raise HTTPException(status_code=400, detail="Path must stay inside the project directory")
    return resolved


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def stable_id(path: Path) -> str:
    return hashlib.sha1(relative_path(path).encode("utf-8")).hexdigest()[:12]


def job_path(job_id: str) -> Path:
    return JOBS_ROOT / f"{job_id}.json"


def save_job(job: JobStatus) -> None:
    JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    job_path(job.id).write_text(json.dumps(model_to_dict(job), indent=2), encoding="utf-8")


def load_persisted_jobs() -> None:
    if not JOBS_ROOT.exists():
        return
    for path in sorted(JOBS_ROOT.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            job = JobStatus(**payload)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        JOBS[job.id] = job
        JOB_QUEUES.setdefault(job.id, [])


def list_jobs() -> list[JobStatus]:
    return sorted(
        JOBS.values(),
        key=lambda job: job.started_at or job.ended_at or 0.0,
        reverse=True,
    )


def dataset_paths() -> list[Path]:
    if not PROCESSED_ROOT.exists():
        return []
    return sorted(PROCESSED_ROOT.rglob("*.npz"))


def dataset_by_id(dataset_id: str) -> Path:
    for path in dataset_paths():
        if stable_id(path) == dataset_id:
            return path
    raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")


def load_dataset_summary(path: Path) -> DatasetSummary:
    with np.load(path, allow_pickle=False) as data:
        channels = data["channel_names"].astype(str).tolist() if "channel_names" in data else []
        target_hz = float(data["target_hz"]) if "target_hz" in data else None
        splits: dict[str, int] = {}
        class_counts: dict[str, int] = {}
        total = 0
        window_size = 0
        for split in ("train", "val", "test"):
            x_key = f"x_{split}"
            y_key = f"y_{split}"
            if x_key not in data or y_key not in data:
                continue
            x = data[x_key]
            y = data[y_key]
            splits[split] = int(x.shape[0])
            total += int(x.shape[0])
            window_size = int(x.shape[-1])
            values, counts = np.unique(y, return_counts=True)
            for value, count in zip(values, counts):
                label = LABEL_NAMES.get(int(value), str(int(value)))
                class_counts[label] = class_counts.get(label, 0) + int(count)
        return DatasetSummary(
            id=stable_id(path),
            name=path.stem,
            path=relative_path(path),
            samples=total,
            channels=channels,
            classes=class_counts,
            splits=splits,
            window_size=window_size,
            target_hz=target_hz,
        )


def list_datasets(query: Optional[str] = None) -> list[DatasetSummary]:
    summaries = [load_dataset_summary(path) for path in dataset_paths()]
    if query:
        needle = query.lower()
        summaries = [
            item
            for item in summaries
            if needle in item.name.lower() or needle in item.path.lower()
        ]
    return summaries


def load_dataset_preview(dataset_id: str, split: str = "train", index: int = 0) -> DatasetPreview:
    path = dataset_by_id(dataset_id)
    with np.load(path, allow_pickle=False) as data:
        x_key = f"x_{split}"
        y_key = f"y_{split}"
        group_key = f"groups_{split}"
        if x_key not in data:
            raise HTTPException(status_code=404, detail=f"Split not found: {split}")
        x = data[x_key]
        if x.shape[0] == 0:
            raise HTTPException(status_code=404, detail=f"Split is empty: {split}")
        idx = max(0, min(index, x.shape[0] - 1))
        channels = data["channel_names"].astype(str).tolist() if "channel_names" in data else [
            f"channel_{channel_idx}" for channel_idx in range(x.shape[1])
        ]
        target_hz = float(data["target_hz"]) if "target_hz" in data else None
        time_axis = np.arange(x.shape[-1]) / target_hz if target_hz else np.arange(x.shape[-1])
        values = {
            channels[channel_idx] if channel_idx < len(channels) else f"channel_{channel_idx}": x[idx, channel_idx].astype(float).round(5).tolist()
            for channel_idx in range(x.shape[1])
        }
        return DatasetPreview(
            id=stable_id(path),
            name=path.stem,
            channels=channels,
            target_hz=target_hz,
            split=split,
            index=int(idx),
            label=int(data[y_key][idx]) if y_key in data else None,
            subject=str(data[group_key][idx]) if group_key in data else None,
            values=values,
            time=time_axis.astype(float).round(5).tolist(),
        )


def validate_processed_dataset(path: Path) -> None:
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(REQUIRED_DATASET_KEYS.difference(data.files))
            if missing:
                raise ValueError(f"Missing required arrays: {', '.join(missing)}")

            channel_names = data["channel_names"]
            if channel_names.ndim != 1 or channel_names.size == 0:
                raise ValueError("channel_names must be a non-empty 1D array")

            for split in ("train", "val", "test"):
                x = data[f"x_{split}"]
                y = data[f"y_{split}"]
                groups = data[f"groups_{split}"]
                if x.ndim != 3:
                    raise ValueError(f"x_{split} must have shape windows x channels x samples")
                if y.ndim != 1 or groups.ndim != 1:
                    raise ValueError(f"y_{split} and groups_{split} must be 1D arrays")
                if x.shape[0] != y.shape[0] or x.shape[0] != groups.shape[0]:
                    raise ValueError(
                        f"{split} split length mismatch: x={x.shape[0]}, y={y.shape[0]}, groups={groups.shape[0]}"
                    )
                if x.shape[1] != channel_names.size:
                    raise ValueError(
                        f"{split} channel mismatch: x has {x.shape[1]} channels, channel_names has {channel_names.size}"
                    )
            float(data["target_hz"])
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read processed dataset: {exc}") from exc


def is_uploaded_dataset(path: Path) -> bool:
    uploads_root = UPLOADS_ROOT.resolve()
    resolved = path.resolve()
    return resolved == uploads_root or uploads_root in resolved.parents


def save_upload(file: UploadFile) -> DatasetSummary:
    if not file.filename or not file.filename.endswith(".npz"):
        raise HTTPException(status_code=400, detail="Only .npz processed datasets are supported")
    UPLOADS_ROOT.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_ROOT / Path(file.filename).name
    with target.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)
    try:
        validate_processed_dataset(target)
    except ValueError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid processed dataset: {exc}") from exc
    return load_dataset_summary(target)


def delete_dataset(dataset_id: str) -> None:
    path = dataset_by_id(dataset_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
    if not is_uploaded_dataset(path):
        raise HTTPException(status_code=403, detail="Only uploaded datasets can be deleted")
    path.unlink()


def read_table(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    return json.loads(frame.where(pd.notnull(frame), None).to_json(orient="records"))


def result_dirs() -> list[Path]:
    if not RESULTS_ROOT.exists():
        return []
    return sorted(
        path
        for path in RESULTS_ROOT.iterdir()
        if path.is_dir() and (path / "tables").exists() and path.name not in HIDDEN_RESULT_DIR_NAMES
    )


def experiment_summary(path: Path) -> ExperimentSummary:
    tables_dir = path / "tables"
    rows: list[dict[str, Any]] = []
    for table_name in TABLE_FILES.values():
        rows.extend(read_table(tables_dir / table_name))
    best = max(rows, key=lambda row: row.get("f1") or 0.0, default={})
    created_at = max((item.stat().st_mtime for item in path.rglob("*") if item.is_file()), default=None)
    return ExperimentSummary(
        id=stable_id(path),
        name=path.name,
        path=relative_path(path),
        status="complete" if rows else "empty",
        has_synthetic_samples=synthetic_examples_path(path) is not None,
        has_tcn_checkpoint=(path / "models" / "tcn.pt").exists(),
        created_at=created_at,
        model=best.get("model"),
        dataset=best.get("dataset"),
        synthetic_ratio=best.get("synthetic_ratio"),
        accuracy=best.get("accuracy"),
        f1=best.get("f1"),
    )


def experiment_by_id(experiment_id: str) -> Path:
    for path in result_dirs():
        if stable_id(path) == experiment_id:
            return path
    raise HTTPException(status_code=404, detail=f"Experiment not found: {experiment_id}")


def experiment_results(experiment_id: str) -> dict[str, Any]:
    path = experiment_by_id(experiment_id)
    tables = {key: read_table(path / "tables" / filename) for key, filename in TABLE_FILES.items()}
    figures = [
        relative_path(item)
        for item in sorted((path / "figures").glob("*"))
        if item.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    return {"experiment": model_to_dict(experiment_summary(path)), "tables": tables, "figures": figures}


def synthetic_examples_path(experiment_path: Path) -> Path | None:
    synthetic_dir = experiment_path / "synthetic"
    for filename in SYNTHETIC_EXAMPLE_FILES:
        path = synthetic_dir / filename
        if path.exists():
            return path
    return None


def synthetic_examples(experiment_id: str, index: int = 0) -> dict[str, Any]:
    path = synthetic_examples_path(experiment_by_id(experiment_id))
    if path is None:
        raise HTTPException(status_code=404, detail="Synthetic examples file not found")
    with np.load(path, allow_pickle=False) as data:
        x_synthetic = data["x_synthetic"]
        idx = max(0, min(index, x_synthetic.shape[0] - 1))
        channels = data["channel_names"].astype(str).tolist() if "channel_names" in data else [
            f"channel_{channel_idx}" for channel_idx in range(x_synthetic.shape[1])
        ]
        target_hz = float(data["target_hz"]) if "target_hz" in data else None
        time_axis = np.arange(x_synthetic.shape[-1]) / target_hz if target_hz else np.arange(x_synthetic.shape[-1])
        real = data["x_real"][idx] if "x_real" in data else None
        return {
            "count": int(x_synthetic.shape[0]),
            "index": int(idx),
            "channels": channels,
            "target_hz": target_hz,
            "label": int(data["labels"][idx]) if "labels" in data else None,
            "synthetic_ratio": float(data["synthetic_ratio"][idx]) if "synthetic_ratio" in data else None,
            "augmentation_method": str(data["augmentation_method"][idx]) if "augmentation_method" in data else None,
            "source_window_index": int(data["source_window_indices"][idx]) if "source_window_indices" in data else None,
            "time": time_axis.astype(float).round(5).tolist(),
            "synthetic": {
                channels[channel_idx] if channel_idx < len(channels) else f"channel_{channel_idx}": x_synthetic[idx, channel_idx].astype(float).round(5).tolist()
                for channel_idx in range(x_synthetic.shape[1])
            },
            "real": None if real is None else {
                channels[channel_idx] if channel_idx < len(channels) else f"channel_{channel_idx}": real[channel_idx].astype(float).round(5).tolist()
                for channel_idx in range(real.shape[0])
            },
        }


def build_command(payload: ExperimentCreate) -> list[str]:
    if payload.experiment_type not in {"baseline", "synthetic_aug", "limited_data", "resource_eval"}:
        raise HTTPException(status_code=400, detail=f"Unsupported experiment type: {payload.experiment_type}")
    if payload.model not in {"rf", "cnn", "tcn", "both", "all"}:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {payload.model}")
    if payload.experiment_type == "resource_eval" and payload.model not in {"cnn", "tcn"}:
        raise HTTPException(
            status_code=400,
            detail="Resource evaluation runs one checkpoint at a time. Select Compact CNN or Compact TCN.",
        )

    command = [sys.executable, "-m"]
    if payload.experiment_type == "baseline":
        command.extend([
            "src.experiments.run_baseline",
            "--processed_path", payload.dataset_path,
            "--output_dir", payload.output_dir,
            "--cnn_epochs", str(payload.epochs),
            "--models", payload.model,
            "--rf_n_jobs", str(payload.rf_n_jobs),
        ])
    elif payload.experiment_type == "synthetic_aug":
        command.extend([
            "src.experiments.run_synthetic_aug",
            "--processed_path", payload.dataset_path,
            "--output_dir", payload.output_dir,
            "--ratios", *[str(ratio) for ratio in payload.ratios],
            "--cnn_epochs", str(payload.epochs),
            "--models", payload.model,
            "--rf_n_jobs", str(payload.rf_n_jobs),
        ])
        if payload.save_synthetic_examples:
            command.extend(["--save_synthetic_examples", "--num_synthetic_examples", str(payload.num_synthetic_examples)])
    elif payload.experiment_type == "limited_data":
        command.extend([
            "src.experiments.run_limited_data",
            "--processed_path", payload.dataset_path,
            "--output_dir", payload.output_dir,
            "--fractions", *[str(fraction) for fraction in payload.fractions],
            "--synthetic_ratio", str(payload.synthetic_ratio),
            "--cnn_epochs", str(payload.epochs),
            "--models", payload.model,
            "--rf_n_jobs", str(payload.rf_n_jobs),
        ])
    else:
        model_type = "tcn" if payload.model == "tcn" else "cnn"
        if model_type == "tcn":
            checkpoint_path = PROJECT_ROOT / "results" / "wesad_tcn" / "models" / "tcn.pt"
            if not checkpoint_path.exists():
                raise HTTPException(
                    status_code=400,
                    detail="Run the Compact TCN baseline first to create results/wesad_tcn/models/tcn.pt.",
                )
            output_filename = "resource_metrics_tcn.csv"
        else:
            checkpoint_path = project_path(payload.output_dir) / "models" / "cnn.pt"
            output_filename = "resource_metrics.csv"
        command.extend([
            "src.experiments.run_resource_eval",
            "--processed_path", payload.dataset_path,
            "--output_dir", payload.output_dir,
            "--model_type", model_type,
            "--model_path", str(checkpoint_path),
            "--output_filename", output_filename,
        ])
    return command


async def publish(job_id: str, event: dict[str, str | int | float | None]) -> None:
    JOBS[job_id].events.append(event)
    JOBS[job_id].events = JOBS[job_id].events[-200:]
    save_job(JOBS[job_id])
    for queue in JOB_QUEUES.get(job_id, []):
        await queue.put(event)


async def run_job(job_id: str) -> None:
    job = JOBS[job_id]
    job.status = "running"
    job.started_at = time.time()
    save_job(job)
    await publish(job_id, {"type": "status", "status": "running", "timestamp": time.time()})
    process = await asyncio.create_subprocess_exec(
        *job.command,
        cwd=PROJECT_ROOT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert process.stdout is not None
    log_file = None
    if job.log_path:
        log_path = project_path(job.log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a", encoding="utf-8")
    async for line in process.stdout:
        text = line.decode("utf-8", errors="replace").strip()
        if log_file is not None:
            log_file.write(text + "\n")
            log_file.flush()
        await publish(job_id, {"type": "log", "message": text, "timestamp": time.time()})
    if log_file is not None:
        log_file.close()
    return_code = await process.wait()
    job.return_code = return_code
    job.status = "complete" if return_code == 0 else "failed"
    job.ended_at = time.time()
    save_job(job)
    await publish(job_id, {"type": "status", "status": job.status, "return_code": return_code, "timestamp": time.time()})


def create_job(payload: ExperimentCreate) -> JobStatus:
    output_dir = project_path(payload.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = hashlib.sha1(f"{payload.name}-{time.time()}".encode("utf-8")).hexdigest()[:12]
    log_path = JOBS_ROOT / f"{job_id}.log"
    job = JobStatus(
        id=job_id,
        status="queued",
        command=build_command(payload),
        output_dir=relative_path(output_dir),
        log_path=relative_path(log_path),
        events=[],
    )
    JOBS[job_id] = job
    JOB_QUEUES[job_id] = []
    save_job(job)
    asyncio.create_task(run_job(job_id))
    return job


load_persisted_jobs()
