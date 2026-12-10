from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field


EventValue = Union[str, int, float, None]


class DatasetSummary(BaseModel):
    id: str
    name: str
    path: str
    samples: int
    channels: list[str]
    classes: dict[str, int]
    splits: dict[str, int]
    window_size: int
    target_hz: Optional[float] = None


class DatasetPreview(BaseModel):
    id: str
    name: str
    channels: list[str]
    target_hz: Optional[float] = None
    split: str
    index: int
    label: Optional[int] = None
    subject: Optional[str] = None
    values: dict[str, list[float]]
    time: list[float]


class ExperimentCreate(BaseModel):
    name: str = "experiment"
    dataset_path: str = "data/processed/dummy/dummy_processed.npz"
    experiment_type: str = "synthetic_aug"
    output_dir: str = "results/web"
    model: str = "both"
    ratios: list[float] = Field(default_factory=lambda: [0.0, 0.25])
    fractions: list[float] = Field(default_factory=lambda: [0.25, 1.0])
    synthetic_ratio: float = 1.0
    epochs: int = 1
    batch_size: int = 64
    rf_n_jobs: int = 1
    save_synthetic_examples: bool = True
    num_synthetic_examples: int = 12


class ExperimentSummary(BaseModel):
    id: str
    name: str
    path: str
    status: str
    has_synthetic_samples: bool = False
    has_tcn_checkpoint: bool = False
    created_at: Optional[float] = None
    model: Optional[str] = None
    dataset: Optional[str] = None
    synthetic_ratio: Optional[float] = None
    accuracy: Optional[float] = None
    f1: Optional[float] = None
    duration_seconds: Optional[float] = None


class JobStatus(BaseModel):
    id: str
    status: str
    command: list[str]
    output_dir: str
    return_code: Optional[int] = None
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    log_path: Optional[str] = None
    events: list[dict[str, EventValue]] = Field(default_factory=list)


DeploymentPriority = Literal["accuracy", "size", "latency", "balanced"]


class DeploymentRecommendationRequest(BaseModel):
    query: str = "Which model should I deploy?"
    max_model_size_kb: Optional[float] = None
    max_latency_ms: Optional[float] = None
    priority: DeploymentPriority = "balanced"
    target_device_note: str = "unspecified edge device"


class RetrievedEvidence(BaseModel):
    source: str
    score: float
    snippet: str
    artifact_type: str


class DeploymentRecommendationResponse(BaseModel):
    recommended_model: str
    recommended_training_strategy: str
    reason: str
    training_strategy_reason: str
    supporting_metrics: dict[str, Any]
    training_strategy_metrics: dict[str, Any]
    retrieved_evidence: list[RetrievedEvidence]
    explanation: str
    warnings: list[str]
    training_strategy_warnings: list[str] = Field(default_factory=list)
    loaded_artifacts: list[str]
    missing_artifacts: list[str]
