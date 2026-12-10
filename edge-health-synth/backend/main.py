from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.models import (
    DeploymentRecommendationRequest,
    DeploymentRecommendationResponse,
    ExperimentCreate,
    JobStatus,
    RetrievedEvidence,
)
from backend.services import (
    JOBS,
    JOB_QUEUES,
    create_job,
    delete_dataset,
    experiment_results,
    experiment_summary,
    list_datasets,
    list_jobs,
    load_dataset_preview,
    result_dirs,
    save_upload,
    synthetic_examples,
)
from src.agents.deployment_recommendation_agent import DeploymentConstraints, DeploymentRecommendationAgent
from src.agents.result_explanation_agent import ResultExplanationAgent
from src.agents.training_strategy_recommendation_agent import TrainingStrategyRecommendationAgent
from src.rag.result_index import ResultIndex


app = FastAPI(title="Edge Health Synth API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/deployment-recommendation", response_model=DeploymentRecommendationResponse)
def deployment_recommendation(payload: DeploymentRecommendationRequest):
    query = payload.query.strip() or "Which WESAD model should be deployed?"
    constraints = DeploymentConstraints(
        max_model_size_kb=payload.max_model_size_kb,
        max_latency_ms=payload.max_latency_ms,
        priority=payload.priority,
        target_device_note=payload.target_device_note,
    )
    index = ResultIndex()
    retrieved = index.retrieve(query, top_k=5)
    recommendation = DeploymentRecommendationAgent().recommend(constraints)
    training_strategy = TrainingStrategyRecommendationAgent().recommend(query, recommendation.recommended_model)
    explanation = ResultExplanationAgent().explain(query, retrieved, recommendation, training_strategy)
    artifact_status = index.summary_dict()
    return DeploymentRecommendationResponse(
        recommended_model=recommendation.recommended_model,
        recommended_training_strategy=training_strategy.recommended_training_strategy,
        reason=recommendation.reason,
        training_strategy_reason=training_strategy.reason,
        supporting_metrics=recommendation.supporting_metrics,
        training_strategy_metrics=training_strategy.supporting_metrics,
        retrieved_evidence=[
            RetrievedEvidence(
                source=item.source,
                score=item.score,
                snippet=item.snippet,
                artifact_type=item.artifact_type,
            )
            for item in retrieved
        ],
        explanation=explanation,
        warnings=recommendation.warnings_limitations,
        training_strategy_warnings=training_strategy.warnings_limitations,
        loaded_artifacts=artifact_status["loaded"],
        missing_artifacts=artifact_status["missing"],
    )


@app.get("/api/datasets")
def datasets(search: Optional[str] = None):
    return list_datasets(search)


@app.post("/api/datasets")
def upload_dataset(file: UploadFile = File(...)):
    return save_upload(file)


@app.delete("/api/datasets/{dataset_id}")
def remove_dataset(dataset_id: str) -> dict[str, str]:
    delete_dataset(dataset_id)
    return {"status": "deleted"}


@app.get("/api/datasets/{dataset_id}/preview")
def dataset_preview(dataset_id: str, split: str = "train", index: int = 0):
    return load_dataset_preview(dataset_id, split=split, index=index)


@app.get("/api/experiments")
def experiments():
    return [experiment_summary(path) for path in result_dirs()]


@app.post("/api/experiments", response_model=JobStatus)
async def start_experiment(payload: ExperimentCreate):
    return create_job(payload)


@app.get("/api/experiments/{experiment_id}")
def experiment_detail(experiment_id: str):
    return experiment_results(experiment_id)


@app.get("/api/results/{experiment_id}")
def results(experiment_id: str):
    return experiment_results(experiment_id)


@app.get("/api/history")
def history():
    return [experiment_summary(path) for path in result_dirs()]


@app.get("/api/synthetic/{experiment_id}")
def synthetic_sample(experiment_id: str, index: int = 0):
    return synthetic_examples(experiment_id, index=index)


@app.get("/api/jobs", response_model=list[JobStatus])
def jobs():
    return list_jobs()


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str):
    return JOBS[job_id]


@app.websocket("/ws/training/{job_id}")
async def training_socket(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    if job_id not in JOBS:
        await websocket.send_json({"type": "error", "message": f"Unknown job: {job_id}"})
        await websocket.close()
        return
    queue: asyncio.Queue = asyncio.Queue()
    JOB_QUEUES.setdefault(job_id, []).append(queue)
    try:
        for event in JOBS[job_id].events:
            await websocket.send_json(event)
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        JOB_QUEUES.get(job_id, []).remove(queue)
