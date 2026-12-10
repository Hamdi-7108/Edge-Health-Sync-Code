# Edge Health Synth Backend

FastAPI layer for the React/Vite AI-enabled edge health system demo. The backend keeps the existing Python ML scripts intact and exposes processed datasets, experiment results, synthetic examples, deployment recommendations, result explanations, and job execution through API endpoints.

The backend reads local files only for the current demo. It does not add model families, make clinical or diagnostic claims, claim true embedded deployment, or require an external LLM.

## Run

```bash
cd edge-health-synth
../.venv/bin/python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

## API Surface

- `GET /api/health`
- `POST /api/deployment-recommendation`
- `GET /api/datasets`
- `POST /api/datasets`
- `DELETE /api/datasets/{dataset_id}`
- `GET /api/datasets/{dataset_id}/preview`
- `GET /api/experiments`
- `POST /api/experiments`
- `GET /api/experiments/{experiment_id}`
- `GET /api/results/{experiment_id}`
- `GET /api/history`
- `GET /api/synthetic/{experiment_id}`
- `GET /api/jobs`
- `GET /api/jobs/{job_id}`
- `WS /ws/training/{job_id}`

Dataset uploads are limited to processed `.npz` files that match the current preprocessing output schema. Invalid uploads are rejected and removed. Dataset deletion is restricted to files under `data/processed/uploads/`.

Experiment summaries include whether a result folder has saved synthetic sample overlays. Launched jobs are persisted as JSON summaries under `results/jobs/`, with log files written next to those summaries. Existing job summaries are loaded on backend startup and returned by `GET /api/jobs` for the Live Training page.

## Demo Notes

The backend launches existing experiment modules with `python -m src.experiments...`; it does not reimplement training, augmentation, preprocessing, or evaluation logic. This keeps model outputs aligned with the current scripts while the React frontend reads the same saved artifacts used by the paper-facing reports.

Deployment recommendation responses include local CPU/laptop edge-proxy limitations, local/template-based RAG-style explanation caveats, and non-clinical research-prototype caveats.
