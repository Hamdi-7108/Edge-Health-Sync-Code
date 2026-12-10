# Edge Health Synth Frontend

React, TypeScript, Vite, TailwindCSS, Framer Motion, React Router, TanStack Query, lucide icons, and Recharts frontend for the Edge Health Synth AI-enabled edge health system demo.

This is the primary local demo interface. It reads local FastAPI data only and keeps the project scope to WESAD stress/non-stress recognition, Random Forest, Compact CNN, lightweight augmentation, local CPU/laptop edge-proxy metrics, and local/template-based RAG-style explanation. It does not present clinical or diagnostic recommendations.

## Run

Prerequisite: install Node.js 18+ so `node` and `npm` are available on your `PATH`.

Start the backend first:

```bash
cd edge-health-synth
../.venv/bin/python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Start the frontend:

```bash
cd edge-health-synth/frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Vite runs at `http://127.0.0.1:5173` and proxies `/api` plus `/ws` to FastAPI.

Build validation:

```bash
npm run build
```

## Routing

- `/` dashboard
- `/datasets` dataset manager
- `/deployment` AI Deployment Advisor
- `/experiments/new` guided experiment workflow
- `/training` live training monitor
- `/results` interactive results
- `/synthetic` synthetic sample viewer
- `/history` experiment history
- `/compare` model comparison
- `/resources` resource monitor
- `/settings` local settings

## Component Hierarchy

- `Layout`
  - Sidebar navigation
  - Route outlet
- Shared UI
  - `MetricCard`
  - `ChartCard`
  - `DatasetCard`
  - `ExperimentCard`
  - `UploadZone`
  - `EmptyState`
  - `LoadingSkeleton`
- Pages
  - Dashboard
  - Dataset Manager
  - New Experiment
  - Live Training
  - Results
  - Synthetic Viewer
  - History
  - Comparison
  - Resources
  - Settings

## State Management

Server state is managed with TanStack Query. Local form state stays in each page until it needs to be shared. WebSocket updates stream into the live training page and can later be promoted into a job store if multiple simultaneous jobs become common.

## Demo Data Selection

- Results page: uses `GET /api/experiments`, prefers `wesad_limited_both` or `wesad` as sensible defaults, and shows friendly empty states when a selected result lacks a specific metric table.
- Synthetic Viewer: lists result folders and marks folders without saved synthetic samples. It defaults to the first sample-bearing result, such as `results/web`, when `synthetic_examples.npz` exists.
- Live Training: lists recent persisted jobs from `GET /api/jobs`. The manual field is for advanced monitoring of an existing backend job ID, not the main demo workflow.
- New Experiment: uses processed datasets returned by the backend. It does not show hardcoded non-WESAD datasets unless those files are actually present locally.

## WebSocket Flow

`POST /api/experiments` returns a job object with an `id`. The frontend navigates to `/training?job_id=<job_id>` and subscribes to `/ws/training/{job_id}`. The backend streams script logs and status events while the existing Python experiment command runs. Previously persisted jobs can also be selected from the Training Monitor.

## Notes

- Keep `frontend/node_modules/`, `frontend/dist/`, and other local frontend caches ignored.
- Keep generated result folders, including `results/web/`, out of commits.
- Streamlit remains available as a legacy/backup interface, but React/FastAPI is the intended demo path.
