# Edge Health Sync

A local research app for wearable stress classification. The Python pipeline supports WESAD preprocessing, Random Forest, Compact CNN and TCN classifiers, training-only augmentation, resource benchmarking, and a deployment advisor. The dashboard uses React and FastAPI.

## Setup

From the repository root, create the Python environment and install the dependencies.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm --prefix edge-health-synth/frontend ci
```

## Run locally

Start the API from the repository root.

```sh
cd edge-health-synth
../.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal, from the repository root, start the frontend.

```sh
npm --prefix edge-health-synth/frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open <http://127.0.0.1:5173>.

## Data and results

Datasets, model weights, and experiment outputs are generated or supplied locally. To try the app with generated dummy windows, run the following from `edge-health-synth`.

```sh
../.venv/bin/python -m src.experiments.make_dummy_data --output_path data/processed/dummy/dummy_processed.npz
../.venv/bin/python -m src.experiments.run_synthetic_aug --processed_path data/processed/dummy/dummy_processed.npz --ratios 0 0.25 --output_dir results/dummy --cnn_epochs 1 --save_synthetic_examples
```

For the research workflow, obtain [WESAD](https://archive.ics.uci.edu/dataset/465/wesad) separately and place the subject folders under `edge-health-synth/data/raw/WESAD`. Run `../.venv/bin/python -m src.experiments.run_baseline --help` from `edge-health-synth` for experiment options.

## Tests

From `edge-health-synth`, run `../.venv/bin/python -m pytest`.
