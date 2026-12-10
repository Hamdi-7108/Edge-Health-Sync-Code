# Local Research Dashboard

This Streamlit dashboard is a legacy/backup local research surface. The primary demo interface is the React/Vite frontend with the FastAPI backend. Streamlit still visualizes existing processed wearable data and saved experiment outputs, but it does not preprocess WESAD, generate synthetic data, train models, or run resource evaluation.

Run from the package folder:

```bash
cd edge-health-synth
../.venv/bin/streamlit run app/dashboard.py
```

Default inputs:

- Processed dataset: `data/processed/dummy/dummy_processed.npz`
- Results directory: `results/dummy`

If those files are missing, generate dummy data and results first:

```bash
python -m src.experiments.make_dummy_data --output_path data/processed/dummy/dummy_processed.npz
python -m src.experiments.run_baseline --processed_path data/processed/dummy/dummy_processed.npz --output_dir results/dummy --cnn_epochs 5
python -m src.experiments.run_synthetic_aug --processed_path data/processed/dummy/dummy_processed.npz --ratios 0 0.25 0.5 1.0 2.0 --output_dir results/dummy --cnn_epochs 5 --save_synthetic_examples --num_synthetic_examples 50
python -m src.experiments.run_limited_data --processed_path data/processed/dummy/dummy_processed.npz --fractions 0.1 0.25 0.5 1.0 --output_dir results/dummy
python -m src.experiments.run_resource_eval --model_path results/dummy/models/cnn.pt --processed_path data/processed/dummy/dummy_processed.npz --output_dir results/dummy
```

The dashboard supports:

- Dataset overview, class balance, split counts, and signal shape.
- Processed-window plots for EDA, TEMP, ACC, and BVP/ECG channels.
- Existing result tables under `results/<name>/tables`.
- Real-vs-synthetic example windows from `results/<name>/synthetic/synthetic_examples.npz`.
- Screenshot-ready charts for synthetic ratio, limited-data, latency/F1, and model-size/F1 comparisons.
- Saved figures under `results/<name>/figures`.
- Resource metrics for compact edge deployment discussion.

Synthetic-window overlay support is included when a compatible `.npz` file exists at `results/<name>/synthetic/synthetic_examples.npz`. The dashboard also recognizes older exploratory paths such as `results/<name>/synthetic_windows.npz`, `results/<name>/data/synthetic_windows.npz`, `data/synthetic/synthetic_windows.npz`, and `data/synthetic/augmented_windows.npz`.

The recommended way to create dashboard-ready synthetic overlays is:

```bash
python -m src.experiments.run_synthetic_aug --processed_path data/processed/dummy/dummy_processed.npz --ratios 0 0.25 0.5 1.0 2.0 --output_dir results/dummy --cnn_epochs 5 --save_synthetic_examples --num_synthetic_examples 50
```

That experiment script saves both the metrics tables and `results/dummy/synthetic/synthetic_examples.npz`; manual `.npz` generation is not required.
