from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.agents.deployment_recommendation_agent import DeploymentConstraints, DeploymentRecommendationAgent
from src.agents.result_explanation_agent import ResultExplanationAgent
from src.rag.result_index import ResultIndex


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path("data/processed/dummy/dummy_processed.npz")
DEFAULT_RESULTS = Path("results/dummy")
LABEL_NAMES = {0: "non-stress", 1: "stress"}


@dataclass
class ProcessedData:
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    channel_names: list[str]
    target_hz: float | None

    @property
    def all_windows(self) -> np.ndarray:
        return np.concatenate([split[0] for split in self.splits.values() if split[0].size], axis=0)

    @property
    def all_labels(self) -> np.ndarray:
        return np.concatenate([split[1] for split in self.splits.values() if split[1].size], axis=0)

    @property
    def all_groups(self) -> np.ndarray:
        return np.concatenate([split[2] for split in self.splits.values() if split[2].size], axis=0)


@dataclass
class SyntheticExamples:
    x_synthetic: np.ndarray
    x_real: np.ndarray | None
    labels: np.ndarray | None
    channel_names: list[str]
    target_hz: float | None
    ratios: np.ndarray | None
    methods: np.ndarray | None
    source_indices: np.ndarray | None
    path: Path


def resolve_path(value: str | Path) -> Path:
    """Resolve dashboard inputs relative to the project package root."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


@st.cache_data(show_spinner=False)
def load_processed_dataset(path_text: str) -> ProcessedData:
    """Load the processed wearable dataset saved by src.data.preprocess.save_processed."""

    path = resolve_path(path_text)
    with np.load(path, allow_pickle=False) as data:
        channel_names = data["channel_names"].astype(str).tolist() if "channel_names" in data else []
        target_hz = float(data["target_hz"]) if "target_hz" in data else None
        splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for split in ("train", "val", "test"):
            x_key = f"x_{split}"
            y_key = f"y_{split}"
            group_key = f"groups_{split}"
            if x_key in data and y_key in data:
                x = data[x_key]
                y = data[y_key]
                groups = data[group_key].astype(str) if group_key in data else np.asarray(["unknown"] * len(y))
                splits[split] = (x, y, groups)
        if not splits:
            raise ValueError("No split arrays such as x_train/y_train were found in the processed dataset.")
        return ProcessedData(splits=splits, channel_names=channel_names, target_hz=target_hz)


@st.cache_data(show_spinner=False)
def load_csv(path_text: str) -> pd.DataFrame | None:
    path = resolve_path(path_text)
    if not path.exists():
        return None
    return pd.read_csv(path)


def available_tables(results_dir: Path) -> dict[str, pd.DataFrame | None]:
    tables_dir = results_dir / "tables"
    table_names = {
        "Baseline": "baseline_metrics.csv",
        "Synthetic augmentation": "synthetic_aug_metrics.csv",
        "Limited data": "limited_data_metrics.csv",
        "Resource": "resource_metrics.csv",
        "Resource extended": "resource_metrics_extended.csv",
        "Edge benchmark": "edge_benchmark_metrics.csv",
        "Augmentation ablation": "augmentation_ablation_metrics.csv",
    }
    return {label: load_csv(str(tables_dir / filename)) for label, filename in table_names.items()}


def find_figures(results_dir: Path) -> list[Path]:
    figures_dir = results_dir / "figures"
    if not figures_dir.exists():
        return []
    return sorted(
        path
        for path in figures_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def channel_indices(channel_names: list[str], modality: str) -> list[int]:
    modality = modality.upper()
    if modality == "ACC":
        return [idx for idx, name in enumerate(channel_names) if name.upper().startswith("ACC")]
    if modality in {"BVP/ECG", "CARDIAC"}:
        return [idx for idx, name in enumerate(channel_names) if name.upper() in {"BVP", "ECG"}]
    return [idx for idx, name in enumerate(channel_names) if name.upper() == modality]


def available_modalities(channel_names: list[str]) -> list[str]:
    options = []
    for modality in ("EDA", "TEMP", "ACC", "BVP/ECG"):
        if channel_indices(channel_names, modality):
            options.append(modality)
    return options or ["All channels"]


def split_counts_frame(data: ProcessedData) -> pd.DataFrame:
    rows = []
    for split, (x, y, groups) in data.splits.items():
        rows.append(
            {
                "split": split,
                "windows": int(x.shape[0]),
                "subjects": int(np.unique(groups).size),
                "non_stress": int((y == 0).sum()),
                "stress": int((y == 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def class_distribution_frame(labels: np.ndarray) -> pd.DataFrame:
    values, counts = np.unique(labels, return_counts=True)
    rows = [
        {"label": LABEL_NAMES.get(int(value), str(value)), "count": int(count)}
        for value, count in zip(values, counts)
    ]
    return pd.DataFrame(rows)


def filtered_window_options(
    data: ProcessedData,
    split: str,
    subject: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x, y, groups = data.splits[split]
    indices = np.arange(x.shape[0])
    if subject != "All subjects":
        mask = groups == subject
        x, y, groups, indices = x[mask], y[mask], groups[mask], indices[mask]
    return x, y, groups, indices


def make_time_axis(n_samples: int, target_hz: float | None) -> tuple[np.ndarray, str]:
    if target_hz and target_hz > 0:
        return np.arange(n_samples) / target_hz, "seconds"
    return np.arange(n_samples), "time steps"


def plot_window(
    window: np.ndarray,
    channel_names: list[str],
    indices: Iterable[int],
    title: str,
    target_hz: float | None,
    sample_range: tuple[int, int] | None = None,
) -> plt.Figure:
    start, stop = sample_range if sample_range else (0, window.shape[-1])
    start = max(0, min(start, window.shape[-1] - 1))
    stop = max(start + 1, min(stop, window.shape[-1]))
    x_axis, x_label = make_time_axis(stop - start, target_hz)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for channel_idx in indices:
        if channel_idx >= window.shape[0]:
            continue
        label = channel_names[channel_idx] if channel_idx < len(channel_names) else f"channel_{channel_idx}"
        ax.plot(x_axis, window[channel_idx, start:stop], linewidth=1.5, label=label)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("signal value")
    ax.grid(alpha=0.25)
    if ax.lines:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_overlay_windows(
    real_window: np.ndarray,
    synthetic_window: np.ndarray,
    channel_names: list[str],
    indices: Iterable[int],
    title: str,
    target_hz: float | None,
    sample_range: tuple[int, int] | None = None,
) -> plt.Figure:
    start, stop = sample_range if sample_range else (0, synthetic_window.shape[-1])
    n_samples = min(real_window.shape[-1], synthetic_window.shape[-1])
    start = max(0, min(start, n_samples - 1))
    stop = max(start + 1, min(stop, n_samples))
    x_axis, x_label = make_time_axis(stop - start, target_hz)

    fig, ax = plt.subplots(figsize=(9, 4))
    for channel_idx in indices:
        if channel_idx >= real_window.shape[0] or channel_idx >= synthetic_window.shape[0]:
            continue
        label = channel_names[channel_idx] if channel_idx < len(channel_names) else f"channel_{channel_idx}"
        ax.plot(x_axis, real_window[channel_idx, start:stop], linewidth=1.8, label=f"real {label}")
        ax.plot(
            x_axis,
            synthetic_window[channel_idx, start:stop],
            linewidth=1.4,
            linestyle="--",
            label=f"synthetic {label}",
        )
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("signal value")
    ax.grid(alpha=0.25)
    if ax.lines:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_metric_lines(
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str = "F1-score",
    group_cols: list[str] | None = None,
    x_scale: float = 1.0,
) -> plt.Figure | None:
    if frame is None or frame.empty or x_col not in frame or y_col not in frame:
        return None
    group_cols = [col for col in (group_cols or ["model"]) if col in frame.columns]

    fig, ax = plt.subplots(figsize=(7, 4))
    if group_cols:
        grouped = frame.groupby(group_cols)
    else:
        grouped = [(None, frame)]
    for keys, group in grouped:
        ordered = group.sort_values(x_col)
        label = " / ".join(str(part) for part in keys) if isinstance(keys, tuple) else str(keys)
        ax.plot(ordered[x_col] * x_scale, ordered[y_col], marker="o", linewidth=2, label=label)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)
    if group_cols:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_metric_scatter(
    frame: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str = "F1-score",
) -> plt.Figure | None:
    if frame is None or frame.empty or x_col not in frame or y_col not in frame:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(frame[x_col], frame[y_col], s=70)
    if "model" in frame.columns:
        for _, row in frame.iterrows():
            ax.annotate(str(row["model"]), (row[x_col], row[y_col]), xytext=(4, 4), textcoords="offset points")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def metric_value(frame: pd.DataFrame | None, columns: list[str], scale: float = 1.0, fmt: str = "{:.2f}") -> str:
    if frame is None or frame.empty:
        return "n/a"
    for column in columns:
        if column in frame.columns and pd.notna(frame[column].iloc[0]):
            value = frame[column].iloc[0] * scale
            return fmt.format(value)
    return "n/a"


def show_missing_dataset(path: Path) -> None:
    st.warning(f"Processed dataset not found: `{display_path(path)}`")
    st.code(
        "python -m src.experiments.make_dummy_data "
        "--output_path data/processed/dummy/dummy_processed.npz",
        language="bash",
    )


def show_missing_results(results_dir: Path) -> None:
    st.info(f"No results tables were found under `{display_path(results_dir / 'tables')}`.")
    st.code(
        "\n".join(
            [
                "python -m src.experiments.run_baseline --processed_path data/processed/dummy/dummy_processed.npz --output_dir results/dummy --cnn_epochs 5",
                "python -m src.experiments.run_synthetic_aug --processed_path data/processed/dummy/dummy_processed.npz --ratios 0 0.25 0.5 1.0 2.0 --output_dir results/dummy --cnn_epochs 5",
                "python -m src.experiments.run_limited_data --processed_path data/processed/dummy/dummy_processed.npz --fractions 0.1 0.25 0.5 1.0 --output_dir results/dummy",
                "python -m src.experiments.run_resource_eval --model_path results/dummy/models/cnn.pt --processed_path data/processed/dummy/dummy_processed.npz --output_dir results/dummy",
            ]
        ),
        language="bash",
    )


@st.cache_data(show_spinner=False)
def load_synthetic_examples(path_text: str) -> SyntheticExamples | None:
    path = resolve_path(path_text)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        x_key = next((key for key in ("x_synthetic", "x_augmented", "x_aug", "x") if key in data), None)
        if x_key is None:
            return None
        labels_key = next((key for key in ("labels", "y", "y_synthetic", "y_augmented", "y_aug") if key in data), None)
        channel_key = next((key for key in ("channel_names", "modality_names") if key in data), None)
        ratio_key = next((key for key in ("synthetic_ratio", "ratios") if key in data), None)
        method_key = next((key for key in ("augmentation_method", "methods") if key in data), None)
        source_key = next((key for key in ("source_window_indices", "source_indices") if key in data), None)
        target_hz = float(data["target_hz"]) if "target_hz" in data else None
        return SyntheticExamples(
            x_synthetic=data[x_key],
            x_real=data["x_real"] if "x_real" in data else None,
            labels=data[labels_key] if labels_key else None,
            channel_names=data[channel_key].astype(str).tolist() if channel_key else [],
            target_hz=target_hz,
            ratios=data[ratio_key] if ratio_key else None,
            methods=data[method_key].astype(str) if method_key else None,
            source_indices=data[source_key] if source_key else None,
            path=path,
        )


def synthetic_examples_path(results_dir: Path) -> Path | None:
    candidates = [
        results_dir / "synthetic" / "synthetic_examples.npz",
        results_dir / "synthetic_windows.npz",
        results_dir / "data" / "synthetic_windows.npz",
        PROJECT_ROOT / "data" / "synthetic" / "synthetic_windows.npz",
        PROJECT_ROOT / "data" / "synthetic" / "augmented_windows.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def show_deployment_recommendation_tab() -> None:
    st.subheader("Deployment recommendation")
    st.caption("Local agent/RAG-style guidance using the current Random Forest and Compact CNN result scope.")

    left, right = st.columns(2)
    with left:
        memory_budget = st.number_input("Memory budget (KB)", min_value=1.0, value=100.0, step=10.0)
        latency_budget = st.number_input("Latency budget (ms/window)", min_value=0.001, value=1.0, step=0.1, format="%.3f")
    with right:
        priority = st.radio("Priority", ["balanced", "accuracy", "size", "latency"], horizontal=True)
        target_device_note = st.text_input("Target device note", value="edge wearable or local CPU gateway")
    user_question = st.text_input(
        "Optional question",
        value="Which model should I deploy under this resource budget?",
    )

    constraints = DeploymentConstraints(
        max_model_size_kb=float(memory_budget),
        max_latency_ms=float(latency_budget),
        priority=priority,
        target_device_note=target_device_note,
    )
    question = user_question.strip() or (
        f"Recommend a model for {target_device_note} with memory budget {memory_budget:.1f} KB, "
        f"latency budget {latency_budget:.3f} ms/window, and {priority} priority."
    )
    index = ResultIndex()
    recommendation = DeploymentRecommendationAgent().recommend(constraints)
    retrieved = index.retrieve(question, top_k=5)
    explanation = ResultExplanationAgent().explain(question, retrieved, recommendation)

    st.metric("Recommended model", recommendation.recommended_model)
    st.write("Supporting metrics")
    st.dataframe(pd.DataFrame([recommendation.supporting_metrics]), use_container_width=True)
    st.write("Trade-offs")
    for tradeoff in recommendation.tradeoffs:
        st.markdown(f"- {tradeoff}")
    st.write("Explanation")
    st.markdown(explanation)
    st.write("Limitations")
    for warning in recommendation.warnings_limitations:
        st.warning(warning)

    if retrieved:
        st.write("Retrieved local evidence")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "source": item.source,
                        "artifact_type": item.artifact_type,
                        "score": round(item.score, 3),
                        "snippet": item.snippet,
                    }
                    for item in retrieved
                ]
            ),
            use_container_width=True,
        )
    with st.expander("Local result artifact status"):
        st.markdown(index.summarize())


def main() -> None:
    st.set_page_config(page_title="Edge Health Synth Dashboard", layout="wide")
    st.title("Resource-Aware Edge Health Synthesis Dashboard")
    st.caption("Read-only visual dashboard for processed wearable data, experiment metrics, and edge/resource results.")

    with st.sidebar:
        st.header("Inputs")
        dataset_text = st.text_input("Processed dataset path", value=str(DEFAULT_DATASET))
        results_text = st.text_input("Results directory path", value=str(DEFAULT_RESULTS))
        dataset_path = resolve_path(dataset_text)
        results_dir = resolve_path(results_text)

    data: ProcessedData | None = None
    if dataset_path.exists():
        try:
            data = load_processed_dataset(str(dataset_path))
        except Exception as exc:  # Streamlit should show context instead of a traceback.
            st.error(f"Could not load processed dataset: {exc}")
    else:
        show_missing_dataset(dataset_path)

    if "dummy" in str(dataset_path).lower():
        st.info("Demo mode: this dashboard is using the dummy processed dataset.")

    tables = available_tables(results_dir)
    table_files = {
        "Baseline": "baseline_metrics.csv",
        "Synthetic augmentation": "synthetic_aug_metrics.csv",
        "Limited data": "limited_data_metrics.csv",
        "Resource": "resource_metrics.csv",
        "Resource extended": "resource_metrics_extended.csv",
        "Edge benchmark": "edge_benchmark_metrics.csv",
        "Augmentation ablation": "augmentation_ablation_metrics.csv",
    }
    figures = find_figures(results_dir)

    if data is None:
        return

    subjects = sorted(set(data.all_groups.astype(str).tolist()))
    modalities = available_modalities(data.channel_names)
    with st.sidebar:
        st.header("Window controls")
        selected_subject = st.selectbox("Subject", ["All subjects", *subjects])
        selected_split = st.selectbox("Split", list(data.splits.keys()))
        selected_modality = st.selectbox("Modality", modalities)
        filtered_x, filtered_y, filtered_groups, original_indices = filtered_window_options(
            data,
            selected_split,
            selected_subject,
        )
        if filtered_x.shape[0] == 0:
            st.warning("No windows match the selected subject/split.")
            selected_local_idx = 0
        else:
            selected_local_idx = st.slider("Window index", 0, int(filtered_x.shape[0] - 1), 0)
        n_samples = int(data.all_windows.shape[-1])
        if n_samples > 1:
            sample_range = st.slider("Time range", 0, n_samples, (0, n_samples))
        else:
            sample_range = (0, n_samples)

    overview_tab, signals_tab, synthetic_tab, results_tab, edge_tab, deployment_tab = st.tabs(
        ["Dataset Overview", "Signals", "Synthetic Augmentation", "Results", "Edge Metrics", "Deployment Recommendation"]
    )

    with overview_tab:
        st.subheader("Dataset overview")
        total_windows = int(data.all_windows.shape[0])
        total_subjects = int(np.unique(data.all_groups).size)
        n_channels = int(data.all_windows.shape[1])
        n_samples = int(data.all_windows.shape[2])
        window_seconds = n_samples / data.target_hz if data.target_hz else None

        cols = st.columns(4)
        cols[0].metric("Subjects", total_subjects)
        cols[1].metric("Windows", total_windows)
        cols[2].metric("Channels", n_channels)
        cols[3].metric("Window length", f"{window_seconds:.1f}s" if window_seconds else f"{n_samples} steps")

        st.write("Signal shape")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "array_layout": "windows x channels x samples",
                        "shape": str(tuple(data.all_windows.shape)),
                        "target_hz": data.target_hz if data.target_hz is not None else "unknown",
                        "channels": ", ".join(data.channel_names) if data.channel_names else "unknown",
                    }
                ]
            ),
            use_column_width=True,
        )

        left, right = st.columns(2)
        with left:
            st.write("Class distribution")
            class_frame = class_distribution_frame(data.all_labels)
            st.bar_chart(class_frame.set_index("label"))
            st.dataframe(class_frame, use_container_width=True)
        with right:
            st.write("Train/validation/test split counts")
            st.dataframe(split_counts_frame(data), use_container_width=True)

    with signals_tab:
        st.subheader("Wearable signal visualization")
        if filtered_x.shape[0] == 0:
            st.warning("Choose a subject/split with at least one window.")
        else:
            window = filtered_x[selected_local_idx]
            label = int(filtered_y[selected_local_idx])
            subject = str(filtered_groups[selected_local_idx])
            original_idx = int(original_indices[selected_local_idx])
            if selected_modality == "All channels":
                indices = list(range(window.shape[0]))
            else:
                indices = channel_indices(data.channel_names, selected_modality)
            title = (
                f"{selected_modality} window | split={selected_split}, subject={subject}, "
                f"window={original_idx}, label={LABEL_NAMES.get(label, label)}"
            )
            fig = plot_window(window, data.channel_names, indices, title, data.target_hz, sample_range)
            st.pyplot(fig, clear_figure=True)
            st.caption("X-axis is seconds when target sampling rate is available; otherwise it is sample index.")

    with synthetic_tab:
        st.subheader("Synthetic augmentation visualization")
        examples_file = synthetic_examples_path(results_dir)
        examples = load_synthetic_examples(str(examples_file)) if examples_file else None
        if examples is None:
            st.info(
                "No persisted synthetic examples file was found. Run the synthetic augmentation experiment with "
                "`--save_synthetic_examples` to enable real-vs-synthetic window overlays."
            )
            st.code(
                "python -m src.experiments.run_synthetic_aug "
                "--processed_path data/processed/dummy/dummy_processed.npz "
                "--ratios 0 0.25 0.5 1.0 2.0 --output_dir results/dummy --cnn_epochs 5 "
                "--save_synthetic_examples --num_synthetic_examples 50",
                language="bash",
            )
        else:
            st.caption(f"Synthetic examples source: `{display_path(examples.path)}`")
            labels = examples.labels
            if labels is not None and labels.size:
                label_options = sorted(np.unique(labels).astype(int).tolist())
                label_display = [LABEL_NAMES.get(label, str(label)) for label in label_options]
                selected_label_name = st.selectbox("Label/class", label_display)
                selected_label = label_options[label_display.index(selected_label_name)]
                matching_indices = np.flatnonzero(labels == selected_label)
            else:
                selected_label = None
                matching_indices = np.arange(examples.x_synthetic.shape[0])
                st.info("This synthetic examples file does not include labels; showing all examples.")

            example_channels = examples.channel_names or data.channel_names
            example_modalities = available_modalities(example_channels)
            example_modality = st.selectbox(
                "Synthetic example modality",
                example_modalities,
                index=example_modalities.index(selected_modality) if selected_modality in example_modalities else 0,
            )
            overlay = st.checkbox("Overlay real and synthetic", value=False)
            if matching_indices.size == 0:
                st.warning("No synthetic examples match the selected label.")
            else:
                local_example_idx = st.slider("Synthetic example index", 0, int(matching_indices.size - 1), 0)
                example_idx = int(matching_indices[local_example_idx])
                synth_window = examples.x_synthetic[example_idx]
                real_window = examples.x_real[example_idx] if examples.x_real is not None else None
                indices = channel_indices(example_channels, example_modality)
                if not indices:
                    indices = list(range(synth_window.shape[0]))

                metadata = {
                    "example_index": example_idx,
                    "label": "unknown" if selected_label is None else LABEL_NAMES.get(int(selected_label), int(selected_label)),
                    "synthetic_ratio": "unknown" if examples.ratios is None else float(examples.ratios[example_idx]),
                    "augmentation_method": "unknown" if examples.methods is None else str(examples.methods[example_idx]),
                    "source_window_index": "unknown" if examples.source_indices is None else int(examples.source_indices[example_idx]),
                }
                st.dataframe(pd.DataFrame([metadata]), use_container_width=True)

                if real_window is None:
                    st.warning("This synthetic examples file does not include corresponding original real windows.")
                    st.pyplot(
                        plot_window(
                            synth_window,
                            example_channels,
                            indices,
                            f"Synthetic window | {example_modality}",
                            examples.target_hz or data.target_hz,
                            sample_range,
                        ),
                        clear_figure=True,
                    )
                elif overlay:
                    st.pyplot(
                        plot_overlay_windows(
                            real_window,
                            synth_window,
                            example_channels,
                            indices,
                            f"Real vs synthetic window | {example_modality}",
                            examples.target_hz or data.target_hz,
                            sample_range,
                        ),
                        clear_figure=True,
                    )
                else:
                    cols = st.columns(2)
                    with cols[0]:
                        st.pyplot(
                            plot_window(
                                real_window,
                                example_channels,
                                indices,
                                f"Original real window | {example_modality}",
                                examples.target_hz or data.target_hz,
                                sample_range,
                            ),
                            clear_figure=True,
                        )
                    with cols[1]:
                        st.pyplot(
                            plot_window(
                                synth_window,
                                example_channels,
                                indices,
                                f"Synthetic window | {example_modality}",
                                examples.target_hz or data.target_hz,
                                sample_range,
                            ),
                            clear_figure=True,
                        )

    with results_tab:
        st.subheader("Experiment results")
        if all(frame is None for frame in tables.values()):
            show_missing_results(results_dir)
        for name, frame in tables.items():
            if frame is None:
                st.warning(f"Missing `{display_path(results_dir / 'tables' / table_files[name])}`.")
                continue
            st.write(name)
            st.dataframe(frame, use_container_width=True)

        st.subheader("Key result charts")
        synth_frame = tables["Synthetic augmentation"]
        limited_frame = tables["Limited data"]
        resource_frame = tables["Resource extended"] if tables.get("Resource extended") is not None else tables["Resource"]

        chart_cols = st.columns(2)
        with chart_cols[0]:
            fig = plot_metric_lines(
                synth_frame,
                "synthetic_ratio",
                "f1",
                "F1-score vs synthetic ratio",
                "Synthetic ratio",
            )
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            else:
                st.info("Synthetic-ratio chart needs `synthetic_ratio` and `f1` columns.")
        with chart_cols[1]:
            fig = plot_metric_lines(
                limited_frame,
                "real_fraction",
                "f1",
                "F1-score vs training data fraction",
                "Real training data used (%)",
                group_cols=["model", "training_mode"],
                x_scale=100.0,
            )
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            else:
                st.info("Limited-data chart needs `real_fraction` and `f1` columns.")

        chart_cols = st.columns(2)
        with chart_cols[0]:
            fig = plot_metric_scatter(resource_frame, "latency_ms", "f1", "Latency/F1 trade-off", "Average latency per window (ms)")
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            else:
                st.info("Latency chart needs `latency_ms` and `f1` columns.")
        with chart_cols[1]:
            frame = resource_frame.copy() if resource_frame is not None else None
            if frame is not None and "model_size_bytes" in frame.columns:
                frame["model_size_mb"] = frame["model_size_bytes"] / (1024 * 1024)
            fig = plot_metric_scatter(frame, "model_size_mb", "f1", "Model size/F1 trade-off", "Model size (MB)")
            if fig is not None:
                st.pyplot(fig, clear_figure=True)
            else:
                st.info("Model-size chart needs `model_size_bytes` or `model_size_mb` and `f1` columns.")

        if figures:
            st.subheader("Saved figures")
            for figure_path in figures:
                st.image(str(figure_path), caption=display_path(figure_path), use_column_width=True)

    with edge_tab:
        st.subheader("Resource/edge metrics")
        st.caption("These metrics help evaluate whether the compact model is suitable for edge/IoT deployment.")
        resource_frame = tables["Resource extended"] if tables.get("Resource extended") is not None else tables["Resource"]
        metric_cols = st.columns(4)
        metric_cols[0].metric("Model size", metric_value(resource_frame, ["model_size_mb"], fmt="{:.3f} MB") if resource_frame is not None and "model_size_mb" in resource_frame.columns else metric_value(resource_frame, ["model_size_bytes"], scale=1 / (1024 * 1024), fmt="{:.3f} MB"))
        metric_cols[1].metric("Parameters", metric_value(resource_frame, ["parameter_count"], fmt="{:.0f}"))
        metric_cols[2].metric("Latency/window", metric_value(resource_frame, ["total_latency_ms", "latency_ms"], fmt="{:.3f} ms"))
        metric_cols[3].metric("Peak memory", metric_value(resource_frame, ["peak_memory_mb"], fmt="{:.3f} MB") if resource_frame is not None and "peak_memory_mb" in resource_frame.columns else metric_value(resource_frame, ["peak_memory_bytes"], scale=1 / (1024 * 1024), fmt="{:.3f} MB"))
        if resource_frame is not None:
            st.dataframe(resource_frame, use_container_width=True)
            if "device" in resource_frame.columns:
                st.write("Device info")
                st.dataframe(resource_frame[[col for col in ["model", "device", "repeats"] if col in resource_frame.columns]], use_container_width=True)
        else:
            st.info("Run resource evaluation to populate `resource_metrics.csv`.")

        edge_benchmark_path = PROJECT_ROOT / "results" / "edge_benchmark" / "tables" / "edge_benchmark_metrics.csv"
        ablation_path = PROJECT_ROOT / "results" / "wesad_ablation" / "tables" / "augmentation_ablation_metrics.csv"
        real_preview_path = PROJECT_ROOT / "results" / "real_wearable_demo" / "figures" / "signal_preview.png"
        if edge_benchmark_path.exists():
            st.write("Low-power laptop benchmark")
            st.dataframe(pd.read_csv(edge_benchmark_path), use_container_width=True)
        if ablation_path.exists():
            st.write("Augmentation ablation")
            st.dataframe(pd.read_csv(ablation_path), use_container_width=True)
        if real_preview_path.exists():
            st.write("Real wearable signal preview")
            st.image(str(real_preview_path), caption=display_path(real_preview_path), use_column_width=True)

    with deployment_tab:
        show_deployment_recommendation_tab()


if __name__ == "__main__":
    main()
