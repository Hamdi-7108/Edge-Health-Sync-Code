from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_f1_vs_ratio(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for model_name, frame in results.groupby("model"):
        ordered = frame.sort_values("synthetic_ratio")
        plt.plot(ordered["synthetic_ratio"], ordered["f1"], marker="o", label=model_name)
    plt.xlabel("Synthetic ratio")
    plt.ylabel("Test F1-score")
    plt.title("F1-score vs synthetic augmentation ratio")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_f1_vs_fraction(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    group_cols = ["model", "training_mode"] if "training_mode" in results.columns else ["model"]
    for keys, frame in results.groupby(group_cols):
        label = " / ".join(keys) if isinstance(keys, tuple) else str(keys)
        ordered = frame.sort_values("real_fraction")
        plt.plot(ordered["real_fraction"] * 100.0, ordered["f1"], marker="o", label=label)
    plt.xlabel("Real training data used (%)")
    plt.ylabel("Test F1-score")
    plt.title("F1-score vs amount of real training data")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_latency_vs_f1(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.scatter(results["latency_ms"], results["f1"])
    for _, row in results.iterrows():
        plt.annotate(row["model"], (row["latency_ms"], row["f1"]))
    plt.xlabel("Average latency per window (ms)")
    plt.ylabel("F1-score")
    plt.title("Latency/F1 trade-off")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

