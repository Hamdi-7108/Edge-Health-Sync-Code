from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.utils.runtime import configure_headless_runtime

configure_headless_runtime()

import matplotlib.pyplot as plt

from src.data.load_real_wearable import load_real_wearable_csv, save_unlabeled_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect an unlabeled real wearable CSV export.")
    parser.add_argument("--csv_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("results/real_wearable_demo"))
    parser.add_argument("--target_hz", type=float, default=4.0)
    parser.add_argument("--sample_hz", type=float, default=None, help="Use when the CSV has no timestamp column.")
    parser.add_argument("--time_column", type=str, default=None)
    parser.add_argument("--save_npz", action="store_true")
    return parser.parse_args()


def _plot_preview(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = data.channel_names[:6]
    fig, axes = plt.subplots(len(channels), 1, figsize=(8, max(2.4, 1.6 * len(channels))), sharex=True)
    if len(channels) == 1:
        axes = [axes]
    for ax, channel in zip(axes, channels):
        ax.plot(data.frame["time_seconds"], data.frame[channel], linewidth=1.2)
        ax.set_ylabel(channel)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Real wearable signal preview")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _write_report(data, output_dir: Path, npz_path: Path | None) -> None:
    report = output_dir / "real_wearable_inspection_report.md"
    lines = [
        "# Real Wearable Inspection Report",
        "",
        "This report describes signal ingestion only. It does not report stress-recognition accuracy unless labeled data and a supervised protocol are provided.",
        "",
        "## Source",
        "",
        f"- CSV path: `{data.source_path}`",
        f"- Target rate: `{data.target_hz}` Hz",
        f"- Labeled: `{data.labeled}`",
        f"- Samples after resampling: `{data.frame.shape[0]}`",
        f"- Channels: `{', '.join(data.channel_names)}`",
        "",
        "## Outputs",
        "",
        "- `figures/signal_preview.png`",
    ]
    if npz_path is not None:
        lines.append(f"- `{npz_path}`")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- This path is for ingestion and deployment-feasibility demos.",
        "- Unlabeled wearable data must not be used to claim stress-recognition accuracy.",
        "- Column detection is best effort; rename columns or extend aliases if a vendor export uses different names.",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    data = load_real_wearable_csv(
        args.csv_path,
        target_hz=args.target_hz,
        sample_hz=args.sample_hz,
        time_column=args.time_column,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _plot_preview(data, args.output_dir / "figures" / "signal_preview.png")
    npz_path = None
    data.frame.to_csv(args.output_dir / "real_wearable_resampled.csv", index=False)
    if args.save_npz:
        npz_path = args.output_dir / "real_wearable_unlabeled.npz"
        save_unlabeled_npz(data, npz_path)
    _write_report(data, args.output_dir, npz_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
