from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from src.agents.base_agent import BaseAgent

@dataclass(frozen=True)
class ResourceBenchmarkAgent(BaseAgent):
    """Agent facade for interpreting local CPU resource benchmark outputs."""

    name: ClassVar[str] = "resource_benchmark_agent"
    description: ClassVar[str] = "Summarize local CPU/laptop edge-proxy resource benchmark artifacts."
    role: str = "Summarize model size, latency, parameters, and benchmark caveats for edge feasibility."

    def run(self) -> dict[str, object]:
        return self.summarize()

    def expected_tables(self) -> list[Path]:
        return [
            Path("results/wesad/tables/resource_metrics.csv"),
            Path("results/wesad/tables/resource_metrics_extended.csv"),
            Path("results/edge_benchmark/tables/edge_benchmark_metrics.csv"),
        ]

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "agent": self.__class__.__name__,
            "role": self.role,
            "metrics": ["model_size_bytes", "latency_ms", "total_latency_ms", "parameter_count", "peak_memory_bytes"],
            "device_scope": "local CPU/laptop proxy benchmark",
            "limitation": "Not a physical embedded-device or wearable microcontroller measurement.",
        }

    def describe(self) -> dict[str, object]:
        return self.summarize()
