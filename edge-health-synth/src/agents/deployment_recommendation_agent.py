from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from src.agents.base_agent import BaseAgent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
Priority = Literal["accuracy", "size", "latency", "balanced"]

LOCAL_CPU_WARNING = "Measurements are local CPU/laptop edge-proxy results, not validated embedded hardware deployment results."
CLINICAL_WARNING = "This is not a clinical or diagnostic recommendation."
TCN_WARNING = "TCN has fixed-split results only; subject-split robustness has not yet been evaluated."


@dataclass(frozen=True)
class ModelDeploymentMetric:
    model: str
    f1: float
    auroc: float
    model_size_bytes: int
    latency_ms: float | None
    parameter_count: int | None
    note: str

    @property
    def model_size_kb(self) -> float:
        return self.model_size_bytes / 1024.0


@dataclass(frozen=True)
class DeploymentConstraints:
    max_model_size_kb: float | None = None
    max_latency_ms: float | None = None
    priority: Priority = "balanced"
    target_device_note: str = "unspecified edge device"
    prefer_accuracy: bool = False
    prefer_small_model: bool = False
    target_device: str | None = None

    @property
    def effective_target_device_note(self) -> str:
        return self.target_device or self.target_device_note


@dataclass(frozen=True)
class DeploymentRecommendation:
    recommended_model: str
    reason: str
    supporting_metrics: dict[str, object]
    tradeoffs: list[str]
    warnings_limitations: list[str] = field(default_factory=lambda: [LOCAL_CPU_WARNING, CLINICAL_WARNING])

    @property
    def selected_model(self) -> str:
        """Backward-compatible alias used by earlier dashboard/demo code."""

        return self.recommended_model

    @property
    def relevant_metrics(self) -> dict[str, object]:
        """Backward-compatible alias used by earlier dashboard/demo code."""

        return self.supporting_metrics

    @property
    def trade_off(self) -> str:
        """Backward-compatible alias used by earlier dashboard/demo code."""

        return " ".join(self.tradeoffs)

    @property
    def warning(self) -> str:
        """Backward-compatible alias used by earlier dashboard/demo code."""

        return " ".join(self.warnings_limitations)

    def to_markdown(self) -> str:
        lines = [
            f"### Recommendation: {self.recommended_model}",
            "",
            f"**Reason:** {self.reason}",
            "",
            "**Supporting metrics:**",
        ]
        for key, value in self.supporting_metrics.items():
            lines.append(f"- {key}: {value}")
        lines.extend(["", "**Trade-offs:**"])
        lines.extend(f"- {item}" for item in self.tradeoffs)
        lines.extend(["", "**Warnings and limitations:**"])
        lines.extend(f"- {item}" for item in self.warnings_limitations)
        return "\n".join(lines)


class DeploymentRecommendationAgent(BaseAgent):
    """Recommend scoped classifier deployment choices from local WESAD/resource metrics."""

    name: ClassVar[str] = "deployment_recommendation_agent"
    description: ClassVar[str] = "Map resource constraints and priorities to explainable RF/CNN/optional TCN deployment choices."

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or PROJECT_ROOT
        self.metrics = {
            "random_forest": ModelDeploymentMetric(
                model="Random Forest",
                f1=0.9236,
                auroc=0.9727,
                model_size_bytes=1_522_905,
                latency_ms=0.0586,
                parameter_count=None,
                note="Strongest fixed-split WESAD baseline and fastest local CPU edge-proxy latency.",
            ),
            "compact_cnn": ModelDeploymentMetric(
                model="Compact CNN",
                f1=0.9039,
                auroc=0.9640,
                model_size_bytes=33_322,
                latency_ms=0.0864,
                parameter_count=6_418,
                note="Much smaller checkpoint; useful when model footprint is the binding edge constraint.",
            ),
        }
        self._load_optional_tcn_metric()

    def run(self, constraints: DeploymentConstraints) -> DeploymentRecommendation:
        return self.recommend(constraints)

    def recommend(self, constraints: DeploymentConstraints) -> DeploymentRecommendation:
        priority = self._effective_priority(constraints)
        feasible = {
            key: metric
            for key, metric in self.metrics.items()
            if self._fits(metric, constraints)
        }

        if not feasible:
            return DeploymentRecommendation(
                recommended_model="no model fully satisfies constraints",
                reason=(
                    "No scoped deployment classifier satisfies all supplied resource constraints. "
                    "The failed constraints should be relaxed or validated with additional compression/hardware work."
                ),
                supporting_metrics=self._supporting_metrics(constraints),
                tradeoffs=[
                    *self._constraint_failures(constraints),
                    f"Only locally available classifier metrics are considered: {', '.join(metric.model for metric in self.metrics.values())}.",
                ],
                warnings_limitations=self._warnings_limitations(),
            )

        if len(feasible) == 2 and set(feasible) == {"random_forest", "compact_cnn"} and priority == "balanced":
            return DeploymentRecommendation(
                recommended_model="both feasible",
                reason=(
                    "Both Random Forest and Compact CNN satisfy the supplied model-size and latency constraints. "
                    "The final choice depends on whether the deployment values fixed-split F1 or footprint more."
                ),
                supporting_metrics=self._supporting_metrics(constraints),
                tradeoffs=[
                    "Random Forest has the stronger fixed-split WESAD F1 and AUROC and is faster on the local CPU proxy benchmark.",
                    "Compact CNN is about 45x smaller and has a compact 6,418-parameter architecture.",
                    "Fixed-split performance should be interpreted cautiously because repeated subject splits showed high subject-partition sensitivity.",
                ],
                warnings_limitations=self._warnings_limitations(),
            )

        if len(feasible) > 1 and priority == "balanced":
            names = ", ".join(metric.model for metric in feasible.values())
            return DeploymentRecommendation(
                recommended_model="multiple feasible",
                reason=(
                    f"{names} satisfy the supplied model-size and latency constraints. "
                    "The final choice should balance fixed-split F1, model footprint, and whether local latency has been measured."
                ),
                supporting_metrics=self._supporting_metrics(constraints),
                tradeoffs=[
                    *(f"{metric.model}: {metric.note}" for metric in feasible.values()),
                    "Compact TCN is included only when local TCN result artifacts exist; it is an optional baseline, not a replacement for RF/CNN.",
                    "Fixed-split performance should be interpreted cautiously because repeated subject splits showed high subject-partition sensitivity.",
                ],
                warnings_limitations=self._warnings_limitations(),
            )

        selected = self._select_feasible(feasible, priority)
        reason_by_priority = {
            "accuracy": "The selected model has the highest fixed-split WESAD F1 among models satisfying the constraints.",
            "size": "The selected model has the smallest model file among models satisfying the constraints.",
            "latency": "The selected model has the lowest local CPU edge-proxy latency among models satisfying the constraints.",
            "balanced": "Only one model satisfies the supplied constraints, so it is the feasible recommendation.",
        }
        return DeploymentRecommendation(
            recommended_model=selected.model,
            reason=reason_by_priority[priority],
            supporting_metrics=self._supporting_metrics(constraints, selected),
            tradeoffs=self._tradeoffs_for(selected),
            warnings_limitations=self._warnings_limitations(),
        )

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "models": list(self.metrics),
            "accepted_constraints": ["max_model_size_kb", "max_latency_ms", "priority", "target_device_note"],
            "warnings": self._warnings_limitations(),
        }

    def _effective_priority(self, constraints: DeploymentConstraints) -> Priority:
        if constraints.prefer_accuracy:
            return "accuracy"
        if constraints.prefer_small_model:
            return "size"
        if constraints.priority not in {"accuracy", "size", "latency", "balanced"}:
            return "balanced"
        return constraints.priority

    def _fits(self, metric: ModelDeploymentMetric, constraints: DeploymentConstraints) -> bool:
        if constraints.max_model_size_kb is not None and metric.model_size_kb > constraints.max_model_size_kb:
            return False
        if constraints.max_latency_ms is not None and metric.latency_ms is None:
            return False
        if constraints.max_latency_ms is not None and metric.latency_ms is not None and metric.latency_ms > constraints.max_latency_ms:
            return False
        return True

    def _select_feasible(
        self,
        feasible: dict[str, ModelDeploymentMetric],
        priority: Priority,
    ) -> ModelDeploymentMetric:
        if priority == "size":
            return min(feasible.values(), key=lambda metric: metric.model_size_bytes)
        if priority == "latency":
            return min(feasible.values(), key=lambda metric: float("inf") if metric.latency_ms is None else metric.latency_ms)
        return max(feasible.values(), key=lambda metric: metric.f1)

    def _supporting_metrics(
        self,
        constraints: DeploymentConstraints,
        selected: ModelDeploymentMetric | None = None,
    ) -> dict[str, object]:
        rf = self.metrics["random_forest"]
        cnn = self.metrics["compact_cnn"]
        metrics: dict[str, object] = {
            "target_device_note": constraints.effective_target_device_note,
            "priority": self._effective_priority(constraints),
            "max_model_size_kb": "not specified" if constraints.max_model_size_kb is None else constraints.max_model_size_kb,
            "max_latency_ms": "not specified" if constraints.max_latency_ms is None else constraints.max_latency_ms,
            "random_forest_f1": f"{rf.f1:.4f}",
            "random_forest_auroc": f"{rf.auroc:.4f}",
            "random_forest_size_bytes": rf.model_size_bytes,
            "random_forest_size_kb": f"{rf.model_size_kb:.1f}",
            "random_forest_latency_ms_per_window": self._format_latency(rf.latency_ms),
            "compact_cnn_f1": f"{cnn.f1:.4f}",
            "compact_cnn_auroc": f"{cnn.auroc:.4f}",
            "compact_cnn_size_bytes": cnn.model_size_bytes,
            "compact_cnn_size_kb": f"{cnn.model_size_kb:.1f}",
            "compact_cnn_latency_ms_per_window": self._format_latency(cnn.latency_ms),
            "compact_cnn_parameters": cnn.parameter_count,
            "size_ratio_rf_to_cnn": f"{rf.model_size_bytes / cnn.model_size_bytes:.1f}x",
        }
        tcn = self.metrics.get("compact_tcn")
        if tcn is not None:
            metrics.update(
                {
                    "compact_tcn_f1": f"{tcn.f1:.4f}",
                    "compact_tcn_auroc": f"{tcn.auroc:.4f}",
                    "compact_tcn_size_bytes": tcn.model_size_bytes,
                    "compact_tcn_size_kb": f"{tcn.model_size_kb:.1f}",
                    "compact_tcn_latency_ms_per_window": self._format_latency(tcn.latency_ms),
                    "compact_tcn_parameters": "n/a" if tcn.parameter_count is None else tcn.parameter_count,
                    "compact_tcn_optional_baseline": True,
                }
            )
        if selected is not None:
            metrics.update(
                {
                    "selected_model": selected.model,
                    "selected_f1": f"{selected.f1:.4f}",
                    "selected_auroc": f"{selected.auroc:.4f}",
                    "selected_model_size_kb": f"{selected.model_size_kb:.1f}",
                    "selected_latency_ms_per_window": self._format_latency(selected.latency_ms),
                    "selected_parameters": "n/a" if selected.parameter_count is None else selected.parameter_count,
                }
            )
        return metrics

    def _tradeoffs_for(self, selected: ModelDeploymentMetric) -> list[str]:
        rf = self.metrics["random_forest"]
        cnn = self.metrics["compact_cnn"]
        if selected.model == "Random Forest":
            return [
                "Random Forest has the stronger fixed-split WESAD F1 and AUROC and the lower local CPU latency.",
                f"Random Forest is much larger ({rf.model_size_kb:.1f} KB) than Compact CNN ({cnn.model_size_kb:.1f} KB).",
                "Use Compact CNN instead when strict memory or storage budget is the binding deployment constraint.",
            ]
        if selected.model == "Compact CNN":
            return [
                "Compact CNN is about 45x smaller than Random Forest while keeping a competitive fixed-split F1.",
                f"Compact CNN local CPU latency ({self._format_latency(cnn.latency_ms)} ms/window) is slightly slower than Random Forest ({self._format_latency(rf.latency_ms)} ms/window).",
                "Use Random Forest instead when accuracy is prioritized and the memory budget can accommodate the larger model.",
            ]
        return [
            f"{selected.model} is an optional classifier baseline loaded from local result artifacts.",
            "Use it cautiously until its subject-split robustness is evaluated.",
            f"Available resource measurements are local CPU/laptop edge-proxy results; latency is {self._format_latency(selected.latency_ms)} ms/window when present.",
            "It does not replace the established RF/CNN baselines in the current paper framing.",
        ]

    def _constraint_failures(self, constraints: DeploymentConstraints) -> list[str]:
        failures: list[str] = []
        for metric in self.metrics.values():
            failed: list[str] = []
            if constraints.max_model_size_kb is not None and metric.model_size_kb > constraints.max_model_size_kb:
                failed.append(f"size {metric.model_size_kb:.1f} KB exceeds {constraints.max_model_size_kb:.1f} KB")
            if constraints.max_latency_ms is not None and metric.latency_ms is None:
                failed.append("latency is not available in local artifacts")
            if constraints.max_latency_ms is not None and metric.latency_ms is not None and metric.latency_ms > constraints.max_latency_ms:
                failed.append(f"latency {metric.latency_ms:.4f} ms/window exceeds {constraints.max_latency_ms:.4f}")
            if failed:
                failures.append(f"{metric.model}: " + "; ".join(failed))
        return failures or ["No explicit failed constraint was detected, but no feasible model was selected."]

    def _load_optional_tcn_metric(self) -> None:
        baseline_row = self._find_model_row(
            [
                self.root / "results" / "wesad_tcn" / "tables" / "baseline_metrics.csv",
                self.root / "results" / "wesad" / "tables" / "baseline_metrics.csv",
            ],
            "compact_tcn",
        )
        if baseline_row is None:
            return

        resource_row = self._find_model_row(
            [
                self.root / "results" / "wesad_tcn" / "tables" / "resource_metrics_tcn.csv",
                self.root / "results" / "wesad_tcn" / "tables" / "resource_metrics.csv",
                self.root / "results" / "wesad_tcn" / "tables" / "resource_metrics_extended.csv",
                self.root / "results" / "edge_benchmark_tcn" / "tables" / "edge_benchmark_metrics.csv",
                self.root / "results" / "edge_benchmark" / "tables" / "edge_benchmark_metrics.csv",
            ],
            "compact_tcn",
        )

        f1 = self._parse_float(baseline_row.get("f1"))
        auroc = self._parse_float(baseline_row.get("auroc"))
        size = self._parse_int(baseline_row.get("model_size_bytes"))
        parameter_count = self._parse_int(baseline_row.get("parameter_count"))
        latency = None
        if resource_row is not None:
            latency = self._parse_float(
                resource_row.get("total_latency_ms")
                or resource_row.get("latency_ms")
                or resource_row.get("prediction_latency_ms")
            )
            size = size or self._parse_int(resource_row.get("model_size_bytes"))
            parameter_count = parameter_count or self._parse_int(resource_row.get("parameter_count"))

        if f1 is None or auroc is None or size is None:
            return

        self.metrics["compact_tcn"] = ModelDeploymentMetric(
            model="Compact TCN",
            f1=f1,
            auroc=auroc,
            model_size_bytes=size,
            latency_ms=latency,
            parameter_count=parameter_count,
            note="Optional edge-oriented TCN baseline loaded from local result artifacts.",
        )

    def _find_model_row(self, paths: list[Path], model_name: str) -> dict[str, str] | None:
        for path in paths:
            if not path.exists():
                continue
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("model") == model_name:
                        return row
        return None

    def _parse_float(self, value: object) -> float | None:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None

    def _parse_int(self, value: object) -> int | None:
        parsed = self._parse_float(value)
        return None if parsed is None else int(parsed)

    def _format_latency(self, value: float | None) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    def _warnings_limitations(self) -> list[str]:
        warnings = [LOCAL_CPU_WARNING, CLINICAL_WARNING]
        if "compact_tcn" in self.metrics:
            warnings.append(TCN_WARNING)
        return warnings
