from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from src.agents.base_agent import BaseAgent


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VAE_FIXED_SPLIT_WARNING = "VAE results are fixed WESAD split only; VAE subject-split robustness has not been evaluated."
VAE_VARIANCE_WARNING = "Saved VAE examples remain lower-variance in some channels."


@dataclass(frozen=True)
class TrainingStrategyRecommendation:
    recommended_training_strategy: str
    reason: str
    supporting_metrics: dict[str, object]
    warnings_limitations: list[str] = field(default_factory=list)


class TrainingStrategyRecommendationAgent(BaseAgent):
    """Recommend a training/augmentation strategy separately from the deployed classifier."""

    name: ClassVar[str] = "training_strategy_recommendation_agent"
    description: ClassVar[str] = "Recommend real-only, lightweight, mixup, or exploratory VAE training strategies."

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or PROJECT_ROOT
        self.vae_metrics_path = self.root / "results" / "wesad_vae" / "tables" / "vae_aug_metrics.csv"

    def run(self, query: str, deployment_model: str = "") -> TrainingStrategyRecommendation:
        return self.recommend(query, deployment_model)

    def recommend(self, query: str, deployment_model: str = "") -> TrainingStrategyRecommendation:
        query_lower = query.lower()
        deployment_key = self._deployment_model_key(deployment_model)
        vae_summary = self._load_vae_summary()

        if self._asks_about_robustness(query_lower):
            return TrainingStrategyRecommendation(
                recommended_training_strategy="real-only or lightweight augmentation",
                reason=(
                    "For robustness-oriented questions, prefer strategies that have been evaluated in repeated "
                    "subject-wise splits. VAE should remain exploratory until its subject-split behavior is tested."
                ),
                supporting_metrics={
                    "subject_split_rf_f1": "0.4612 +/- 0.1817",
                    "subject_split_cnn_f1": "0.5668 +/- 0.0604",
                    "cnn_limited_real_only_f1": "0.5441 +/- 0.0488",
                    "cnn_limited_real_plus_synthetic_f1": "0.5458 +/- 0.0765",
                    "vae_subject_split_tested": False,
                },
                warnings_limitations=[VAE_FIXED_SPLIT_WARNING],
            )

        if self._asks_about_mixup_or_lightweight(query_lower) and not self._asks_about_vae(query_lower):
            return TrainingStrategyRecommendation(
                recommended_training_strategy="mixup",
                reason=(
                    "In the Compact CNN 50% real-data ablation, same-class mixup had the best lightweight "
                    "augmentation F1 (0.9520). VAE is a separate exploratory generative baseline rather than a "
                    "lightweight augmentation method."
                ),
                supporting_metrics={
                    "real_only_f1": "0.7938",
                    "jitter_f1": "0.9021",
                    "scaling_f1": "0.8377",
                    "mixup_f1": "0.9520",
                    "permutation_f1": "0.8958",
                    "all_combined_f1": "0.9071",
                },
            )

        if (
            deployment_key == "compact_tcn"
            and self._asks_about_best_f1(query_lower)
            and not self._asks_about_vae(query_lower)
        ):
            return TrainingStrategyRecommendation(
                recommended_training_strategy="real-only Compact TCN baseline",
                reason=(
                    "Compact TCN is the strongest fixed-split real-only classifier baseline in the indexed deployment "
                    "metrics. VAE augmentation has been evaluated for RF/CNN rows, not for TCN, so VAE-CNN should be "
                    "reported as an exploratory training-strategy comparison rather than a TCN training recipe."
                ),
                supporting_metrics={
                    "compact_tcn_fixed_split_f1": "0.9556",
                    "compact_tcn_subject_split_tested": False,
                    "cnn_best_vae_f1": vae_summary.get("compact_cnn", {}).get("best_f1") if vae_summary else "n/a",
                    "vae_augmented_tcn_tested": False,
                },
                warnings_limitations=[
                    VAE_FIXED_SPLIT_WARNING,
                ],
            )

        if vae_summary and self._should_surface_vae(query_lower, deployment_key):
            model_key = deployment_key if deployment_key in {"random_forest", "compact_cnn"} else "compact_cnn"
            selected = vae_summary.get(model_key, {})
            best_overall = vae_summary.get("best_overall", {})
            return TrainingStrategyRecommendation(
                recommended_training_strategy="VAE augmentation",
                reason=(
                    "Use VAE augmentation as an exploratory training strategy for the scoped RF/CNN classifiers. "
                    f"For {self._display_model(model_key)}, the best fixed-split VAE row used ratio "
                    f"{selected.get('best_ratio', 'n/a')} with F1 {selected.get('best_f1', 'n/a')} versus real-only "
                    f"F1 {selected.get('real_only_f1', 'n/a')}. The strongest fixed-split VAE result overall was "
                    f"{self._display_model(str(best_overall.get('model', model_key)))} at ratio "
                    f"{best_overall.get('best_ratio', 'n/a')} with F1 {best_overall.get('best_f1', 'n/a')}."
                ),
                supporting_metrics={
                    "strategy_role": "training augmentation only",
                    "deployment_model_remains": self._display_model(model_key),
                    "rf_real_only_f1": vae_summary.get("random_forest", {}).get("real_only_f1"),
                    "rf_best_vae_ratio": vae_summary.get("random_forest", {}).get("best_ratio"),
                    "rf_best_vae_f1": vae_summary.get("random_forest", {}).get("best_f1"),
                    "cnn_real_only_f1": vae_summary.get("compact_cnn", {}).get("real_only_f1"),
                    "cnn_best_vae_ratio": vae_summary.get("compact_cnn", {}).get("best_ratio"),
                    "cnn_best_vae_f1": vae_summary.get("compact_cnn", {}).get("best_f1"),
                },
                warnings_limitations=[VAE_FIXED_SPLIT_WARNING, VAE_VARIANCE_WARNING],
            )

        return TrainingStrategyRecommendation(
            recommended_training_strategy="real-only baseline",
            reason=(
                "No augmentation-specific query was detected. Use the real-only baseline as the conservative reference, "
                "then compare lightweight or VAE augmentation when the paper/demo question asks about synthetic training."
            ),
            supporting_metrics={
                "rf_real_only_f1": "0.9236",
                "cnn_real_only_f1": "0.9039",
            },
        )

    def summarize(self) -> dict[str, object]:
        return {
            **super().summarize(),
            "strategy_scope": "training and augmentation strategy only",
            "deployment_scope": "final deployed classifier remains Random Forest, Compact CNN, or optional Compact TCN when metrics exist",
            "vae_metrics_path": str(self.vae_metrics_path.relative_to(self.root)),
        }

    def _load_vae_summary(self) -> dict[str, dict[str, str | float]] | None:
        if not self.vae_metrics_path.exists():
            return None

        with self.vae_metrics_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        summary: dict[str, dict[str, str | float]] = {}
        for model in ("random_forest", "compact_cnn"):
            model_rows = [row for row in rows if row.get("model") == model]
            real_rows = [row for row in model_rows if row.get("synthetic_method") == "real_only"]
            vae_rows = [row for row in model_rows if row.get("synthetic_method") == "vae"]
            if not model_rows:
                continue
            best = max(vae_rows, key=lambda row: self._float(row.get("f1")), default=None)
            summary[model] = {
                "real_only_f1": self._format_float(real_rows[0].get("f1")) if real_rows else "n/a",
                "real_only_auroc": self._format_float(real_rows[0].get("auroc")) if real_rows else "n/a",
                "best_ratio": self._format_ratio(best.get("synthetic_ratio")) if best else "n/a",
                "best_f1": self._format_float(best.get("f1")) if best else "n/a",
                "best_auroc": self._format_float(best.get("auroc")) if best else "n/a",
            }

        best_overall: dict[str, str | float] | None = None
        for model, values in summary.items():
            f1 = self._float(values.get("best_f1"))
            if best_overall is None or f1 > self._float(best_overall.get("best_f1")):
                best_overall = {"model": model, **values}
        if best_overall is not None:
            summary["best_overall"] = best_overall
        return summary

    def _should_surface_vae(self, query: str, deployment_key: str | None) -> bool:
        if self._asks_about_vae(query) or self._asks_about_best_f1(query):
            return True
        if deployment_key == "compact_cnn" and self._asks_about_deployment(query):
            return True
        return False

    def _asks_about_deployment(self, query: str) -> bool:
        return any(term in query for term in ["deploy", "deployment", "model", "memory", "size", "kb", "latency"])

    def _asks_about_best_f1(self, query: str) -> bool:
        return any(term in query for term in ["best f1", "highest f1", "best", "accuracy"])

    def _asks_about_vae(self, query: str) -> bool:
        return any(term in query for term in ["vae", "variational", "autoencoder", "generative"])

    def _asks_about_mixup_or_lightweight(self, query: str) -> bool:
        return any(term in query for term in ["augmentation", "synthetic", "mixup", "jitter", "scaling", "permutation", "lightweight"])

    def _asks_about_robustness(self, query: str) -> bool:
        return any(term in query for term in ["robust", "subject", "split", "partition", "generalization"])

    def _deployment_model_key(self, deployment_model: str) -> str | None:
        value = deployment_model.lower()
        if "random forest" in value:
            return "random_forest"
        if "compact cnn" in value:
            return "compact_cnn"
        if "compact tcn" in value:
            return "compact_tcn"
        return None

    def _display_model(self, model: str) -> str:
        if model == "random_forest":
            return "Random Forest"
        if model == "compact_cnn":
            return "Compact CNN"
        if model == "compact_tcn":
            return "Compact TCN"
        return model

    def _float(self, value: object) -> float:
        try:
            return float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return float("-inf")

    def _format_float(self, value: object) -> str:
        parsed = self._float(value)
        return "n/a" if parsed == float("-inf") else f"{parsed:.4f}"

    def _format_ratio(self, value: object) -> str:
        parsed = self._float(value)
        return "n/a" if parsed == float("-inf") else f"{parsed:g}"
