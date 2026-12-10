from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from src.agents.base_agent import BaseAgent
from src.agents.deployment_recommendation_agent import DeploymentRecommendation
from src.agents.training_strategy_recommendation_agent import TrainingStrategyRecommendation
from src.rag.result_index import RetrievedResult


class ExplanationBackend(Protocol):
    """Optional future LLM backend interface.

    The current system does not require or call an external LLM. A later implementation can provide
    an object with this method and reuse the same retrieved evidence and recommendation payloads.
    """

    def generate(
        self,
        query: str,
        retrieved_evidence: list[RetrievedResult],
        recommendation: DeploymentRecommendation,
    ) -> str:
        ...


@dataclass(frozen=True)
class ResultExplanationAgent(BaseAgent):
    """Template-based RAG-style explanation generator with no external API requirement."""

    name: ClassVar[str] = "result_explanation_agent"
    description: ClassVar[str] = "Generate local RAG-style result explanations from retrieved artifacts and recommendations."

    llm_backend: ExplanationBackend | None = None

    def run(
        self,
        query: str,
        retrieved_evidence: list[RetrievedResult],
        recommendation: DeploymentRecommendation,
        training_strategy: TrainingStrategyRecommendation | None = None,
    ) -> str:
        return self.explain(query, retrieved_evidence, recommendation, training_strategy)

    def explain(
        self,
        query: str,
        retrieved_evidence: list[RetrievedResult],
        recommendation: DeploymentRecommendation,
        training_strategy: TrainingStrategyRecommendation | None = None,
    ) -> str:
        if self.llm_backend is not None:
            return self.llm_backend.generate(query, retrieved_evidence, recommendation)

        query_lower = query.lower()
        if self._asks_about_deployment(query_lower):
            lines = [
                f"For the query, \"{query}\", the local agent layer recommends **{recommendation.recommended_model}**.",
                recommendation.reason,
            ]
        else:
            lines = [
                f"For the query, \"{query}\", the local RAG-style layer retrieved scoped result evidence.",
                "The deployment recommendation field remains scoped to local classifier baselines: Random Forest, Compact CNN, and optional Compact TCN when TCN artifacts exist.",
            ]

        if training_strategy is not None:
            lines.append(f"Recommended training strategy: **{training_strategy.recommended_training_strategy}**.")
            lines.append(f"Recommended deployment model: **{recommendation.recommended_model}**.")
            lines.append(training_strategy.reason)
            if "vae" in training_strategy.recommended_training_strategy.lower():
                lines.append(
                    "Use VAE augmentation to generate training windows for the RF/CNN VAE experiment rows, then deploy "
                    "the trained RF/CNN classifier; VAE is not treated as a deployed classifier. VAE-augmented TCN has "
                    "not been evaluated in the current artifacts."
                )

        if self._asks_about_deployment(query_lower):
            lines.append(
                "Deployment guidance is based on available scoped classifier results. Random Forest has the fastest "
                "local CPU proxy latency but the largest model file, Compact CNN is the smallest neural checkpoint, "
                "and Compact TCN is considered only when local TCN metrics exist."
            )
            if (
                self._mentions_strict_memory(query_lower)
                and recommendation.recommended_model != "no model fully satisfies constraints"
            ):
                if "compact_tcn_f1" in recommendation.supporting_metrics:
                    lines.append(
                        "Under a 50 KB or 100 KB model-size budget, Compact CNN and optional Compact TCN both fit "
                        "when TCN artifacts are present. Compact CNN is smaller and lower-latency in the local CPU "
                        "proxy benchmark; Compact TCN has stronger fixed-split F1 but lacks subject-split robustness."
                    )
                else:
                    lines.append(
                        "Under a 50 KB or 100 KB model-size budget, Compact CNN is the feasible scoped model because "
                        "its reported file size is 33,322 bytes; the Random Forest is 1,522,905 bytes."
                    )
            if "compact_tcn_f1" in recommendation.supporting_metrics:
                lines.append(
                    "Compact TCN is available as an optional fixed-split candidate from local artifacts. Its size and "
                    "latency are local CPU/laptop proxy measurements, and its subject-split robustness has not yet "
                    "been evaluated."
                )

        if self._asks_about_best_f1(query_lower):
            lines.append(
                "For fixed-split real-only classifier baselines, Compact TCN has the highest indexed F1 (0.9556), "
                "followed by Random Forest (0.9236) and Compact CNN (0.9039). In exploratory training-strategy rows, "
                "VAE-augmented Compact CNN reaches F1 0.9630, while same-class mixup gives the highest lightweight "
                "Compact CNN ablation F1 (0.9520). The meaning of 'best F1' therefore depends on whether the question "
                "is about baseline classifiers, training strategies, or robustness-tested results."
            )

        if self._asks_about_augmentation(query_lower):
            lines.append(
                "Synthetic augmentation helps in selected settings rather than uniformly. In the Compact CNN 50% "
                "real-data ablation, real-only F1 was 0.7938, jitter 0.9021, scaling 0.8377, mixup 0.9520, "
                "permutation 0.8958, and all-combined 0.9071. Mixup was best; all-combined improved over real-only "
                "but was not the best method."
            )

        if self._asks_about_vae(query_lower):
            lines.append(
                "On the fixed WESAD split, the exploratory class-wise VAE augmentation baseline improved both scoped "
                "classifiers relative to their real-only rows: Random Forest reached its best VAE F1 at ratio 0.25 "
                "(F1 0.9353, AUROC 0.9821), while Compact CNN reached its best VAE F1 at ratio 1.0 "
                "(F1 0.9630, AUROC 0.9906). These are fixed-split results only; VAE subject-split robustness has "
                "not yet been evaluated, and saved examples remain lower-variance in some channels."
            )
            lines.append(
                "VAE is treated here as an exploratory generative augmentation method, not as a new deployment model "
                "family in the advisor."
            )

        if self._asks_about_robustness(query_lower):
            lines.append(
                "Repeated subject-wise splits were much harder than the fixed split. Across five splits, Random Forest "
                "F1 was 0.4612 +/- 0.1817 and Compact CNN F1 was 0.5668 +/- 0.0604, indicating strong sensitivity to "
                "held-out subject composition. Fixed-split results should therefore be described as single-split "
                "benchmarks, not broad robustness guarantees."
            )
            lines.append(
                "For the 50% limited-data CNN subject-split check, real-only F1 was 0.5441 +/- 0.0488 and real plus "
                "synthetic F1 was 0.5458 +/- 0.0765; AUROC improved from 0.6986 to 0.7331, but the F1 gain was very small."
            )
            if "compact_tcn_f1" in recommendation.supporting_metrics:
                lines.append(
                    "Compact TCN subject-split robustness is not yet available, so TCN should remain an optional "
                    "fixed-split edge baseline rather than a robustness-validated replacement."
                )

        if recommendation.tradeoffs:
            lines.append("Trade-off summary:")
            lines.extend(f"- {tradeoff}" for tradeoff in recommendation.tradeoffs)

        if retrieved_evidence:
            lines.append("Local artifacts used:")
            for item in retrieved_evidence[:5]:
                lines.append(f"- `{item.source}` ({item.artifact_type}, score {item.score:.2f}): {item.snippet}")
        else:
            lines.append(
                "No matching local artifact snippets were retrieved; this answer uses the built-in scoped metrics in the "
                "deployment recommendation agent."
            )

        lines.append("Limitations:")
        lines.extend(f"- {warning}" for warning in recommendation.warnings_limitations)
        if training_strategy is not None:
            lines.extend(f"- {warning}" for warning in training_strategy.warnings_limitations)
        lines.append("- The RAG-style explanation is local/template-based; no external LLM is required in the current implementation.")
        lines.append("- WESAD is the labeled benchmark; real wearable CSV ingestion is demo/preview only unless labels are provided.")
        return "\n".join(lines)

    def summarize(self) -> dict[str, Any]:
        return {
            **super().summarize(),
            "mode": "template-based local RAG-style explanation",
            "external_api_required": False,
            "future_extension": "Provide an ExplanationBackend implementation to integrate an LLM later.",
        }

    def describe(self) -> dict[str, Any]:
        return self.summarize()

    def _asks_about_deployment(self, query: str) -> bool:
        return any(term in query for term in ["deploy", "deployment", "model", "memory", "size", "kb", "latency"])

    def _mentions_strict_memory(self, query: str) -> bool:
        return any(term in query for term in ["50 kb", "50kb", "100 kb", "100kb", "under", "memory", "size", "small"])

    def _asks_about_best_f1(self, query: str) -> bool:
        return any(term in query for term in ["best f1", "highest f1", "accuracy", "best model", "best"])

    def _asks_about_augmentation(self, query: str) -> bool:
        return any(term in query for term in ["augmentation", "synthetic", "mixup", "jitter", "scaling", "permutation"])

    def _asks_about_vae(self, query: str) -> bool:
        return any(term in query for term in ["vae", "variational", "autoencoder", "generative"])

    def _asks_about_robustness(self, query: str) -> bool:
        return any(term in query for term in ["robust", "subject", "split", "partition", "generalization"])
