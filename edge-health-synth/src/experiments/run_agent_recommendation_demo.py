from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.agents.deployment_recommendation_agent import DeploymentConstraints, DeploymentRecommendationAgent
from src.agents.result_explanation_agent import ResultExplanationAgent
from src.rag.result_index import ResultIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local agent/RAG deployment recommendation demo.")
    parser.add_argument("--query", "--question", dest="query", type=str, default=None)
    parser.add_argument("--max_model_size_kb", type=float, default=None)
    parser.add_argument("--max_latency_ms", type=float, default=None)
    parser.add_argument("--priority", choices=["accuracy", "size", "latency", "balanced"], default="balanced")
    parser.add_argument("--target_device_note", "--target_device", dest="target_device_note", type=str, default="unspecified edge device")
    parser.add_argument("--output_dir", type=Path, default=Path("results/agent_demo"))
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--prefer_accuracy", action="store_true", help="Backward-compatible alias for --priority accuracy.")
    parser.add_argument("--prefer_small_model", action="store_true", help="Backward-compatible alias for --priority size.")
    return parser.parse_args()


def _priority(args: argparse.Namespace) -> str:
    if args.prefer_accuracy and args.prefer_small_model:
        return "balanced"
    if args.prefer_accuracy:
        return "accuracy"
    if args.prefer_small_model:
        return "size"
    return args.priority


def _query(args: argparse.Namespace, priority: str) -> str:
    if args.query:
        return args.query
    parts = ["Which WESAD model should be deployed?"]
    if args.max_model_size_kb is not None:
        parts.append(f"Model-size budget: {args.max_model_size_kb:g} KB.")
    if args.max_latency_ms is not None:
        parts.append(f"Latency budget: {args.max_latency_ms:g} ms/window.")
    parts.append(f"Priority: {priority}.")
    if args.target_device_note:
        parts.append(f"Target device note: {args.target_device_note}.")
    return " ".join(parts)


def build_report(args: argparse.Namespace) -> str:
    priority = _priority(args)
    constraints = DeploymentConstraints(
        max_model_size_kb=args.max_model_size_kb,
        max_latency_ms=args.max_latency_ms,
        priority=priority,
        target_device_note=args.target_device_note,
    )
    query = _query(args, priority)
    index = ResultIndex()
    retrieved = index.retrieve(query, top_k=5)
    recommendation = DeploymentRecommendationAgent().recommend(constraints)
    explanation = ResultExplanationAgent().explain(query, retrieved, recommendation)

    artifact_status = index.summarize()
    retrieved_text = "\n".join(
        f"- `{item.source}` ({item.artifact_type}, score {item.score:.2f}): {item.snippet}" for item in retrieved
    ) or "- No local snippets matched the query; built-in scoped recommendation metrics were used."
    warnings_text = "\n".join(f"- {warning}" for warning in recommendation.warnings_limitations)

    return "\n".join(
        [
            "# Agent Deployment Recommendation Demo",
            "",
            "This local demo adds an agent-assisted result retrieval and deployment recommendation layer above the "
            "existing WESAD Random Forest and Compact CNN experiments. It does not rerun WESAD experiments and does "
            "not introduce new model families.",
            "",
            "## Loaded Artifact Summary",
            "",
            artifact_status,
            "",
            "## User Query",
            "",
            query,
            "",
            "## Retrieved Evidence",
            "",
            retrieved_text,
            "",
            "## Recommendation",
            "",
            recommendation.to_markdown(),
            "",
            "## Explanation",
            "",
            explanation,
            "",
            "## Warnings and Limitations",
            "",
            warnings_text,
            "- The result explanation is template-based and local; no cloud LLM or paid API is required.",
            "- WESAD is the labeled benchmark; real wearable CSV ingestion is for demo/preview unless labels and a supervised protocol are provided.",
            "- The software does not make clinical or diagnostic claims.",
            "",
        ]
    )


def main() -> int:
    args = parse_args()
    if args.prefer_accuracy and args.prefer_small_model:
        print(
            "Both --prefer_accuracy and --prefer_small_model were set; using balanced priority.",
            file=sys.stderr,
        )

    report = build_report(args)
    output_path = args.output_path or args.output_dir / "deployment_recommendation_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
