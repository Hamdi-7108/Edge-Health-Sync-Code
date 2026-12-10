from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RetrievedResult:
    source: str
    score: float
    snippet: str
    artifact_type: str = "local_result"


@dataclass(frozen=True)
class ArtifactLoadStatus:
    source: str
    exists: bool
    detail: str


@dataclass(frozen=True)
class IndexedDocument:
    source: str
    text: str
    artifact_type: str


class ResultIndex:
    """Tiny local result knowledge base using keyword retrieval over local artifacts only."""

    DEFAULT_PATHS = [
        Path("results/wesad/tables/baseline_metrics.csv"),
        Path("results/wesad/tables/synthetic_aug_metrics.csv"),
        Path("results/wesad_limited_both/tables/limited_data_metrics.csv"),
        Path("results/wesad/tables/resource_metrics_extended.csv"),
        Path("results/edge_benchmark/tables/edge_benchmark_metrics.csv"),
        Path("results/wesad_ablation/tables/augmentation_ablation_metrics.csv"),
        Path("results/wesad_subject_splits/subject_split_diagnostic_report.md"),
        Path("../paper_results_summary.md"),
        Path("../agent_system_paper_notes.md"),
    ]
    DEFAULT_OPTIONAL_PATHS = [
        Path("results/wesad_vae/tables/vae_aug_metrics.csv"),
        Path("results/wesad_vae/tables/vae_training_losses.csv"),
        Path("results/wesad_tcn/tables/baseline_metrics.csv"),
        Path("results/wesad_tcn/tables/resource_metrics_tcn.csv"),
        Path("results/wesad_tcn/tables/resource_metrics.csv"),
        Path("reports/vae_paper_note.md"),
        Path("reports/tcn_paper_note.md"),
    ]

    QUERY_EXPANSIONS = {
        "deploy": {"deployment", "model", "resource", "latency", "size", "edge"},
        "deployment": {"deploy", "model", "resource", "latency", "size", "edge"},
        "memory": {"size", "bytes", "kb", "footprint", "resource"},
        "small": {"size", "bytes", "kb", "compact", "cnn"},
        "latency": {"resource", "benchmark", "window", "cpu"},
        "accuracy": {"f1", "auroc", "precision", "recall", "baseline"},
        "best": {"f1", "auroc", "baseline", "ablation"},
        "augmentation": {"synthetic", "jitter", "scaling", "mixup", "permutation", "ablation"},
        "synthetic": {"augmentation", "jitter", "scaling", "mixup", "permutation", "limited"},
        "generative": {"vae", "synthetic", "augmentation", "baseline"},
        "vae": {"variational", "autoencoder", "generative", "synthetic", "augmentation"},
        "variational": {"vae", "autoencoder", "generative"},
        "tcn": {"temporal", "convolutional", "classifier", "baseline", "edge"},
        "temporal": {"tcn", "convolutional", "classifier"},
        "loss": {"vae", "training", "reconstruction", "kl"},
        "losses": {"vae", "training", "reconstruction", "kl"},
        "robust": {"subject", "split", "partition", "subject_split", "robustness"},
        "subjects": {"subject", "split", "partition", "robustness"},
        "subject": {"subjects", "split", "partition", "robustness"},
    }

    def __init__(
        self,
        root: Path | None = None,
        paths: list[Path] | None = None,
        optional_paths: list[Path] | None = None,
    ) -> None:
        self.root = root or PROJECT_ROOT
        self.paths = paths or self.DEFAULT_PATHS
        self.optional_paths = optional_paths if optional_paths is not None else self.DEFAULT_OPTIONAL_PATHS
        self.documents: list[IndexedDocument] = []
        self.load_status: list[ArtifactLoadStatus] = []
        self._load_documents()

    @property
    def loaded_sources(self) -> list[str]:
        return [status.source for status in self.load_status if status.exists]

    @property
    def missing_sources(self) -> list[str]:
        return [status.source for status in self.load_status if not status.exists]

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedResult]:
        query_terms = self._expand_terms(self._tokens(question))
        if not query_terms:
            return []

        scored: list[RetrievedResult] = []
        for document in self.documents:
            document_terms = self._tokens(f"{document.source} {document.text}")
            if not document_terms:
                continue
            overlap = query_terms.intersection(document_terms)
            if not overlap:
                continue
            score = len(overlap) / max(len(query_terms), 1)
            score += self._source_boost(question, document.source, document.text)
            scored.append(
                RetrievedResult(
                    source=document.source,
                    score=score,
                    snippet=self._snippet(document.text, query_terms),
                    artifact_type=document.artifact_type,
                )
            )
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]

    def summarize(self) -> str:
        if not self.load_status:
            return "No result artifact paths were configured."
        lines = ["Local result knowledge base artifact status:"]
        if self.loaded_sources:
            lines.append("Loaded:")
            lines.extend(f"- {source}" for source in self.loaded_sources)
        if self.missing_sources:
            lines.append("Missing:")
            lines.extend(f"- {source}" for source in self.missing_sources)
        return "\n".join(lines)

    def summary_dict(self) -> dict[str, list[str]]:
        return {
            "loaded": self.loaded_sources,
            "missing": self.missing_sources,
        }

    def _load_documents(self) -> None:
        for relative_path in self.paths:
            self._load_path(relative_path, optional=False)
        for relative_path in self.optional_paths:
            self._load_path(relative_path, optional=True)

    def _load_path(self, relative_path: Path, optional: bool = False) -> None:
        path = (self.root / relative_path).resolve()
        source = self._display_source(path)
        if not path.exists():
            if optional:
                return
            self.load_status.append(ArtifactLoadStatus(source=source, exists=False, detail="missing"))
            return
        try:
            documents = self._documents_for_path(path, source)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            if optional:
                return
            self.load_status.append(ArtifactLoadStatus(source=source, exists=False, detail=f"failed to load: {exc}"))
            return
        self.documents.extend(documents)
        self.load_status.append(
            ArtifactLoadStatus(source=source, exists=True, detail=f"loaded {len(documents)} searchable entries")
        )

    def _documents_for_path(self, path: Path, source: str) -> list[IndexedDocument]:
        if path.suffix.lower() == ".csv":
            return self._csv_documents(path, source)
        return self._markdown_documents(path, source)

    def _csv_documents(self, path: Path, source: str) -> list[IndexedDocument]:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            header = reader.fieldnames or []

        documents = [
            IndexedDocument(
                source=source,
                text=f"CSV table {path.name}. Columns: {', '.join(header)}. Rows: {len(rows)}.",
                artifact_type="csv_table_summary",
            )
        ]
        for index, row in enumerate(rows, start=1):
            row_text = "; ".join(f"{key}={value}" for key, value in row.items())
            documents.append(
                IndexedDocument(
                    source=f"{source}#row-{index}",
                    text=f"CSV row from {path.name}: {row_text}",
                    artifact_type="csv_row",
                )
            )
        return documents

    def _markdown_documents(self, path: Path, source: str) -> list[IndexedDocument]:
        text = path.read_text(encoding="utf-8")
        sections = self._split_markdown_sections(text)
        return [
            IndexedDocument(source=f"{source}#{index}", text=section, artifact_type="markdown_section")
            for index, section in enumerate(sections, start=1)
            if section.strip()
        ]

    def _split_markdown_sections(self, text: str, max_chars: int = 1800) -> list[str]:
        raw_sections = re.split(r"(?m)(?=^#{1,4}\s+)", text)
        sections: list[str] = []
        for section in raw_sections:
            section = section.strip()
            if not section:
                continue
            if len(section) <= max_chars:
                sections.append(section)
                continue
            for start in range(0, len(section), max_chars):
                sections.append(section[start : start + max_chars])
        return sections

    def _display_source(self, path: Path) -> str:
        for base in (self.root, self.root.parent):
            try:
                return str(path.relative_to(base))
            except ValueError:
                continue
        return str(path)

    def _tokens(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-zA-Z0-9_]+", text.lower()) if len(token) > 1}

    def _expand_terms(self, terms: set[str]) -> set[str]:
        expanded = set(terms)
        for term in list(terms):
            expanded.update(self.QUERY_EXPANSIONS.get(term, set()))
        return expanded

    def _source_boost(self, question: str, source: str, text: str = "") -> float:
        question_lower = question.lower()
        source_lower = source.lower()
        text_lower = text.lower()
        augmentation_query = any(term in question_lower for term in ["augmentation", "synthetic", "mixup", "jitter"])
        boost = 0.0
        if augmentation_query and "ablation" in source_lower:
            boost += 0.8
        if augmentation_query and "augmentation_method=mixup" in text_lower:
            boost += 0.3
        if augmentation_query and "baseline_metrics" in source_lower:
            boost -= 0.5
        vae_query = any(term in question_lower for term in ["vae", "variational", "generative"])
        if vae_query and (
            "vae" in source_lower or "vae" in text_lower or "generative" in text_lower
        ):
            boost += 0.6
        if vae_query and "vae_aug_metrics" in source_lower:
            boost += 0.9
        if vae_query and "vae_training_losses" in source_lower:
            boost += 0.2
        if vae_query and "paper_results_summary" in source_lower:
            boost -= 0.4
        if any(term in question_lower for term in ["tcn", "temporal", "convolutional"]) and (
            "tcn" in source_lower or "compact_tcn" in text_lower
        ):
            boost += 0.7
        if any(term in question_lower for term in ["subject", "robust", "split", "partition"]) and "subject_split" in source_lower:
            boost += 0.35
        if any(term in question_lower for term in ["deploy", "latency", "memory", "size", "kb"]) and (
            "baseline_metrics" in source_lower or "resource" in source_lower or "edge_benchmark" in source_lower
        ):
            boost += 0.25
        if (
            not augmentation_query
            and any(term in question_lower for term in ["f1", "accuracy", "auroc", "best"])
            and "baseline_metrics" in source_lower
        ):
            boost += 0.65
        if any(term in question_lower for term in ["f1", "accuracy", "auroc", "best"]) and "vae_aug_metrics" in source_lower:
            boost += 0.75
        if any(term in question_lower for term in ["f1", "accuracy", "auroc", "best"]) and "ablation" in source_lower:
            boost += 0.2
        if not any(term in question_lower for term in ["subject", "subjects", "robust", "split", "partition"]) and (
            "subject_split" in source_lower
        ):
            boost -= 0.2
        return boost

    def _snippet(self, text: str, query_terms: set[str], width: int = 520) -> str:
        lower = text.lower()
        positions = [lower.find(term) for term in query_terms if lower.find(term) >= 0]
        start = max(0, min(positions) - 120) if positions else 0
        snippet = text[start : start + width].replace("\n", " ")
        return re.sub(r"\s+", " ", snippet).strip()
