import { Clock, Download, ExternalLink } from "lucide-react";
import type { ExperimentSummary } from "../lib/types";
import { metricPercent } from "../lib/utils";
import { Button, Card, StatBadge } from "./Ui";

function formatBadgeText(value: string) {
  return value
    .replace(/[_-]+/g, " ")
    .split(" ")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function displayForExperiment(experiment: ExperimentSummary) {
  if (experiment.name === "wesad_subject_splits") {
    return {
      status: "Diagnostic report",
      modelLabel: "Robustness",
      modelValue: "Subject splits",
      accuracyLabel: "RF F1",
      accuracyValue: "0.4612 +/- 0.1817",
      f1Label: "CNN F1",
      f1Value: "0.5668 +/- 0.0604",
      note: "Subject-level variability report available."
    };
  }
  if (experiment.name === "wesad_ablation") {
    return {
      status: "Ablation report",
      modelLabel: "Best method",
      modelValue: "same-class mixup",
      accuracyLabel: "Setting",
      accuracyValue: "CNN, 50% real",
      f1Label: "Best F1",
      f1Value: "0.9520",
      note: "All-combined improved over real-only but was not best."
    };
  }
  if (experiment.status === "empty" && experiment.f1 == null && experiment.accuracy == null) {
    return {
      status: "Report available",
      modelLabel: "Summary",
      modelValue: "Report-only output",
      accuracyLabel: "Metrics",
      accuracyValue: "See report",
      f1Label: "Details",
      f1Value: "Open results",
      note: "No standard metric table found. Open report for details."
    };
  }
  return {
    status: experiment.status,
    modelLabel: "Model",
    modelValue: experiment.model ?? "Not specified",
    accuracyLabel: "Accuracy",
    accuracyValue: metricPercent(experiment.accuracy),
    f1Label: "F1",
    f1Value: metricPercent(experiment.f1),
    note: null
  };
}

export function ExperimentCard({ experiment }: { experiment: ExperimentSummary }) {
  const display = displayForExperiment(experiment);

  return (
    <Card className="transition hover:border-indigo-300/40">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <p className="font-medium text-white">{experiment.name}</p>
            <StatBadge>{formatBadgeText(display.status)}</StatBadge>
          </div>
          <p className="mt-1 flex items-center gap-1 text-xs text-slate-500">
            <Clock size={13} />
            {experiment.created_at ? new Date(experiment.created_at * 1000).toLocaleString() : "No timestamp"}
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="ghost" className="h-9 px-3" aria-label={`View details for ${experiment.name}`} title="View details">
            <ExternalLink size={15} />
            <span className="sr-only">View details</span>
          </Button>
          <Button variant="ghost" className="h-9 px-3" aria-label={`Download metrics for ${experiment.name}`} title="Download metrics">
            <Download size={15} />
            <span className="sr-only">Download metrics</span>
          </Button>
        </div>
      </div>
      <div className="mt-5 grid grid-cols-3 gap-3">
        <div>
          <p className="text-xs text-slate-500">{display.modelLabel}</p>
          <p className="mt-1 text-sm text-slate-100">{display.modelValue}</p>
        </div>
        <div>
          <p className="text-xs text-slate-500">{display.accuracyLabel}</p>
          <p className="mt-1 text-sm text-slate-100">{display.accuracyValue}</p>
        </div>
        <div>
          <p className="text-xs text-slate-500">{display.f1Label}</p>
          <p className="mt-1 text-sm text-slate-100">{display.f1Value}</p>
        </div>
      </div>
      {display.note ? <p className="mt-4 rounded-md border border-line bg-white/5 px-3 py-2 text-xs text-slate-400">{display.note}</p> : null}
    </Card>
  );
}
