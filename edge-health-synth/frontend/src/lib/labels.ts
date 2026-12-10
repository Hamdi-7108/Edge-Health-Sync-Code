import type { DatasetSummary, ExperimentSummary } from "./types";

const RESULT_LABELS: Record<string, string> = {
  edge_benchmark: "Edge benchmark metrics",
  web: "Web synthetic demo",
  wesad: "WESAD baseline",
  wesad_ablation: "WESAD augmentation ablation",
  wesad_limited_both: "WESAD limited-data study",
  wesad_subject_splits: "WESAD subject-split robustness",
  wesad_tcn: "WESAD TCN edge baseline",
  wesad_vae: "WESAD VAE generative baseline"
};

export function resultDisplayName(name: string) {
  return RESULT_LABELS[name] ?? name;
}

export function resultOptionLabel(experiment: ExperimentSummary, suffix?: string) {
  const label = resultDisplayName(experiment.name);
  const base = label === experiment.name ? label : `${label} (${experiment.name})`;
  return suffix ? `${base} ${suffix}` : base;
}

export function datasetOptionLabel(dataset: DatasetSummary) {
  if (dataset.name === "wesad_4hz_30s_50ov" || dataset.path.endsWith("wesad_4hz_30s_50ov.npz")) {
    return "WESAD processed windows, 4 Hz, 30 s, 50% overlap";
  }
  return dataset.name;
}
