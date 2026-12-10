export type DatasetSummary = {
  id: string;
  name: string;
  path: string;
  samples: number;
  channels: string[];
  classes: Record<string, number>;
  splits: Record<string, number>;
  window_size: number;
  target_hz: number | null;
};

export type DatasetPreview = {
  id: string;
  name: string;
  channels: string[];
  target_hz: number | null;
  split: string;
  index: number;
  label: number | null;
  subject: string | null;
  values: Record<string, number[]>;
  time: number[];
};

export type ExperimentSummary = {
  id: string;
  name: string;
  path: string;
  status: string;
  has_synthetic_samples: boolean;
  has_tcn_checkpoint: boolean;
  created_at: number | null;
  model: string | null;
  dataset: string | null;
  synthetic_ratio: number | null;
  accuracy: number | null;
  f1: number | null;
  duration_seconds: number | null;
};

export type ExperimentResults = {
  experiment: ExperimentSummary;
  tables: Record<string, Array<Record<string, string | number | null>>>;
  figures: string[];
};

export type SyntheticSample = {
  count: number;
  index: number;
  channels: string[];
  target_hz: number | null;
  label: number | null;
  synthetic_ratio: number | null;
  augmentation_method: string | null;
  source_window_index: number | null;
  time: number[];
  synthetic: Record<string, number[]>;
  real: Record<string, number[]> | null;
};

export type ExperimentCreate = {
  name: string;
  dataset_path: string;
  experiment_type: "baseline" | "synthetic_aug" | "limited_data" | "resource_eval";
  output_dir: string;
  model: "rf" | "cnn" | "tcn" | "both" | "all";
  ratios: number[];
  fractions: number[];
  synthetic_ratio: number;
  epochs: number;
  batch_size: number;
  rf_n_jobs: number;
  save_synthetic_examples: boolean;
  num_synthetic_examples: number;
};

export type JobStatus = {
  id: string;
  status: string;
  command: string[];
  output_dir: string;
  return_code: number | null;
  started_at: number | null;
  ended_at: number | null;
  log_path: string | null;
  events: Array<Record<string, string | number | null>>;
};

export type DeploymentPriority = "accuracy" | "size" | "latency" | "balanced";

export type DeploymentRecommendationRequest = {
  query: string;
  max_model_size_kb: number | null;
  max_latency_ms: number | null;
  priority: DeploymentPriority;
  target_device_note: string;
};

export type RetrievedEvidence = {
  source: string;
  score: number;
  snippet: string;
  artifact_type: string;
};

export type DeploymentRecommendationResponse = {
  recommended_model: string;
  recommended_training_strategy: string;
  reason: string;
  training_strategy_reason: string;
  supporting_metrics: Record<string, string | number | boolean | null>;
  training_strategy_metrics: Record<string, string | number | boolean | null>;
  retrieved_evidence: RetrievedEvidence[];
  explanation: string;
  warnings: string[];
  training_strategy_warnings: string[];
  loaded_artifacts: string[];
  missing_artifacts: string[];
};
