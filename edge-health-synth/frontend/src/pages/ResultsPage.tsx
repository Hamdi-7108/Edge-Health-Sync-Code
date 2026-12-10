import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { ChartCard } from "../components/Charts";
import { Card, EmptyState, PageHeader, Select } from "../components/Ui";
import { api } from "../lib/api";
import { resultOptionLabel } from "../lib/labels";
import type { ExperimentSummary } from "../lib/types";

type ResultRow = Record<string, string | number | null>;

const LIMITED_DATA_RESULT_NAME = "wesad_limited_both";
const VAE_RESULT_NAME = "wesad_vae";
const TCN_RESULT_NAME = "wesad_tcn";
const BASELINE_RESULT_NAME = "wesad";
const ABLATION_RESULT_NAME = "wesad_ablation";
const LIMITED_SERIES = [
  {
    key: "rf_real_only",
    model: "random_forest",
    trainingMode: "real_only",
    label: "RF real-only"
  },
  {
    key: "rf_real_plus_synthetic",
    model: "random_forest",
    trainingMode: "real_plus_synthetic",
    label: "RF real + synthetic"
  },
  {
    key: "cnn_real_only",
    model: "compact_cnn",
    trainingMode: "real_only",
    label: "CNN real-only"
  },
  {
    key: "cnn_real_plus_synthetic",
    model: "compact_cnn",
    trainingMode: "real_plus_synthetic",
    label: "CNN real + synthetic"
  }
];
const VAE_SERIES = [
  { key: "rf_vae", label: "RF VAE" },
  { key: "cnn_vae", label: "CNN VAE" },
  { key: "rf_real_only", label: "RF real-only reference" },
  { key: "cnn_real_only", label: "CNN real-only reference" }
];

const limitedLabels = Object.fromEntries(LIMITED_SERIES.map((series) => [series.key, series.label]));
const vaeLabels = Object.fromEntries(VAE_SERIES.map((series) => [series.key, series.label]));

function asNumber(value: string | number | null | undefined) {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function limitedSeriesKey(row: ResultRow) {
  const model = String(row.model ?? "");
  const trainingMode = String(row.training_mode ?? "");
  return LIMITED_SERIES.find((series) => series.model === model && series.trainingMode === trainingMode)?.key;
}

function limitedChartRows(rows: ResultRow[]) {
  const byFraction = new Map<number, ResultRow>();

  rows.forEach((row) => {
    const fraction = asNumber(row.real_fraction);
    const f1 = asNumber(row.f1);
    const key = limitedSeriesKey(row);
    if (fraction === null || f1 === null || !key) return;
    const point = byFraction.get(fraction) ?? { real_fraction: fraction };
    point[key] = f1;
    byFraction.set(fraction, point);
  });

  return Array.from(byFraction.values()).sort((left, right) => Number(left.real_fraction) - Number(right.real_fraction));
}

function modelShortName(value: string | number | null | undefined) {
  const model = String(value ?? "").toLowerCase();
  if (model.includes("random") || model.includes("forest")) return "rf";
  if (model.includes("cnn")) return "cnn";
  return null;
}

function vaeChartRows(rows: ResultRow[]) {
  const byRatio = new Map<number, ResultRow>();
  const references: Record<string, number | null> = { rf: null, cnn: null };

  rows.forEach((row) => {
    const ratio = asNumber(row.synthetic_ratio);
    const f1 = asNumber(row.f1);
    const method = String(row.synthetic_method ?? "").toLowerCase();
    const model = modelShortName(row.model);
    if (ratio === null || f1 === null || model === null) return;

    if (method === "real_only") {
      references[model] = f1;
    }

    const point = byRatio.get(ratio) ?? { synthetic_ratio: ratio };
    if (method === "vae") {
      point[`${model}_vae`] = f1;
    }
    if (method === "real_only") {
      point[`${model}_real_only`] = f1;
    }
    byRatio.set(ratio, point);
  });

  const ratios = new Set<number>([0, ...Array.from(byRatio.keys())]);
  return Array.from(ratios)
    .sort((left, right) => left - right)
    .map((ratio) => {
      const point = byRatio.get(ratio) ?? { synthetic_ratio: ratio };
      if (references.rf !== null) point.rf_real_only = references.rf;
      if (references.cnn !== null) point.cnn_real_only = references.cnn;
      return point;
    });
}

function displayModel(value: string | number | null | undefined) {
  const model = String(value ?? "");
  if (model === "random_forest") return "Random Forest";
  if (model === "compact_cnn") return "Compact CNN";
  if (model === "compact_tcn") return "Compact TCN";
  return model || "n/a";
}

function displayMethod(value: string | number | null | undefined) {
  const method = String(value ?? "");
  if (method === "real_only") return "Real only";
  if (method === "vae") return "VAE";
  return method || "n/a";
}

function displayMetric(value: string | number | null | undefined, digits = 4) {
  const numeric = asNumber(value);
  return numeric === null ? "n/a" : numeric.toFixed(digits);
}

function displayCount(value: string | number | null | undefined) {
  const numeric = asNumber(value);
  return numeric === null ? "n/a" : String(Math.round(numeric));
}

function displaySize(value: string | number | null | undefined) {
  const numeric = asNumber(value);
  return numeric === null ? "n/a" : `${Math.round(numeric).toLocaleString()} bytes (${(numeric / 1024).toFixed(2)} KB)`;
}

type TableColumn = {
  key: string;
  label: string;
  format?: (value: string | number | null | undefined, row: ResultRow) => string;
};

function metricCell(value: string | number | null | undefined) {
  return displayMetric(value);
}

function countCell(value: string | number | null | undefined) {
  return displayCount(value);
}

function sizeCell(value: string | number | null | undefined) {
  return displaySize(value);
}

function textCell(value: string | number | null | undefined) {
  return value === null || value === undefined || value === "" ? "n/a" : String(value);
}

function modeCell(value: string | number | null | undefined) {
  const mode = String(value ?? "");
  if (mode === "real_only") return "Real only";
  if (mode === "real_plus_synthetic") return "Real + synthetic";
  return textCell(value);
}

function CompactTable({
  title,
  subtitle,
  rows,
  columns,
  emptyMessage
}: {
  title: string;
  subtitle?: string;
  rows: ResultRow[];
  columns: TableColumn[];
  emptyMessage: string;
}) {
  const visibleColumns = columns.filter((column) =>
    rows.some((row) => row[column.key] !== null && row[column.key] !== undefined && row[column.key] !== "")
  );
  return (
    <Card>
      <div className="mb-4">
        <p className="font-medium text-white">{title}</p>
        {subtitle ? <p className="mt-1 text-xs text-slate-500">{subtitle}</p> : null}
      </div>
      {rows.length ? (
        <div className="overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead className="border-b border-line text-xs uppercase text-slate-500">
              <tr>
                {visibleColumns.map((column) => (
                  <th key={column.key} className="py-2 pr-4 font-medium">{column.label}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-line text-slate-300">
              {rows.map((row, index) => (
                <tr key={`${title}-${index}`}>
                  {visibleColumns.map((column) => (
                    <td key={column.key} className={column.key === "f1" ? "py-2 pr-4 text-white" : "py-2 pr-4"}>
                      {column.format ? column.format(row[column.key], row) : textCell(row[column.key])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="rounded-md border border-line bg-white/5 px-4 py-5 text-sm text-slate-400">
          {emptyMessage}
        </div>
      )}
    </Card>
  );
}

const CLASSIFICATION_COLUMNS: TableColumn[] = [
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "accuracy", label: "Accuracy", format: metricCell },
  { key: "precision", label: "Precision", format: metricCell },
  { key: "recall", label: "Recall", format: metricCell },
  { key: "f1", label: "F1", format: metricCell },
  { key: "auroc", label: "AUROC", format: metricCell },
  { key: "tn", label: "TN", format: countCell },
  { key: "fp", label: "FP", format: countCell },
  { key: "fn", label: "FN", format: countCell },
  { key: "tp", label: "TP", format: countCell },
  { key: "parameter_count", label: "Parameters", format: countCell },
  { key: "model_size_bytes", label: "Model size", format: sizeCell }
];

const LIMITED_COLUMNS: TableColumn[] = [
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "real_fraction", label: "Real fraction", format: (value) => displayMetric(value, 2) },
  { key: "training_mode", label: "Mode", format: modeCell },
  { key: "synthetic_ratio", label: "Synthetic ratio", format: (value) => displayMetric(value, 2) },
  { key: "n_train", label: "Train windows", format: countCell },
  { key: "accuracy", label: "Accuracy", format: metricCell },
  { key: "precision", label: "Precision", format: metricCell },
  { key: "recall", label: "Recall", format: metricCell },
  { key: "f1", label: "F1", format: metricCell },
  { key: "auroc", label: "AUROC", format: metricCell }
];

const VAE_COLUMNS: TableColumn[] = [
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "synthetic_method", label: "Method", format: (value) => displayMethod(value) },
  { key: "synthetic_ratio", label: "Synthetic ratio", format: (value) => displayMetric(value, 2) },
  { key: "accuracy", label: "Accuracy", format: metricCell },
  { key: "precision", label: "Precision", format: metricCell },
  { key: "recall", label: "Recall", format: metricCell },
  { key: "f1", label: "F1", format: metricCell },
  { key: "auroc", label: "AUROC", format: metricCell },
  { key: "tn", label: "TN", format: countCell },
  { key: "fp", label: "FP", format: countCell },
  { key: "fn", label: "FN", format: countCell },
  { key: "tp", label: "TP", format: countCell }
];

const RESOURCE_COLUMNS: TableColumn[] = [
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "parameter_count", label: "Parameters", format: countCell },
  { key: "params", label: "Params", format: countCell },
  { key: "model_size_bytes", label: "Model size", format: sizeCell },
  { key: "latency_ms", label: "Latency ms/window", format: metricCell },
  { key: "latency_ms_per_window", label: "Latency ms/window", format: metricCell },
  { key: "peak_memory_bytes", label: "Peak memory", format: sizeCell },
  { key: "device", label: "Device" },
  { key: "repeats", label: "Repeats", format: countCell },
  { key: "f1", label: "F1", format: metricCell }
];

const SYNTHETIC_COLUMNS: TableColumn[] = [
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "synthetic_ratio", label: "Synthetic ratio", format: (value) => displayMetric(value, 2) },
  { key: "n_train", label: "Train windows", format: countCell },
  { key: "accuracy", label: "Accuracy", format: metricCell },
  { key: "precision", label: "Precision", format: metricCell },
  { key: "recall", label: "Recall", format: metricCell },
  { key: "f1", label: "F1", format: metricCell },
  { key: "auroc", label: "AUROC", format: metricCell }
];

const ABLATION_COLUMNS: TableColumn[] = [
  { key: "augmentation_method", label: "Augmentation" },
  { key: "model", label: "Model", format: (value) => displayModel(value) },
  { key: "real_fraction", label: "Real fraction", format: (value) => displayMetric(value, 2) },
  { key: "synthetic_ratio", label: "Synthetic ratio", format: (value) => displayMetric(value, 2) },
  { key: "accuracy", label: "Accuracy", format: metricCell },
  { key: "precision", label: "Precision", format: metricCell },
  { key: "recall", label: "Recall", format: metricCell },
  { key: "f1", label: "F1", format: metricCell },
  { key: "auroc", label: "AUROC", format: metricCell }
];

function preferredResult(experiments: ExperimentSummary[]) {
  const byName = (name: string) => experiments.find((experiment) => experiment.name === name);
  return byName(LIMITED_DATA_RESULT_NAME)
    ?? byName("wesad")
    ?? experiments.find((experiment) => experiment.status === "complete" || experiment.f1 !== null)
    ?? experiments[0];
}

export function ResultsPage() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: api.experiments });
  const [selectedId, setSelectedId] = useState("");
  const experimentOptions = experiments.data ?? [];
  const selectedExperiment = experimentOptions.find((experiment) => experiment.id === selectedId);
  const activeExperiment = selectedExperiment ?? preferredResult(experimentOptions);
  const activeId = activeExperiment?.id;
  const results = useQuery({ queryKey: ["results", activeId], queryFn: () => api.results(activeId as string), enabled: Boolean(activeId) });
  const limitedExperiment = experimentOptions.find((experiment) => experiment.name === LIMITED_DATA_RESULT_NAME);
  const activeLimitedRows = results.data?.tables.limited_data ?? [];
  const shouldLoadCanonicalLimited = Boolean(
    limitedExperiment?.id && limitedExperiment.id !== activeId && activeLimitedRows.length === 0
  );
  const canonicalLimitedResults = useQuery({
    queryKey: ["results", limitedExperiment?.id, "canonical-limited-data"],
    queryFn: () => api.results(limitedExperiment?.id as string),
    enabled: shouldLoadCanonicalLimited
  });
  const tables = results.data?.tables;
  const syntheticAugRows = tables?.synthetic_aug ?? [];
  const vaeRows = tables?.vae_aug ?? [];
  const ablationRows = tables?.augmentation_ablation ?? [];
  const resourceRows = [
    ...(tables?.resource ?? []),
    ...(tables?.resource_tcn ?? []),
    ...(tables?.edge_benchmark ?? [])
  ];
  const syntheticRows = syntheticAugRows;
  const canonicalLimitedRows = canonicalLimitedResults.data?.tables.limited_data ?? [];
  const limitedRows = activeLimitedRows.length ? activeLimitedRows : canonicalLimitedRows;
  const limitedDataRows = limitedChartRows(limitedRows);
  const limitedYKeys = LIMITED_SERIES.map((series) => series.key).filter((key) =>
    limitedDataRows.some((row) => typeof row[key] === "number")
  );
  const baselineRows = tables?.baseline ?? [];
  const resultName = results.data?.experiment.name ?? "";
  const isLimitedResult = resultName === LIMITED_DATA_RESULT_NAME;
  const isVaeResult = results.data?.experiment.name === VAE_RESULT_NAME || vaeRows.length > 0;
  const tcnRows = baselineRows.filter((row) => String(row.model ?? "") === "compact_tcn");
  const isTcnResult = results.data?.experiment.name === TCN_RESULT_NAME || tcnRows.length > 0;
  const isAblationResult = resultName === ABLATION_RESULT_NAME || ablationRows.length > 0;
  const isBaselineResult = resultName === BASELINE_RESULT_NAME || (
    baselineRows.length > 0 && !isVaeResult && !isTcnResult && !isLimitedResult
  );
  const isResourceResult = resourceRows.length > 0 && !isTcnResult && !isBaselineResult && !isLimitedResult && !isVaeResult;
  const isSyntheticResult = syntheticRows.length > 0 && !isBaselineResult && !isLimitedResult && !isVaeResult && !isTcnResult;
  const vaeDataRows = vaeChartRows(vaeRows);
  const vaeYKeys = VAE_SERIES.map((series) => series.key).filter((key) =>
    vaeDataRows.some((row) => typeof row[key] === "number")
  );
  const canShowResults = !experiments.isLoading && !experiments.isError && experimentOptions.length > 0;
  const hasSupportedContent = isLimitedResult || isVaeResult || isTcnResult || isBaselineResult || isAblationResult || isResourceResult || isSyntheticResult;
  const limitedEmptyMessage = shouldLoadCanonicalLimited && canonicalLimitedResults.isLoading
    ? "Loading limited-data metrics from wesad_limited_both..."
    : "Limited-data metrics were not found for this result. Select wesad_limited_both to view F1 vs real-data fraction.";

  return (
    <>
      <PageHeader eyebrow="Analyze" title="Results" description="Interactive charts replace the static Streamlit/matplotlib view while reading the same saved CSV outputs." />
      {experiments.isLoading ? (
        <EmptyState title="Loading result folders" description="Reading saved result directories from the local backend." />
      ) : experiments.isError ? (
        <EmptyState title="Could not load result folders" description="Start the FastAPI backend and refresh this page to populate result selections." />
      ) : !experimentOptions.length ? (
        <EmptyState title="No result folders found" description="Run an experiment or restore saved result artifacts before opening the Results view." />
      ) : (
        <div className="mb-6 max-w-lg">
          <label className="space-y-2 text-sm text-slate-400">
            <span>Result folder</span>
            <Select value={activeId ?? ""} onChange={(event) => setSelectedId(event.target.value)}>
              {experimentOptions.map((experiment) => (
                <option key={experiment.id} value={experiment.id}>
                  {resultOptionLabel(experiment, experiment.status === "empty" ? "- no supported metric tables" : undefined)}
                </option>
              ))}
            </Select>
          </label>
        </div>
      )}
      {canShowResults && results.isLoading ? (
        <EmptyState title="Loading result metrics" description="Reading CSV-backed metrics for the selected result folder." />
      ) : canShowResults && results.isError ? (
        <EmptyState title="Could not load result metrics" description="The selected result folder could not be read by the backend." />
      ) : canShowResults && results.data ? (
        !hasSupportedContent ? (
          <EmptyState
            title="No supported metric table for this result"
            description="This result folder appears to contain reports or unsupported files only. Select a WESAD baseline, limited-data, VAE, TCN, synthetic, ablation, or resource result to view charts and tables."
          />
        ) : (
          <div className="grid gap-6">
            {isLimitedResult ? (
              <>
                <ChartCard
                  title="F1 vs real-data fraction"
                  subtitle="Limited-data experiment using real-only and real+synthetic training subsets."
                  data={limitedDataRows}
                  xKey="real_fraction"
                  yKeys={limitedYKeys}
                  labels={limitedLabels}
                  downloadRows={limitedRows}
                  downloadFilename={`${results.data.experiment.name}_limited_data_metrics.csv`}
                  emptyMessage={limitedEmptyMessage}
                />
                <CompactTable
                  title="Limited-data metrics"
                  subtitle="Loaded from limited_data_metrics.csv."
                  rows={limitedRows}
                  columns={LIMITED_COLUMNS}
                  emptyMessage="Limited-data metrics were not found for this result."
                />
              </>
            ) : null}

            {isVaeResult ? (
              <>
                <div className="grid gap-6 xl:grid-cols-2">
                  <ChartCard
                    title="F1 vs VAE synthetic ratio"
                    subtitle="Exploratory fixed-split VAE augmentation using real-only references and VAE ratios."
                    data={vaeDataRows}
                    xKey="synthetic_ratio"
                    yKeys={vaeYKeys}
                    labels={vaeLabels}
                    downloadRows={vaeRows}
                    downloadFilename={`${results.data.experiment.name}_vae_aug_metrics.csv`}
                    emptyMessage="VAE metrics were not found. Run the VAE experiment to generate results/wesad_vae/tables/vae_aug_metrics.csv."
                  />
                  <Card>
                    <p className="font-medium text-white">VAE baseline context</p>
                    <p className="mt-3 text-sm leading-6 text-slate-400">
                      Compact class-wise Conv1D VAE augmentation over 6 channels x 120 timesteps. One VAE is trained for
                      non-stress windows and one for stress windows using the training split only.
                    </p>
                    <div className="mt-4 flex flex-wrap gap-2 text-xs">
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">latent_dim 16</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">beta 0.05</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">20 VAE epochs</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">ratios 0.25, 0.5, 1.0</span>
                    </div>
                    <div className="mt-5 rounded-md border border-amber-300/20 bg-amber-300/10 px-3 py-2 text-xs leading-5 text-amber-100">
                      Exploratory fixed-split result; subject-split robustness has not yet been evaluated. Generated
                      examples remain lower-variance in some channels.
                    </div>
                  </Card>
                </div>
                <CompactTable
                  title="VAE metrics"
                  subtitle="Loaded from vae_aug_metrics.csv."
                  rows={vaeRows}
                  columns={VAE_COLUMNS}
                  emptyMessage="VAE metrics were not found for this result."
                />
              </>
            ) : null}

            {isTcnResult ? (
              <>
                <div className="grid gap-6 xl:grid-cols-2">
                  <Card>
                    <p className="font-medium text-white">Compact TCN context</p>
                    <p className="mt-3 text-sm leading-6 text-slate-400">
                      Optional edge-oriented classifier baseline using temporal/dilated 1D convolutions over WESAD
                      windows. It is a deployed classifier candidate only when local TCN artifacts exist, and it does not
                      replace the established RF/CNN baselines.
                    </p>
                    <div className="mt-4 flex flex-wrap gap-2 text-xs">
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">F1 0.9556</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">AUROC 0.9885</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">6,378 parameters</span>
                      <span className="rounded-full border border-line bg-white/5 px-3 py-1 text-slate-300">39.93 KB</span>
                    </div>
                    <div className="mt-5 rounded-md border border-amber-300/20 bg-amber-300/10 px-3 py-2 text-xs leading-5 text-amber-100">
                      Fixed-split result only; latency and size are local CPU/laptop edge-proxy measurements, and
                      subject-split robustness has not yet been evaluated.
                    </div>
                  </Card>
                  <Card>
                    <p className="font-medium text-white">Fixed-split comparison</p>
                    <div className="mt-4 grid gap-3 text-sm">
                      <div className="rounded-md border border-line bg-white/5 px-3 py-2 text-slate-300">Random Forest baseline F1: 0.9236</div>
                      <div className="rounded-md border border-line bg-white/5 px-3 py-2 text-slate-300">Compact CNN baseline F1: 0.9039</div>
                      <div className="rounded-md border border-line bg-white/5 px-3 py-2 text-slate-300">VAE-augmented CNN best F1: 0.9630</div>
                      <div className="rounded-md border border-teal-300/25 bg-teal-300/10 px-3 py-2 text-teal-100">Compact TCN fixed-split F1: 0.9556</div>
                    </div>
                  </Card>
                </div>
                <CompactTable
                  title="Compact TCN metrics"
                  subtitle="Loaded from baseline_metrics.csv."
                  rows={tcnRows}
                  columns={CLASSIFICATION_COLUMNS}
                  emptyMessage="TCN metrics were not found. Run the optional TCN baseline to generate baseline_metrics.csv."
                />
                <CompactTable
                  title="Compact TCN resource metrics"
                  subtitle="Loaded from resource_metrics_tcn.csv when available."
                  rows={resourceRows.filter((row) => String(row.model ?? "") === "compact_tcn")}
                  columns={RESOURCE_COLUMNS}
                  emptyMessage="TCN resource metrics were not found for this result."
                />
              </>
            ) : null}

            {isBaselineResult ? (
              <>
                <CompactTable
                  title="Baseline metrics"
                  subtitle="Loaded from baseline_metrics.csv."
                  rows={baselineRows}
                  columns={CLASSIFICATION_COLUMNS}
                  emptyMessage="Baseline metrics were not found for this result."
                />
                {baselineRows.length ? (
                  <div className="grid gap-6 lg:grid-cols-2">
                    {baselineRows.map((row, index) => (
                      <Card key={`${row.model}-${index}`}>
                        <p className="mb-4 font-medium text-white">{displayModel(row.model)} confusion matrix</p>
                        <div className="grid grid-cols-2 gap-3 text-center">
                          {["tn", "fp", "fn", "tp"].map((key) => (
                            <div key={key} className="rounded-lg border border-line bg-white/5 p-6">
                              <p className="text-xs uppercase text-slate-500">{key}</p>
                              <p className="mt-2 text-3xl font-semibold text-white">{String(row[key] ?? "n/a")}</p>
                            </div>
                          ))}
                        </div>
                      </Card>
                    ))}
                  </div>
                ) : null}
                {resourceRows.length ? (
                  <CompactTable
                    title="Resource metrics"
                    subtitle="Loaded from local CPU/laptop edge-proxy resource tables."
                    rows={resourceRows}
                    columns={RESOURCE_COLUMNS}
                    emptyMessage="Resource metrics were not found for this result."
                  />
                ) : null}
              </>
            ) : null}

            {isSyntheticResult ? (
              <>
                <ChartCard
                  title="F1 vs synthetic ratio"
                  subtitle="Synthetic augmentation sweep for metric-bearing result folders."
                  data={syntheticRows}
                  xKey="synthetic_ratio"
                  yKeys={["f1", "accuracy", "precision", "recall"]}
                  downloadRows={syntheticRows}
                  downloadFilename={`${results.data.experiment.name}_synthetic_aug_metrics.csv`}
                  emptyMessage="Synthetic augmentation metrics were not found for this result."
                />
                <CompactTable
                  title="Synthetic augmentation metrics"
                  subtitle="Loaded from synthetic_aug_metrics.csv."
                  rows={syntheticRows}
                  columns={SYNTHETIC_COLUMNS}
                  emptyMessage="Synthetic augmentation metrics were not found for this result."
                />
              </>
            ) : null}

            {isAblationResult ? (
              <CompactTable
                title="Augmentation ablation metrics"
                subtitle="Loaded from augmentation_ablation_metrics.csv."
                rows={ablationRows}
                columns={ABLATION_COLUMNS}
                emptyMessage="Augmentation ablation metrics were not found for this result."
              />
            ) : null}

            {isResourceResult ? (
              <CompactTable
                title="Resource metrics"
                subtitle="Loaded from local CPU/laptop edge-proxy resource tables."
                rows={resourceRows}
                columns={RESOURCE_COLUMNS}
                emptyMessage="Resource metrics were not found for this result."
              />
            ) : null}
          </div>
        )
      ) : canShowResults ? (
        <EmptyState title="No results selected" description="Run an experiment or choose a result directory to visualize metrics." />
      ) : null}
    </>
  );
}
