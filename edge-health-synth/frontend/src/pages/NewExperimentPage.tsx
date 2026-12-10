import { useMutation, useQuery } from "@tanstack/react-query";
import { Play } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import type { ExperimentCreate } from "../lib/types";
import { datasetOptionLabel } from "../lib/labels";
import { Button, Card, Input, PageHeader, Select, StatBadge } from "../components/Ui";

const defaults: ExperimentCreate = {
  name: "web-synthetic-run",
  dataset_path: "",
  experiment_type: "synthetic_aug",
  output_dir: "results/web",
  model: "both",
  ratios: [0, 0.25, 0.5],
  fractions: [0.25, 1],
  synthetic_ratio: 1,
  epochs: 1,
  batch_size: 64,
  rf_n_jobs: 1,
  save_synthetic_examples: true,
  num_synthetic_examples: 12
};

export function NewExperimentPage() {
  const [form, setForm] = useState<ExperimentCreate>(defaults);
  const navigate = useNavigate();
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: () => api.datasets(), retry: false });
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: () => api.experiments(), retry: false });
  const start = useMutation({
    mutationFn: api.createExperiment,
    onSuccess: (job) => navigate(`/training?job_id=${job.id}`)
  });
  const datasetOptions = datasets.data ?? [];
  const selectedDatasetExists = datasetOptions.some((dataset) => dataset.path === form.dataset_path);
  const selectedDataset = datasetOptions.find((dataset) => dataset.path === form.dataset_path);
  const datasetError = datasets.error instanceof Error ? datasets.error.message : "Could not load processed datasets.";
  const hasTcnCheckpoint = (experiments.data ?? []).some(
    (experiment) => experiment.name === "wesad_tcn" && experiment.has_tcn_checkpoint
  );
  const tcnResourceMissing = form.model === "tcn" && form.experiment_type === "resource_eval" && !experiments.isLoading && !hasTcnCheckpoint;
  const resourceModelUnsupported = form.experiment_type === "resource_eval" && form.model !== "cnn" && form.model !== "tcn";
  const startDisabled = start.isPending || !selectedDatasetExists || tcnResourceMissing || resourceModelUnsupported;

  useEffect(() => {
    if (datasetOptions.length && !selectedDatasetExists) {
      setForm((current) => ({ ...current, dataset_path: datasetOptions[0].path }));
    }
  }, [datasetOptions, selectedDatasetExists]);

  const update = <K extends keyof ExperimentCreate>(key: K, value: ExperimentCreate[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const updateModel = (model: ExperimentCreate["model"]) => {
    setForm((current) => ({
      ...current,
      model,
      experiment_type: model === "all" && current.experiment_type === "resource_eval" ? "baseline" : current.experiment_type,
      output_dir: model === "tcn" && current.experiment_type === "resource_eval" && current.output_dir === "results/web"
        ? "results/wesad_tcn"
        : current.output_dir
    }));
  };

  const updateExperimentType = (experimentType: ExperimentCreate["experiment_type"]) => {
    setForm((current) => ({
      ...current,
      experiment_type: experimentType,
      model: experimentType === "resource_eval" ? (current.model === "tcn" ? "tcn" : "cnn") : current.model,
      output_dir: experimentType === "resource_eval" && current.model === "tcn" && current.output_dir === "results/web"
        ? "results/wesad_tcn"
        : current.output_dir
    }));
  };

  return (
    <>
      <PageHeader eyebrow="Configure" title="New Experiment" description="A guided workflow for running the existing experiment scripts through a clean API." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <div className="mb-4 flex items-center justify-between"><h2 className="font-medium text-white">Dataset</h2><StatBadge>Required</StatBadge></div>
          <Select
            value={selectedDatasetExists ? form.dataset_path : ""}
            disabled={datasets.isLoading || datasets.isError || !datasetOptions.length}
            onChange={(event) => update("dataset_path", event.target.value)}
          >
            {datasets.isLoading ? (
              <option value="">Loading processed datasets</option>
            ) : datasets.isError ? (
              <option value="">Could not load processed datasets</option>
            ) : datasetOptions.length ? (
              datasetOptions.map((dataset) => <option key={dataset.id} value={dataset.path}>{datasetOptionLabel(dataset)}</option>)
            ) : (
              <option value="">No processed datasets found</option>
            )}
          </Select>
          {datasets.isError ? (
            <p className="mt-3 rounded-md border border-rose-400/30 bg-rose-500/10 px-3 py-2 text-sm leading-6 text-rose-100">
              {datasetError} Start or restart the FastAPI backend, then refresh this page.
            </p>
          ) : !datasets.isLoading && !datasetOptions.length ? (
            <p className="mt-3 rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm leading-6 text-amber-100">
              No processed dataset is available. Expected a processed `.npz` under `data/processed`, such as WESAD 4 Hz, 30 s, 50% overlap.
            </p>
          ) : selectedDataset ? (
            <p className="mt-3 text-xs leading-5 text-slate-400">
              {selectedDataset.samples.toLocaleString()} windows, {selectedDataset.channels.length} channels, target rate {selectedDataset.target_hz ?? "n/a"} Hz.
            </p>
          ) : null}
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Model</h2>
          <Select value={form.model} onChange={(event) => updateModel(event.target.value as ExperimentCreate["model"])}>
            <option value="both">CNN + Random Forest</option>
            <option value="cnn">CNN</option>
            <option value="rf">Random Forest</option>
            <option value="tcn">Compact TCN</option>
            <option value="all">All available models</option>
          </Select>
          <div className="mt-3 rounded-md border border-line bg-white/5 px-3 py-2 text-sm leading-6 text-slate-400">
            Current demo scope: Random Forest, Compact CNN, and optional Compact TCN. VAE is an augmentation strategy, not a classifier.
          </div>
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Augmentation</h2>
          <label className="text-sm text-slate-400">Synthetic ratios</label>
          <Input value={form.ratios.join(" ")} onChange={(event) => update("ratios", event.target.value.split(/\s+/).filter(Boolean).map(Number))} />
          <label className="mt-4 block text-sm text-slate-400">Synthetic examples</label>
          <Input type="number" value={form.num_synthetic_examples} onChange={(event) => update("num_synthetic_examples", Number(event.target.value))} />
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Training</h2>
          <div className="grid gap-3 md:grid-cols-2">
            <Input type="number" value={form.epochs} onChange={(event) => update("epochs", Number(event.target.value))} />
            <Input type="number" value={form.batch_size} onChange={(event) => update("batch_size", Number(event.target.value))} />
          </div>
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Evaluation</h2>
          <Select value={form.experiment_type} onChange={(event) => updateExperimentType(event.target.value as ExperimentCreate["experiment_type"])}>
            <option value="synthetic_aug">Synthetic augmentation</option>
            <option value="baseline">Baseline</option>
            <option value="limited_data">Limited data</option>
            <option value="resource_eval">Resource evaluation</option>
          </Select>
          {(form.model === "tcn" || form.model === "all") ? (
            <p className="mt-3 text-xs leading-5 text-amber-100">
              Compact TCN supports baseline and resource evaluation. Synthetic augmentation and limited-data TCN runs are experimental fixed-split runs; TCN subject-split robustness is not yet evaluated.
            </p>
          ) : null}
          {tcnResourceMissing ? (
            <p className="mt-3 rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm leading-6 text-amber-100">
              Run the Compact TCN baseline first to create `results/wesad_tcn/models/tcn.pt`.
            </p>
          ) : null}
          {resourceModelUnsupported ? (
            <p className="mt-3 rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm leading-6 text-amber-100">
              Resource evaluation runs one checkpoint at a time. Select CNN or Compact TCN.
            </p>
          ) : null}
        </Card>
        <Card>
          <h2 className="mb-4 font-medium text-white">Advanced settings</h2>
          <Input value={form.output_dir} onChange={(event) => update("output_dir", event.target.value)} />
          <label className="mt-4 block text-sm text-slate-400">RF jobs</label>
          <Input type="number" value={form.rf_n_jobs} onChange={(event) => update("rf_n_jobs", Number(event.target.value))} />
        </Card>
      </div>
      <div className="mt-6 flex justify-end">
        <Button onClick={() => start.mutate(form)} disabled={startDisabled}><Play size={16} />Start experiment</Button>
      </div>
      {start.isError ? (
        <p className="mt-3 rounded-md border border-rose-400/30 bg-rose-500/10 px-3 py-2 text-sm leading-6 text-rose-100">
          {start.error instanceof Error ? start.error.message : "Could not start the experiment."}
        </p>
      ) : null}
    </>
  );
}
