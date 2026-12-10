import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, EmptyState, Input, PageHeader, Select, StatBadge } from "../components/Ui";
import { api } from "../lib/api";
import { resultDisplayName, resultOptionLabel } from "../lib/labels";
import { chartRows } from "../lib/utils";

function labelText(label: number | null) {
  if (label === 0) return "non-stress (0)";
  if (label === 1) return "stress (1)";
  return "n/a";
}

export function SyntheticViewerPage() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: api.experiments });
  const [experimentId, setExperimentId] = useState("");
  const [index, setIndex] = useState(0);
  const [channel, setChannel] = useState("EDA");
  const experimentOptions = experiments.data ?? [];
  const sampleExperiments = experimentOptions.filter((experiment) => experiment.has_synthetic_samples);
  const preferredSampleExperiment =
    sampleExperiments.find((experiment) => experiment.name === "wesad_vae")
    ?? sampleExperiments.find((experiment) => experiment.name === "wesad")
    ?? sampleExperiments[0];
  const defaultExperiment = preferredSampleExperiment ?? experimentOptions[0];
  const selectedExperiment = experimentOptions.find((experiment) => experiment.id === experimentId);
  const activeExperiment = selectedExperiment ?? defaultExperiment;
  const activeId = activeExperiment?.id;
  const hasSamples = Boolean(activeExperiment?.has_synthetic_samples);
  const activeExperimentName = activeExperiment?.name ?? "";
  const preferredSampleResult = preferredSampleExperiment ? resultOptionLabel(preferredSampleExperiment) : undefined;
  const sample = useQuery({
    queryKey: ["synthetic", activeId, index],
    queryFn: () => api.synthetic(activeId as string, index),
    enabled: Boolean(activeId && hasSamples)
  });
  const selectedChannel = sample.data?.channels.includes(channel) ? channel : sample.data?.channels[0];
  const rows = sample.data && selectedChannel
    ? chartRows(sample.data.time, {
        real: sample.data.real?.[selectedChannel] ?? [],
        synthetic: sample.data.synthetic[selectedChannel] ?? []
      })
    : [];
  const canShowControls = !experiments.isLoading && !experiments.isError && experimentOptions.length > 0;
  const sampleMethod = sample.data?.augmentation_method?.toLowerCase() ?? "";
  const isVaeSample = activeExperimentName === "wesad_vae" || sampleMethod === "vae";
  const emptyTitle = sampleExperiments.length ? "No synthetic samples in this result" : "No saved synthetic sample overlays found";
  const emptyDescription = sampleExperiments.length
    ? `This result folder does not contain saved synthetic sample overlays. Select ${preferredSampleResult} or rerun synthetic augmentation with saved examples.`
    : "No saved synthetic sample overlays found. Run synthetic augmentation with --save_synthetic_examples to generate them.";

  return (
    <>
      <PageHeader eyebrow="Inspect" title="Synthetic Sample Viewer" description="Compare generated windows with their real source windows using interactive channel-level overlays." />
      {experiments.isLoading ? (
        <EmptyState title="Loading result folders" description="Reading saved result directories from the local backend." />
      ) : experiments.isError ? (
        <EmptyState title="Could not load result folders" description="Start the FastAPI backend and refresh this page to populate synthetic sample selections." />
      ) : !experimentOptions.length ? (
        <EmptyState title="No result folders found" description="Run an experiment or restore saved result artifacts before opening the Synthetic Sample Viewer." />
      ) : null}
      {canShowControls ? (
        <div className="mb-6 grid gap-3 md:grid-cols-3">
          <label className="space-y-2 text-sm text-slate-400">
            <span>Result folder</span>
            <Select
              value={activeId ?? ""}
              onChange={(event) => {
                setExperimentId(event.target.value);
                setIndex(0);
              }}
            >
              {experimentOptions.map((experiment) => (
                <option key={experiment.id} value={experiment.id}>
                  {resultOptionLabel(experiment, experiment.has_synthetic_samples ? undefined : "- no saved samples")}
                </option>
              ))}
            </Select>
          </label>
          {hasSamples ? (
            <>
              <label className="space-y-2 text-sm text-slate-400">
                <span>Sample index</span>
                <Input
                  type="number"
                  value={index}
                  min={0}
                  max={sample.data ? sample.data.count - 1 : undefined}
                  disabled={!sample.data}
                  onChange={(event) => setIndex(Number(event.target.value))}
                />
              </label>
              <label className="space-y-2 text-sm text-slate-400">
                <span>Channel</span>
                <Select value={selectedChannel ?? ""} disabled={!sample.data} onChange={(event) => setChannel(event.target.value)}>
                  {sample.data?.channels.length
                    ? sample.data.channels.map((item) => <option key={item} value={item}>{item}</option>)
                    : <option value="">Loading channels</option>}
                </Select>
              </label>
            </>
          ) : null}
        </div>
      ) : null}
      {canShowControls && sample.isLoading ? (
        <EmptyState title="Loading synthetic sample" description="Loading the saved overlay artifact for the selected result folder." />
      ) : canShowControls && sample.isError ? (
        <EmptyState title="Could not load synthetic sample" description="The selected result advertises saved examples, but the overlay artifact could not be loaded." />
      ) : canShowControls && sample.data ? (
        <div className="grid gap-6 lg:grid-cols-[1fr_0.35fr]">
          <Card className="h-[32rem]">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="font-medium text-white">{selectedChannel} overlay</p>
                <p className="mt-1 text-xs text-slate-500">
                  Real reference window vs {isVaeSample ? "VAE synthetic" : "lightweight synthetic"} window
                </p>
              </div>
              <StatBadge>{activeExperiment ? resultDisplayName(activeExperiment.name) : "Selected result"}</StatBadge>
            </div>
            <div className="h-[calc(100%-4rem)]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rows}>
                  <CartesianGrid stroke="rgba(148, 163, 184, 0.16)" />
                  <XAxis dataKey="time" stroke="#94a3b8" tick={{ fontSize: 12 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} />
                  <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid rgba(148,163,184,.2)", borderRadius: 8, color: "#e5edf7" }} />
                  <Legend />
                  <Line name="Real signal" type="monotone" dataKey="real" stroke="#818cf8" dot={false} strokeWidth={2} />
                  <Line name={isVaeSample ? "VAE synthetic signal" : "Synthetic signal"} type="monotone" dataKey="synthetic" stroke="#2dd4bf" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
          <Card>
            <p className="font-medium text-white">Sample metadata</p>
            <div className="mt-4 space-y-3 text-sm text-slate-300">
              <StatBadge>{sample.data.index + 1} / {sample.data.count}</StatBadge>
              <p>Channel: {selectedChannel ?? "n/a"}</p>
              <p>WESAD class: {labelText(sample.data.label)}</p>
              <p>Method: {isVaeSample ? "VAE" : sample.data.augmentation_method ?? "n/a"}</p>
              <p>Ratio: {sample.data.synthetic_ratio ?? "n/a"}</p>
              <p>Source window: {sample.data.source_window_index ?? "n/a"}</p>
            </div>
            {isVaeSample ? (
              <div className="mt-5 rounded-md border border-amber-300/20 bg-amber-300/10 px-3 py-2 text-xs leading-5 text-amber-100">
                Exploratory fixed-split VAE sample; saved examples remain lower-variance in some channels.
              </div>
            ) : null}
          </Card>
        </div>
      ) : canShowControls ? <EmptyState title={emptyTitle} description={emptyDescription} /> : null}
    </>
  );
}
