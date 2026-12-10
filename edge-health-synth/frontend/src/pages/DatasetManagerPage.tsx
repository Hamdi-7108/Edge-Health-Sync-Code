import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useState } from "react";
import { ChartCard } from "../components/Charts";
import { DatasetCard } from "../components/DatasetCard";
import { UploadZone } from "../components/UploadZone";
import { EmptyState, Input, LoadingSkeleton, PageHeader } from "../components/Ui";
import { api } from "../lib/api";

export function DatasetManagerPage() {
  const [search, setSearch] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const queryClient = useQueryClient();
  const datasets = useQuery({ queryKey: ["datasets", search], queryFn: () => api.datasets(search) });
  const preview = useQuery({
    queryKey: ["dataset-preview", selectedId],
    queryFn: () => api.datasetPreview(selectedId as string),
    enabled: Boolean(selectedId)
  });
  const upload = useMutation({
    mutationFn: api.uploadDataset,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["datasets"] })
  });
  const remove = useMutation({
    mutationFn: api.deleteDataset,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["datasets"] })
  });

  const previewRows = preview.data
    ? preview.data.time.map((time, index) => {
        const row: Record<string, number> = { time };
        for (const [channel, values] of Object.entries(preview.data.values).slice(0, 4)) {
          row[channel] = values[index];
        }
        return row;
      })
    : [];

  return (
    <>
      <PageHeader eyebrow="Data" title="Dataset Manager" description="Upload, inspect, filter, preview, and remove processed wearable datasets without leaving the web app." />
      <div className="grid gap-6 lg:grid-cols-[0.75fr_1.25fr]">
        <div className="space-y-4">
          <UploadZone onFile={(file) => upload.mutate(file)} />
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-3 text-slate-500" size={16} />
            <Input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search datasets" className="pl-9" />
          </div>
          {datasets.isLoading ? <LoadingSkeleton /> : datasets.data?.length ? (
            <div className="space-y-4">
              {datasets.data.map((dataset) => (
                <DatasetCard
                  key={dataset.id}
                  dataset={dataset}
                  onOpen={() => setSelectedId(dataset.id)}
                  onDelete={() => remove.mutate(dataset.id)}
                />
              ))}
            </div>
          ) : <EmptyState title="No datasets" description="Generate dummy data or upload a processed `.npz` file." />}
        </div>
        <div>
          {preview.data ? (
            <ChartCard title={`${preview.data.name} preview`} data={previewRows} xKey="time" yKeys={Object.keys(preview.data.values).slice(0, 4)} />
          ) : <EmptyState title="Select a dataset" description="Dataset preview charts appear here with channel-level signal traces." />}
        </div>
      </div>
    </>
  );
}
