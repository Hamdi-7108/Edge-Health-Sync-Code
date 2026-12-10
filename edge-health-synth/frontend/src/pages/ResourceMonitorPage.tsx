import { useQuery } from "@tanstack/react-query";
import { Cpu, HardDrive, Timer } from "lucide-react";
import { Card, MetricCard, PageHeader } from "../components/Ui";
import { api } from "../lib/api";
import { formatNumber } from "../lib/utils";

export function ResourceMonitorPage() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: api.experiments });
  const active = experiments.data?.[0]?.id;
  const results = useQuery({ queryKey: ["resource-results", active], queryFn: () => api.results(active as string), enabled: Boolean(active) });
  const resource = results.data?.tables.resource?.[0];

  return (
    <>
      <PageHeader eyebrow="Edge" title="Resource Monitor" description="Resource metrics are read from existing evaluation outputs, with live hardware telemetry ready to plug into the WebSocket stream." />
      <div className="grid gap-4 md:grid-cols-4">
        <MetricCard label="CPU" value={String(resource?.device ?? "cpu")} detail="Inference device" icon={<Cpu size={18} />} />
        <MetricCard label="RAM peak" value={`${formatNumber(Number(resource?.peak_memory_bytes ?? 0) / 1024 / 1024, 3)} MB`} icon={<HardDrive size={18} />} />
        <MetricCard label="Latency" value={`${formatNumber(Number(resource?.latency_ms ?? 0), 3)} ms`} icon={<Timer size={18} />} />
        <MetricCard label="GPU" value="n/a" detail="Shown when available" />
      </div>
      <Card className="mt-6">
        <p className="font-medium text-white">Resource table</p>
        <pre className="mt-4 overflow-auto rounded-md border border-line bg-slate-950/70 p-4 text-xs text-slate-300">
          {JSON.stringify(resource ?? {}, null, 2)}
        </pre>
      </Card>
    </>
  );
}
