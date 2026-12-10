import { useQueries, useQuery } from "@tanstack/react-query";
import { ChartCard } from "../components/Charts";
import { Card, EmptyState, PageHeader } from "../components/Ui";
import { api } from "../lib/api";
import { metricPercent } from "../lib/utils";

const NOT_AVAILABLE = "Not available";

function bestMetric(rows: Array<Record<string, string | number | null>> | undefined, key: string) {
  const best = (rows ?? []).reduce<Record<string, string | number | null> | null>((current, row) => {
    const currentF1 = Number(current?.f1 ?? -1);
    const nextF1 = Number(row.f1 ?? -1);
    return nextF1 > currentF1 ? row : current;
  }, null);
  return best?.[key] ?? null;
}

function resourceMetric(rows: Array<Record<string, string | number | null>> | undefined, key: string) {
  return rows?.[0]?.[key] ?? null;
}

function displayValue(value: string | number | null | undefined, suffix = "") {
  if (value === null || value === undefined || value === "") {
    return NOT_AVAILABLE;
  }
  if (typeof value === "number") {
    return `${value.toLocaleString(undefined, { maximumFractionDigits: 4 })}${suffix}`;
  }
  return `${value}${suffix}`;
}

export function ComparisonPage() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: api.experiments });
  const rows = experiments.data ?? [];
  const resultQueries = useQueries({
    queries: rows.map((row) => ({
      queryKey: ["comparison-results", row.id],
      queryFn: () => api.results(row.id),
      enabled: Boolean(row.id)
    }))
  });
  const resultsById = new Map(resultQueries.map((query, index) => [rows[index]?.id, query.data]));
  return (
    <>
      <PageHeader eyebrow="Compare" title="Model Comparison" description="Select and compare runs across model quality, latency, training cost, and memory once metrics are available." />
      {rows.length ? (
        <div className="grid gap-6">
          <ChartCard title="Experiment comparison" data={rows.map((row) => ({ name: row.name, f1: row.f1, accuracy: row.accuracy }))} xKey="name" yKeys={["f1", "accuracy"]} />
          <Card>
            <div className="overflow-auto">
              <table className="w-full min-w-[48rem] text-left text-sm">
                <thead className="text-slate-500">
                  <tr><th className="p-3">Experiment</th><th>Model</th><th>Accuracy</th><th>F1</th><th>Precision</th><th>Recall</th><th>Inference latency</th><th>Peak memory</th></tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    (() => {
                      const result = resultsById.get(row.id);
                      const metricsRows = [
                        ...(result?.tables.baseline ?? []),
                        ...(result?.tables.synthetic_aug ?? []),
                        ...(result?.tables.limited_data ?? [])
                      ];
                      const resourceRows = result?.tables.resource ?? [];
                      const accuracy = bestMetric(metricsRows, "accuracy");
                      const f1 = bestMetric(metricsRows, "f1");
                      return (
                        <tr key={row.id} className="border-t border-line">
                          <td className="p-3 text-white">{row.name}</td>
                          <td>{displayValue(bestMetric(metricsRows, "model") ?? row.model)}</td>
                          <td>{accuracy === null ? NOT_AVAILABLE : metricPercent(Number(accuracy))}</td>
                          <td>{f1 === null ? NOT_AVAILABLE : metricPercent(Number(f1))}</td>
                          <td>{displayValue(bestMetric(metricsRows, "precision"))}</td>
                          <td>{displayValue(bestMetric(metricsRows, "recall"))}</td>
                          <td>{displayValue(resourceMetric(resourceRows, "latency_ms"), " ms")}</td>
                          <td>{displayValue(resourceMetric(resourceRows, "peak_memory_bytes"), " bytes")}</td>
                        </tr>
                      );
                    })()
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      ) : <EmptyState title="No runs to compare" description="Comparison tables populate as experiment results are saved." />}
    </>
  );
}
