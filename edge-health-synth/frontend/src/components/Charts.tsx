import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { Card } from "./Ui";

const COLORS = ["#2dd4bf", "#818cf8", "#f472b6", "#facc15", "#38bdf8", "#fb7185"];
const DEFAULT_LABELS: Record<string, string> = {
  f1: "F1",
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall"
};

type LegendPayload = Array<{ value?: string | number; color?: string }>;
type ChartRow = Record<string, string | number | null>;

function ChartLegend({ payload }: { payload?: LegendPayload }) {
  if (!payload?.length) return null;

  return (
    <div className="mt-2 flex flex-wrap items-center justify-center gap-x-8 gap-y-2 text-xs text-slate-300">
      {payload.map((entry, index) => (
        <span key={`${entry.value ?? "metric"}-${index}`} className="inline-flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: entry.color ?? "#94a3b8" }} />
          <span>{entry.value}{index < payload.length - 1 ? " " : ""}</span>
        </span>
      ))}
    </div>
  );
}

function csvValue(value: string | number | null | undefined) {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadCsv(rows: ChartRow[], filename: string) {
  if (!rows.length) return;
  const columns = Array.from(new Set(rows.flatMap((row) => Object.keys(row))));
  const csv = [
    columns.join(","),
    ...rows.map((row) => columns.map((column) => csvValue(row[column])).join(","))
  ].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function ChartCard({
  title,
  subtitle,
  data,
  xKey,
  yKeys,
  labels,
  downloadRows,
  downloadFilename = "chart_metrics.csv",
  emptyMessage = "No chart data is available for this result."
}: {
  title: string;
  subtitle?: string;
  data: ChartRow[];
  xKey: string;
  yKeys: string[];
  labels?: Record<string, string>;
  downloadRows?: ChartRow[];
  downloadFilename?: string;
  emptyMessage?: string;
}) {
  const rowsToDownload = downloadRows ?? data;
  const hasChartData = data.length > 0 && yKeys.length > 0;

  return (
    <Card className="h-96">
      <div className="mb-4 flex items-center justify-between">
        <div>
          <p className="font-medium text-white">{title}</p>
          {subtitle ? <p className="mt-1 text-xs text-slate-500">{subtitle}</p> : null}
        </div>
        <button
          type="button"
          className="rounded-md border border-line px-3 py-1 text-xs text-slate-300 transition hover:bg-white/5 disabled:cursor-not-allowed disabled:opacity-50"
          title="Download metrics"
          disabled={!rowsToDownload.length}
          onClick={() => downloadCsv(rowsToDownload, downloadFilename)}
        >
          Download metrics
        </button>
      </div>
      {!hasChartData ? (
        <div className="flex h-[calc(100%-3.5rem)] items-center justify-center rounded-md border border-line bg-white/5 px-6 text-center text-sm leading-6 text-slate-400">
          {emptyMessage}
        </div>
      ) : (
      <ResponsiveContainer width="100%" height="86%">
        <LineChart data={data}>
          <CartesianGrid stroke="rgba(148, 163, 184, 0.16)" />
          <XAxis dataKey={xKey} stroke="#94a3b8" tick={{ fontSize: 12 }} />
          <YAxis stroke="#94a3b8" tick={{ fontSize: 12 }} />
          <Tooltip
            contentStyle={{
              background: "#0f172a",
              border: "1px solid rgba(148, 163, 184, 0.2)",
              borderRadius: 8,
              color: "#e5edf7"
            }}
          />
          <Legend
            verticalAlign="bottom"
            height={34}
            content={({ payload }) => <ChartLegend payload={payload as LegendPayload} />}
          />
          {yKeys.map((key, index) => (
            <Line
              key={key}
              type="monotone"
              dataKey={key}
              name={labels?.[key] ?? DEFAULT_LABELS[key] ?? key}
              stroke={COLORS[index % COLORS.length]}
              strokeWidth={2}
              dot={{ r: 3 }}
              activeDot={{ r: 5 }}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
      )}
    </Card>
  );
}
