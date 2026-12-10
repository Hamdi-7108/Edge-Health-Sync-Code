import { Database, Trash2 } from "lucide-react";
import type { DatasetSummary } from "../lib/types";
import { Button, Card, StatBadge } from "./Ui";

export function DatasetCard({
  dataset,
  onDelete,
  onOpen
}: {
  dataset: DatasetSummary;
  onDelete?: () => void;
  onOpen?: () => void;
}) {
  return (
    <Card className="transition hover:border-teal-300/40">
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-teal-300/15 text-teal-300">
            <Database size={20} />
          </div>
          <div>
            <p className="font-medium text-white">{dataset.name}</p>
            <p className="mt-1 text-xs text-slate-500">{dataset.path}</p>
          </div>
        </div>
        {onDelete ? (
          <Button variant="ghost" className="h-9 px-3" onClick={onDelete}>
            <Trash2 size={15} />
          </Button>
        ) : null}
      </div>
      <div className="mt-5 grid grid-cols-2 gap-3 text-sm">
        <div>
          <p className="text-slate-500">Samples</p>
          <p className="font-medium text-slate-100">{dataset.samples.toLocaleString()}</p>
        </div>
        <div>
          <p className="text-slate-500">Window</p>
          <p className="font-medium text-slate-100">{dataset.window_size} steps</p>
        </div>
        <div>
          <p className="text-slate-500">Classes</p>
          <p className="font-medium text-slate-100">{Object.keys(dataset.classes).join(", ")}</p>
        </div>
        <div>
          <p className="text-slate-500">Channels</p>
          <p className="font-medium text-slate-100">{dataset.channels.length}</p>
        </div>
      </div>
      <div className="mt-4 flex flex-wrap gap-2">
        {dataset.channels.slice(0, 6).map((channel) => (
          <StatBadge key={channel}>{channel}</StatBadge>
        ))}
      </div>
      {onOpen ? (
        <Button variant="ghost" className="mt-5 w-full" onClick={onOpen}>
          Preview dataset
        </Button>
      ) : null}
    </Card>
  );
}
