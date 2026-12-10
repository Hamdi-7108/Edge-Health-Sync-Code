import { useQuery } from "@tanstack/react-query";
import { ExperimentCard } from "../components/ExperimentCard";
import { EmptyState, LoadingSkeleton, PageHeader } from "../components/Ui";
import { api } from "../lib/api";

export function ExperimentHistoryPage() {
  const history = useQuery({ queryKey: ["history"], queryFn: api.history });
  return (
    <>
      <PageHeader eyebrow="Timeline" title="Experiment History" description="Every result directory appears as a reusable experiment card with metrics and actions." />
      {history.isLoading ? <LoadingSkeleton rows={5} /> : history.data?.length ? (
        <div className="grid gap-4 lg:grid-cols-2">
          {history.data.map((experiment) => <ExperimentCard key={experiment.id} experiment={experiment} />)}
        </div>
      ) : <EmptyState title="No history yet" description="Run experiments to build a searchable record of datasets, models, metrics, and artifacts." />}
    </>
  );
}
