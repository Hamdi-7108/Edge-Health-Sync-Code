import { useQuery } from "@tanstack/react-query";
import { Activity, BrainCircuit, FileText, FlaskConical, HardDrive, Microscope, Scale, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { Button, Card, MetricCard, PageHeader, StatBadge } from "../components/Ui";
import { api } from "../lib/api";

const workflow = [
  "Wearable Data",
  "Preprocessing Agent",
  "Augmentation Agent",
  "Training/Evaluation",
  "Resource Benchmarking",
  "Deployment Advisor",
  "Local Explanation"
];

// Fallback demo metrics mirror the paper-confirmed WESAD artifacts and keep the homepage stable
// even when the latest result folder is report-only rather than a standard metric table.
const demoMetrics = {
  fixedSplitF1: "RF 0.9236",
  ablationF1: "Mixup 0.9520",
  compactCnnSizeKb: "33.3 KB",
  sizeRatio: "~45x"
};

const artifactHighlights = [
  {
    name: "wesad_limited_both",
    title: "WESAD limited-data study",
    detail: "Real-only and real+synthetic training fractions."
  },
  {
    name: "wesad_ablation",
    title: "WESAD augmentation ablation",
    detail: "Mixup, jitter, scaling, permutation, and combined augmentation."
  },
  {
    name: "wesad_subject_splits",
    title: "WESAD subject-split robustness",
    detail: "Held-out-subject variability and repeated split diagnostics."
  },
  {
    name: "wesad_tcn",
    title: "WESAD TCN edge baseline",
    detail: "Optional fixed-split TCN classifier; F1 0.9556, 39.93 KB."
  },
  {
    name: "wesad_vae",
    title: "WESAD VAE generative baseline",
    detail: "Exploratory fixed-split VAE augmentation; best CNN F1 0.9630."
  }
];

const artifactGroups = [
  {
    title: "Core result artifacts",
    items: artifactHighlights.slice(0, 3)
  },
  {
    title: "Exploratory baselines",
    items: artifactHighlights.slice(3)
  }
];

export function DashboardPage() {
  const experiments = useQuery({ queryKey: ["experiments"], queryFn: api.experiments });
  const experimentNames = new Set((experiments.data ?? []).map((experiment) => experiment.name));

  return (
    <>
      <PageHeader
        eyebrow="Agent-assisted workflow"
        title="AI-enabled edge health system"
        description="Agent-assisted wearable stress-recognition, synthetic augmentation, resource benchmarking, and deployment recommendation."
        action={
          <div className="flex w-full flex-col gap-2 sm:w-auto sm:flex-row sm:flex-wrap">
            <Link to="/deployment"><Button className="w-full sm:w-auto"><BrainCircuit size={16} />Open Deployment Advisor</Button></Link>
            <Link to="/experiments/new"><Button variant="ghost" className="w-full sm:w-auto"><FlaskConical size={16} />New experiment</Button></Link>
          </div>
        }
      />

      <Card className="mb-6">
        <div className="grid gap-2 md:grid-cols-7">
          {workflow.map((item) => (
            <div key={item} className="relative flex min-h-14 items-center justify-center rounded-md border border-line bg-white/5 px-2.5 py-2 text-center text-xs text-slate-300">
              <span className="block font-medium text-slate-100">{item}</span>
            </div>
          ))}
        </div>
        <div className="mt-5 flex flex-wrap gap-2">
          <StatBadge>Local CPU/laptop edge-proxy metrics</StatBadge>
          <StatBadge>Local/template-based RAG explanation</StatBadge>
          <StatBadge>Non-clinical research prototype</StatBadge>
        </div>
      </Card>

      <div className="grid gap-4 md:grid-cols-4">
        <MetricCard label="Best fixed-split F1" value={demoMetrics.fixedSplitF1} detail="Random Forest baseline" icon={<Activity size={18} />} />
        <MetricCard label="Best ablation F1" value={demoMetrics.ablationF1} detail="Same-class mixup, CNN 50% real" icon={<Sparkles size={18} />} />
        <MetricCard label="Compact CNN size" value={demoMetrics.compactCnnSizeKb} detail="6,418 parameters" icon={<HardDrive size={18} />} />
        <MetricCard label="RF vs CNN size" value={demoMetrics.sizeRatio} detail="RF larger than CNN" icon={<Scale size={18} />} />
      </div>

      <Card className="mt-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <h2 className="font-medium text-white">Recent result artifacts</h2>
            <p className="mt-1 text-sm text-slate-400">Key paper-facing outputs are summarized here; detailed charts and tables live on the Results page.</p>
          </div>
          <Link to="/results"><Button variant="ghost"><FileText size={16} />View detailed results</Button></Link>
        </div>
        <div className="mt-5 grid gap-5 xl:grid-cols-[1.2fr_0.8fr]">
          {artifactGroups.map((group) => (
            <div key={group.title}>
              <p className="mb-3 text-xs font-medium uppercase tracking-wide text-slate-500">{group.title}</p>
              <div className="grid gap-3 md:grid-cols-2">
                {group.items.map((artifact) => {
                  const isAvailable = experimentNames.has(artifact.name);
                  const badge = experiments.isLoading ? "Checking" : isAvailable ? "Available" : "Not found";
                  return (
                    <div key={artifact.name} className="rounded-md border border-line bg-white/5 p-4">
                      <div className="flex items-center justify-between gap-3">
                        <p className="text-sm font-medium text-white">{artifact.title}</p>
                        <StatBadge>{badge}</StatBadge>
                      </div>
                      <p className="mt-2 text-xs leading-5 text-slate-400">{artifact.detail}</p>
                      {artifact.name === "wesad_vae" || artifact.name === "wesad_tcn" ? (
                        <p className="mt-3 text-[11px] leading-4 text-amber-100/80">
                          {artifact.name === "wesad_vae"
                            ? "Exploratory fixed-split result; subject-split robustness not yet evaluated."
                            : "Fixed-split result with local CPU proxy resources; subject-split robustness not yet evaluated."}
                        </p>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </Card>

      <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:flex-wrap">
        <Link to="/results"><Button variant="ghost" className="w-full sm:w-auto"><FileText size={16} />View Results</Button></Link>
        <Link to="/synthetic"><Button variant="ghost" className="w-full sm:w-auto"><Microscope size={16} />Inspect Augmentation Examples</Button></Link>
      </div>

      <div className="mt-6 rounded-md border border-line/70 bg-slate-950/30 px-3 py-2 text-[11px] leading-5 text-slate-500">
        Local research demonstration only: WESAD stress/non-stress recognition, local CPU/laptop edge-proxy metrics, local/template-based RAG explanation, and non-clinical recommendations.
      </div>
    </>
  );
}
