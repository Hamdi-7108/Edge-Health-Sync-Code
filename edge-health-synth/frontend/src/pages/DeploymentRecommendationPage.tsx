import { useMutation } from "@tanstack/react-query";
import { AlertTriangle, BrainCircuit, CheckCircle2, Cpu, Database, Search, ShieldAlert } from "lucide-react";
import { useState, type ChangeEvent } from "react";
import { Button, Card, Input, MetricCard, PageHeader, Select, StatBadge } from "../components/Ui";
import { api } from "../lib/api";
import type { DeploymentPriority, DeploymentRecommendationRequest } from "../lib/types";
import { formatNumber } from "../lib/utils";

const defaultRequest: DeploymentRecommendationRequest = {
  query: "Which model should I deploy under 100 KB?",
  max_model_size_kb: 100,
  max_latency_ms: null,
  priority: "size",
  target_device_note: "edge wearable or local CPU gateway"
};

const scenarios: Array<{ label: string; request: DeploymentRecommendationRequest }> = [
  {
    label: "100 KB size",
    request: {
      query: "Which model should I deploy under 100 KB?",
      max_model_size_kb: 100,
      max_latency_ms: null,
      priority: "size",
      target_device_note: "strict memory wearable demo"
    }
  },
  {
    label: "Best F1",
    request: {
      query: "Which model gives the best F1?",
      max_model_size_kb: null,
      max_latency_ms: null,
      priority: "accuracy",
      target_device_note: "accuracy-oriented local gateway"
    }
  },
  {
    label: "Both fit",
    request: {
      query: "Which model should I use if both fit?",
      max_model_size_kb: 2000,
      max_latency_ms: 1.0,
      priority: "balanced",
      target_device_note: "loose memory and latency budget"
    }
  },
  {
    label: "Too strict",
    request: {
      query: "Can I deploy under 10 KB and 0.01 ms?",
      max_model_size_kb: 10,
      max_latency_ms: 0.01,
      priority: "balanced",
      target_device_note: "unrealistically strict local proxy budget"
    }
  },
  {
    label: "Augmentation",
    request: {
      query: "Which augmentation method worked best?",
      max_model_size_kb: null,
      max_latency_ms: null,
      priority: "balanced",
      target_device_note: "result explanation demo"
    }
  },
  {
    label: "VAE results",
    request: {
      query: "What are the VAE results?",
      max_model_size_kb: null,
      max_latency_ms: null,
      priority: "balanced",
      target_device_note: "exploratory generative augmentation demo"
    }
  },
  {
    label: "Robustness",
    request: {
      query: "How robust are the results across subjects?",
      max_model_size_kb: null,
      max_latency_ms: null,
      priority: "balanced",
      target_device_note: "paper robustness discussion"
    }
  }
];

function numericInput(value: number | null, update: (value: number | null) => void) {
  return {
    value: value ?? "",
    onChange: (event: ChangeEvent<HTMLInputElement>) =>
      update(event.target.value === "" ? null : Number(event.target.value))
  };
}

function formatMetric(value: string | number | boolean | null | undefined) {
  if (typeof value === "number") return formatNumber(value, 4);
  if (typeof value === "boolean") return value ? "true" : "false";
  return value ?? "n/a";
}

function recommendationErrorMessage(error: unknown) {
  const message = error instanceof Error ? error.message : "Unknown API error";
  if (/failed to fetch|networkerror|load failed|proxy error|trying to proxy|econnrefused|502|503/i.test(message)) {
    return "Backend unavailable. Please start the FastAPI server.";
  }
  return message;
}

export function DeploymentRecommendationPage() {
  const [form, setForm] = useState<DeploymentRecommendationRequest>(defaultRequest);
  const recommendation = useMutation({ mutationFn: api.deploymentRecommendation });

  const update = <K extends keyof DeploymentRecommendationRequest>(key: K, value: DeploymentRecommendationRequest[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const runScenario = (request: DeploymentRecommendationRequest) => {
    setForm(request);
    recommendation.mutate(request);
  };

  const result = recommendation.data;

  return (
    <>
      <PageHeader
        eyebrow="Agent-assisted workflow"
        title="AI Deployment Advisor"
        description="Local/template-based RAG explanation over saved WESAD result artifacts for training strategy and scoped classifier deployment trade-offs."
        action={<Button onClick={() => recommendation.mutate(form)} disabled={recommendation.isPending}><BrainCircuit size={16} />Run recommendation</Button>}
      />

      <div className="grid gap-5 xl:grid-cols-[0.9fr_1.1fr]">
        <Card>
          <div className="mb-5 flex items-center justify-between">
            <h2 className="font-medium text-white">Recommendation inputs</h2>
            <StatBadge>Local artifacts only</StatBadge>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <label className="space-y-2 text-sm text-slate-400">
              <span>Model size budget (KB)</span>
              <Input type="number" step="1" min="0" {...numericInput(form.max_model_size_kb, (value) => update("max_model_size_kb", value))} />
            </label>
            <label className="space-y-2 text-sm text-slate-400">
              <span>Latency budget (ms/window)</span>
              <Input type="number" step="0.01" min="0" {...numericInput(form.max_latency_ms, (value) => update("max_latency_ms", value))} />
            </label>
            <label className="space-y-2 text-sm text-slate-400">
              <span>Priority</span>
              <Select value={form.priority} onChange={(event) => update("priority", event.target.value as DeploymentPriority)}>
                <option value="balanced">balanced</option>
                <option value="accuracy">accuracy</option>
                <option value="size">size</option>
                <option value="latency">latency</option>
              </Select>
            </label>
            <label className="space-y-2 text-sm text-slate-400">
              <span>Target device note</span>
              <Input value={form.target_device_note} onChange={(event) => update("target_device_note", event.target.value)} />
            </label>
          </div>

          <label className="mt-4 block space-y-2 text-sm text-slate-400">
            <span>Optional user query</span>
            <textarea
              value={form.query}
              onChange={(event) => update("query", event.target.value)}
              rows={4}
              className="w-full rounded-md border border-line bg-slate-950/60 px-3 py-2 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-teal-300/70"
            />
          </label>

          <div className="mt-5">
            <p className="mb-3 text-sm font-medium text-white">Demo scenarios</p>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {scenarios.map((scenario) => (
                <Button key={scenario.label} variant="ghost" onClick={() => runScenario(scenario.request)}>
                  {scenario.label}
                </Button>
              ))}
            </div>
          </div>

          <div className="mt-5 space-y-2 rounded-md border border-amber-300/25 bg-amber-300/10 p-3 text-sm text-amber-100">
            <p className="flex items-center gap-2 font-medium"><AlertTriangle size={16} />Demo caveats</p>
            <p><span className="font-medium">Local CPU/laptop edge-proxy metrics:</span> resource numbers are not validated embedded hardware deployment results.</p>
            <p><span className="font-medium">Local/template-based RAG explanation:</span> the current system does not use a full external LLM deployment.</p>
            <p><span className="font-medium">Non-clinical research prototype:</span> this interface is not a clinical or diagnostic recommendation system.</p>
          </div>
        </Card>

        <div className="space-y-5">
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            <MetricCard label="Training strategy" value={result?.recommended_training_strategy ?? "Awaiting recommendation"} detail={result?.training_strategy_reason ?? "Run a scenario to generate a recommendation."} icon={<BrainCircuit size={18} />} />
            <MetricCard label="Deployment model" value={result?.recommended_model ?? "Awaiting recommendation"} detail={result?.reason ?? "Run a scenario to generate a recommendation."} icon={<CheckCircle2 size={18} />} />
            <MetricCard label="Loaded artifacts" value={result?.loaded_artifacts.length ?? 0} detail={`${result?.missing_artifacts.length ?? 0} missing`} icon={<Database size={18} />} />
            <MetricCard label="Priority" value={form.priority} detail="accuracy / size / latency / balanced" icon={<Cpu size={18} />} />
          </div>

          {recommendation.isError ? (
            <Card className="border-rose-400/30">
              <p className="font-medium text-rose-200">Recommendation request failed</p>
              <p className="mt-2 text-sm text-slate-400">{recommendationErrorMessage(recommendation.error)}</p>
            </Card>
          ) : null}

          {result ? (
            <>
              <Card>
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="font-medium text-white">Recommended training strategy</h2>
                  <StatBadge>{result.recommended_training_strategy}</StatBadge>
                </div>
                <p className="mb-4 text-sm leading-6 text-slate-300">{result.training_strategy_reason}</p>
                <div className="grid gap-2 md:grid-cols-2">
                  {Object.entries(result.training_strategy_metrics).map(([key, value]) => (
                    <div key={key} className="rounded-md border border-line bg-white/5 px-3 py-2">
                      <p className="text-xs uppercase text-slate-500">{key}</p>
                      <p className="mt-1 text-sm text-slate-100">{formatMetric(value)}</p>
                    </div>
                  ))}
                </div>
                {result.training_strategy_warnings.length ? (
                  <div className="mt-4 space-y-2">
                    {result.training_strategy_warnings.map((warning) => (
                      <p key={warning} className="rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm text-amber-100">{warning}</p>
                    ))}
                  </div>
                ) : null}
                {result.recommended_training_strategy.toLowerCase().includes("vae") ? (
                  <p className="mt-4 rounded-md border border-line bg-white/5 px-3 py-2 text-sm text-slate-300">
                    VAE is used only to augment training windows; the deployed classifier remains Random Forest, Compact CNN, or optional Compact TCN when TCN metrics exist.
                  </p>
                ) : null}
              </Card>

              <Card>
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="font-medium text-white">Recommended deployment model</h2>
                  <StatBadge>{result.recommended_model}</StatBadge>
                </div>
                <p className="text-sm leading-6 text-slate-300">{result.reason}</p>
              </Card>

              <Card>
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="font-medium text-white">Deployment supporting metrics</h2>
                  <StatBadge>{result.recommended_model}</StatBadge>
                </div>
                <div className="grid gap-2 md:grid-cols-2">
                  {Object.entries(result.supporting_metrics).map(([key, value]) => (
                    <div key={key} className="rounded-md border border-line bg-white/5 px-3 py-2">
                      <p className="text-xs uppercase text-slate-500">{key}</p>
                      <p className="mt-1 text-sm text-slate-100">{formatMetric(value)}</p>
                    </div>
                  ))}
                </div>
              </Card>

              <Card>
                <h2 className="mb-3 flex items-center gap-2 font-medium text-white"><Search size={17} />Retrieved evidence</h2>
                <div className="space-y-3">
                  {result.retrieved_evidence.map((item) => (
                    <div key={`${item.source}-${item.score}`} className="rounded-md border border-line bg-slate-950/60 p-3">
                      <div className="mb-2 flex flex-wrap items-center gap-2">
                        <StatBadge>{item.artifact_type}</StatBadge>
                        <span className="text-xs text-slate-500">score {item.score.toFixed(2)}</span>
                        <span className="text-xs text-teal-200">{item.source}</span>
                      </div>
                      <p className="text-sm leading-6 text-slate-300">{item.snippet}</p>
                    </div>
                  ))}
                </div>
              </Card>

              <Card>
                <h2 className="mb-3 font-medium text-white">Explanation</h2>
                <div className="whitespace-pre-wrap text-sm leading-6 text-slate-300">{result.explanation}</div>
              </Card>

              <Card>
                <h2 className="mb-3 flex items-center gap-2 font-medium text-white"><ShieldAlert size={17} />Warnings and caveats</h2>
                <div className="space-y-2">
                  {result.warnings.map((warning) => (
                    <p key={warning} className="rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm text-amber-100">{warning}</p>
                  ))}
                  {result.training_strategy_warnings.map((warning) => (
                    <p key={warning} className="rounded-md border border-amber-300/25 bg-amber-300/10 px-3 py-2 text-sm text-amber-100">{warning}</p>
                  ))}
                  <p className="rounded-md border border-line bg-white/5 px-3 py-2 text-sm text-slate-300">Local/template-based RAG explanation: no external LLM is required in the current implementation.</p>
                </div>
              </Card>
            </>
          ) : (
            <Card className="flex min-h-64 flex-col justify-center">
              <p className="text-lg font-medium text-white">Ready for a local recommendation</p>
              <p className="mt-2 text-sm leading-6 text-slate-400">
                Run a demo scenario to verify Compact CNN under strict memory, Random Forest for accuracy, VAE as exploratory training augmentation, infeasible constraints, augmentation ablation, or subject-split robustness.
              </p>
            </Card>
          )}
        </div>
      </div>
    </>
  );
}
