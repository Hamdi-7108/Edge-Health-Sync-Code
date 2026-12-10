import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Card, EmptyState, Input, PageHeader, Select, StatBadge } from "../components/Ui";
import { api } from "../lib/api";
import type { JobStatus } from "../lib/types";

type TrainingEvent = Record<string, string | number | null>;
const MAX_EVENTS = 120;

function eventKeys(event: TrainingEvent) {
  const timestamp = event.timestamp === null || event.timestamp === undefined ? "" : String(event.timestamp);
  const message = event.message === null || event.message === undefined ? "" : String(event.message);
  const status = event.status === null || event.status === undefined ? "" : String(event.status);
  const type = event.type === null || event.type === undefined ? "" : String(event.type);
  const keys = [`timestamp:${timestamp}|${type}|${status}|${message}`];
  if (message) keys.push(`message:${message}`);
  if (!message && status) keys.push(`status:${type}|${status}`);
  return keys;
}

function mergeTrainingEvents(current: TrainingEvent[], incoming: TrainingEvent[]) {
  const merged: TrainingEvent[] = [];
  const seen = new Set<string>();

  for (const event of [...current, ...incoming]) {
    const keys = eventKeys(event);
    if (keys.some((key) => seen.has(key))) continue;
    keys.forEach((key) => seen.add(key));
    merged.push(event);
  }

  return merged.slice(-MAX_EVENTS);
}

function parseTelemetry(events: TrainingEvent[]) {
  const messages = events.map((event) => String(event.message ?? ""));
  const ratioMatch = [...messages].reverse().map((message) => message.match(/synthetic ratio ([0-9.]+)/i)).find(Boolean);
  const fractionMatch = [...messages].reverse().map((message) => message.match(/real-data fraction ([0-9.]+)/i)).find(Boolean);
  const cnnTraining = messages.some((message) => /Training compact CNN/i.test(message));
  const rfTraining = messages.some((message) => /Training random forest/i.test(message));
  return {
    syntheticRatio: ratioMatch?.[1],
    realFraction: fractionMatch?.[1],
    activeStage: cnnTraining ? "Compact CNN" : rfTraining ? "Random Forest" : undefined
  };
}

function formatStatus(value: string) {
  return value
    .replace(/[_-]+/g, " ")
    .split(" ")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function compactPath(path: string) {
  return path.split("/").filter(Boolean).slice(-2).join("/") || path;
}

function jobOptionLabel(job: JobStatus) {
  return `${job.id} - ${formatStatus(job.status)} - ${compactPath(job.output_dir)}`;
}

export function LiveTrainingPage() {
  const [params, setParams] = useSearchParams();
  const [jobId, setJobId] = useState(params.get("job_id") ?? params.get("job") ?? "");
  const [events, setEvents] = useState<TrainingEvent[]>([]);
  const [status, setStatus] = useState("idle");
  const jobs = useQuery({ queryKey: ["jobs"], queryFn: api.jobs, refetchInterval: 5000 });
  const recentJobs = jobs.data ?? [];
  const selectedJob = recentJobs.find((job) => job.id === jobId);
  const selectValue = selectedJob ? jobId : "";

  useEffect(() => {
    const paramJobId = params.get("job_id") ?? params.get("job") ?? "";
    if (paramJobId && paramJobId !== jobId) {
      setJobId(paramJobId);
    }
  }, [params, jobId]);

  useEffect(() => {
    setEvents([]);
    setStatus(jobId ? "connecting" : "idle");
  }, [jobId]);

  useEffect(() => {
    if (!jobId) {
      setEvents([]);
      setStatus("idle");
      return;
    }
    setEvents((current) => mergeTrainingEvents(current, selectedJob?.events ?? []));
    setStatus(selectedJob?.status ?? "connecting");
  }, [jobId, selectedJob?.id, selectedJob?.status, selectedJob?.events]);

  const chooseJob = (value: string) => {
    setJobId(value);
    if (value) {
      setParams({ job_id: value });
    } else {
      setParams({});
    }
  };

  useEffect(() => {
    if (!jobId) {
      return;
    }
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${protocol}://${window.location.host}/ws/training/${jobId}`);
    let didClose = false;
    let isActive = true;
    socket.onmessage = (message) => {
      if (!isActive) return;
      const event = JSON.parse(message.data) as TrainingEvent;
      setEvents((current) => mergeTrainingEvents(current, [event]));
      if (event.status) {
        setStatus(String(event.status));
      }
    };
    socket.onerror = () => setStatus("disconnected");
    socket.onclose = () => {
      if (!didClose) {
        setStatus((current) => current === "complete" || current === "failed" ? current : "disconnected");
      }
    };
    return () => {
      didClose = true;
      isActive = false;
      socket.close();
    };
  }, [jobId]);

  const progress = status === "complete" ? 100 : status === "running" ? 54 : status === "failed" ? 100 : 0;
  const telemetry = parseTelemetry(events);
  const telemetryItems = [
    telemetry.activeStage ? { label: "Active stage", value: telemetry.activeStage } : null,
    telemetry.syntheticRatio ? { label: "Synthetic ratio", value: telemetry.syntheticRatio } : null,
    telemetry.realFraction ? { label: "Real-data fraction", value: telemetry.realFraction } : null
  ].filter(Boolean) as Array<{ label: string; value: string }>;

  return (
    <>
      <PageHeader eyebrow="Live" title="Training Monitor" description="Follow experiment script output in real time through WebSocket updates." />
      <div className="mb-5 grid gap-4 lg:grid-cols-[1fr_1fr]">
        <Card>
          <p className="font-medium text-white">Recent training jobs</p>
          <p className="mt-1 text-sm text-slate-400">New experiments route here automatically with the returned job ID.</p>
          <div className="mt-4">
            {jobs.isLoading ? (
              <div className="rounded-md border border-line bg-white/5 p-3 text-sm text-slate-400">Loading recent jobs...</div>
            ) : jobs.isError ? (
              <div className="rounded-md border border-line bg-white/5 p-3 text-sm text-slate-400">Could not load recent jobs. Start the FastAPI backend and refresh this page.</div>
            ) : recentJobs.length ? (
              <Select value={selectValue} onChange={(event) => chooseJob(event.target.value)}>
                <option value="">Select a recent job</option>
                {recentJobs.map((job) => <option key={job.id} value={job.id}>{jobOptionLabel(job)}</option>)}
              </Select>
            ) : (
              <div className="rounded-md border border-line bg-white/5 p-3 text-sm text-slate-400">
                No active training jobs. Start a new experiment or paste a job ID to monitor an existing run.
              </div>
            )}
          </div>
        </Card>
        <Card>
          <label className="block text-sm font-medium text-white" htmlFor="existing-job-id">Advanced: monitor existing job ID</label>
          <p className="mt-1 text-sm text-slate-400">Use this only if you already started an experiment and want to monitor its logs.</p>
          <Input
            id="existing-job-id"
            className="mt-4"
            value={jobId}
            onChange={(event) => chooseJob(event.target.value.trim())}
            placeholder="Existing backend job ID"
          />
        </Card>
      </div>
      {jobId ? (
        <div className="grid gap-6 lg:grid-cols-[0.8fr_1.2fr]">
          <Card>
            <div className="flex items-center justify-between">
              <p className="font-medium text-white">Job {jobId}</p>
              <StatBadge>{formatStatus(status)}</StatBadge>
            </div>
            <p className="mt-2 text-xs text-slate-500">Output: {selectedJob ? selectedJob.output_dir : "waiting for backend job metadata"}</p>
            <div className="mt-6 h-3 overflow-hidden rounded-full bg-white/10">
              <div className="h-full rounded-full bg-teal-300 transition-all duration-500" style={{ width: `${progress}%` }} />
            </div>
            {telemetryItems.length ? (
              <div className="mt-6 grid grid-cols-2 gap-4 text-sm">
                {telemetryItems.map((item) => <Metric key={item.label} label={item.label} value={item.value} />)}
              </div>
            ) : (
              <div className="mt-6 rounded-md border border-line bg-white/5 p-4 text-sm text-slate-400">
                No structured telemetry is available yet. Raw script updates are shown in the event stream.
              </div>
            )}
          </Card>
          <Card className="min-h-96">
            <p className="mb-3 font-medium text-white">Event stream</p>
            <div className="h-96 overflow-auto rounded-md border border-line bg-slate-950/70 p-3 font-mono text-xs text-slate-300">
              {events.length ? (
                events.map((event, index) => (
                  <div key={index} className="py-1">
                    {event.message ?? `${event.type}: ${event.status ?? ""}`}
                  </div>
                ))
              ) : (
                <div className="py-1 text-slate-500">Waiting for backend events...</div>
              )}
            </div>
          </Card>
        </div>
      ) : <EmptyState title="No active training jobs" description="Start a new experiment or paste a job ID to monitor an existing run." />}
    </>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-line bg-white/5 p-3">
      <p className="text-slate-500">{label}</p>
      <p className="mt-1 font-medium text-slate-100">{value}</p>
    </div>
  );
}
