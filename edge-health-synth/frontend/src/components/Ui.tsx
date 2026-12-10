import { motion } from "framer-motion";
import type { ReactNode } from "react";
import { cn } from "../lib/utils";

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("glass rounded-lg p-5", className)}>{children}</div>;
}

export function PageHeader({
  eyebrow,
  title,
  description,
  action
}: {
  eyebrow?: string;
  title: string;
  description?: string;
  action?: ReactNode;
}) {
  return (
    <div className="mb-8 flex min-w-0 flex-col gap-4 md:flex-row md:items-end md:justify-between">
      <div className="min-w-0">
        {eyebrow ? <p className="mb-2 text-xs font-medium uppercase tracking-[0.22em] text-teal-300">{eyebrow}</p> : null}
        <h1 className="break-words text-3xl font-semibold tracking-tight text-white md:text-4xl">{title}</h1>
        {description ? <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">{description}</p> : null}
      </div>
      {action}
    </div>
  );
}

export function Button({
  children,
  className,
  variant = "primary",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "danger" }) {
  return (
    <button
      className={cn(
        "inline-flex h-10 items-center justify-center gap-2 rounded-md px-4 text-sm font-medium transition",
        variant === "primary" && "bg-teal-400 text-slate-950 hover:bg-teal-300",
        variant === "ghost" && "border border-line bg-white/5 text-slate-200 hover:bg-white/10",
        variant === "danger" && "border border-rose-400/30 bg-rose-500/10 text-rose-200 hover:bg-rose-500/20",
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function Input({ className, ...props }: React.InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        "h-10 w-full rounded-md border border-line bg-slate-950/60 px-3 text-sm text-slate-100 outline-none transition placeholder:text-slate-500 focus:border-teal-300/70",
        className
      )}
      {...props}
    />
  );
}

export function Select(props: React.SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select
      className="h-10 w-full rounded-md border border-line bg-slate-950/60 px-3 text-sm text-slate-100 outline-none transition focus:border-teal-300/70"
      {...props}
    />
  );
}

export function StatBadge({ children }: { children: ReactNode }) {
  return <span className="rounded-full border border-line bg-white/5 px-2.5 py-1 text-xs text-slate-300">{children}</span>;
}

export function MetricCard({
  label,
  value,
  detail,
  icon
}: {
  label: string;
  value: string | number;
  detail?: string;
  icon?: ReactNode;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35 }}
      className="glass rounded-lg p-4"
    >
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{label}</p>
        {icon ? <div className="text-teal-300">{icon}</div> : null}
      </div>
      <p className="mt-3 text-2xl font-semibold text-white">{value}</p>
      {detail ? <p className="mt-1 text-xs text-slate-500">{detail}</p> : null}
    </motion.div>
  );
}

export function LoadingSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="space-y-3">
      {Array.from({ length: rows }).map((_, index) => (
        <div key={index} className="h-20 animate-pulse rounded-lg border border-line bg-white/5" />
      ))}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <Card className="flex min-h-48 flex-col items-center justify-center text-center">
      <p className="text-lg font-medium text-white">{title}</p>
      <p className="mt-2 max-w-md text-sm text-slate-400">{description}</p>
    </Card>
  );
}
