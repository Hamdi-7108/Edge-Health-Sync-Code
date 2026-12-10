import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatNumber(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "n/a";
  }
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

export function metricPercent(value: number | null | undefined) {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "n/a";
  }
  return `${(value * 100).toFixed(1)}%`;
}

export function chartRows(time: number[], series: Record<string, number[]>) {
  return time.map((point, index) => {
    const row: Record<string, number> = { time: point };
    for (const [key, values] of Object.entries(series)) {
      row[key] = values[index];
    }
    return row;
  });
}
