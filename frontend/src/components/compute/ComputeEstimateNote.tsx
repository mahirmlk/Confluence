import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";

function displayLimit(value: unknown): string {
  if (typeof value === "string" || typeof value === "number") return String(value);
  if (Array.isArray(value)) return value.join(", ");
  return JSON.stringify(value) ?? String(value);
}

/** Shows catalog-declared bounds without presenting them as a device benchmark. */
export function ComputeEstimateNote({ estimate }: { estimate: ComputeEstimate }) {
  return (
    <aside role="note" aria-label="Local compute bounds" className="rounded-lg border border-border bg-background p-3 text-xs leading-5 text-muted-foreground">
      <p>{estimate.explanation}</p>
      <details className="mt-1">
        <summary className="cursor-pointer font-medium text-foreground">Declared input and work limits</summary>
        <dl className="mt-2 grid grid-cols-1 gap-x-4 gap-y-1 sm:grid-cols-2">
          {Object.entries(estimate.resourceLimits).map(([key, value]) => (
            <div key={key} className="flex min-w-0 justify-between gap-3">
              <dt className="break-words">{key.replace(/([A-Z])/gu, " $1").replaceAll("_", " ")}</dt>
              <dd className="shrink-0 font-mono text-foreground">{displayLimit(value)}</dd>
            </div>
          ))}
        </dl>
      </details>
      <p className="mt-1">Device-specific run time and peak memory are not measured here.</p>
    </aside>
  );
}
