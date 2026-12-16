"use client";

import React from "react";
import type { LocalRuntimeProvenance, ShapleyResult } from "@confluence/compute-core/local-ml";

export function ShapleyPanel({
  result,
  provenance,
  inputDescription,
  sampleIndex,
  backgroundSize,
  loading,
  error,
  progress,
  onSampleIndexChange,
  onBackgroundSizeChange,
  onRun,
  onCancel,
}: {
  result: ShapleyResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  sampleIndex: number;
  backgroundSize: number;
  loading: boolean;
  error: string;
  progress: string;
  onSampleIndexChange: (value: number) => void;
  onBackgroundSizeChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format = (v: number) => `${v}`) => (
    <label className="text-xs text-muted-foreground">
      {label} <output className="font-mono text-foreground">{format(value)}</output>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
    </label>
  );
  const maxAbs = result ? Math.max(...result.contributions.map((c) => Math.abs(c.shapley_value)), 1e-12) : 1;

  return (
    <section className="space-y-4" aria-labelledby="shapley-title">
      <div>
        <h2 id="shapley-title" className="text-sm font-semibold text-foreground">SHAP attribution — exact, local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Exact interventional Shapley values for one holdout sample: every coalition of the two features is enumerated against a capped background of training rows, so base value + Σφ equals the model output by construction. This is computed from the fitted model itself — no library is impersonated and no causal claim is made.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        {slider("Holdout sample index", sampleIndex, 0, 24, 1, onSampleIndexChange)}
        {slider("Background rows", backgroundSize, 2, 16, 2, onBackgroundSizeChange)}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Compute SHAP attributions"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">SHAP diagnostic unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · output: {result.output_semantics} · background {result.background_size} rows · efficiency residual {result.efficiency_residual.toExponential(1)}
        </p>
      )}

      {result && (
        <>
          <p className="text-xs text-muted-foreground">{result.method_description}</p>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Base value</dt><dd className="mt-1 font-mono text-lg">{result.base_value.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Sample output</dt><dd className="mt-1 font-mono text-lg">{result.sample_output.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Prediction vs actual</dt><dd className="mt-1 font-mono text-lg">{result.predicted_class} vs {result.actual_class} {result.correct ? "✓" : "✗"}</dd></div>
          </dl>
          <div className="space-y-2" role="img" aria-label={`Shapley contributions: ${result.contributions.map((c) => `${c.feature} ${c.shapley_value >= 0 ? "+" : ""}${c.shapley_value.toFixed(4)}`).join(", ")}`}>
            {result.contributions.map((contribution) => (
              <div key={contribution.feature} className="flex items-center gap-2 text-xs">
                <span className="w-28 shrink-0 font-medium">{contribution.feature} <span className="font-mono text-muted-foreground">(x={contribution.sample_value.toFixed(2)})</span></span>
                <div className="relative h-3 flex-1 rounded bg-secondary">
                  <div
                    className="absolute top-0 h-3 rounded"
                    style={{
                      width: `${Math.max(1, (Math.abs(contribution.shapley_value) / maxAbs) * 100)}%`,
                      left: contribution.shapley_value >= 0 ? "50%" : undefined,
                      right: contribution.shapley_value >= 0 ? undefined : "50%",
                      backgroundColor: contribution.shapley_value >= 0 ? "var(--data-blue)" : "var(--data-amber)",
                    }}
                  />
                  <div className="absolute left-1/2 top-0 h-3 w-px bg-foreground/40" />
                </div>
                <span className="w-20 shrink-0 font-mono">{contribution.shapley_value >= 0 ? "+" : ""}{contribution.shapley_value.toFixed(4)}</span>
              </div>
            ))}
            <p className="text-[11px] text-muted-foreground">Blue pushes toward class 1, amber away; bar length proportional to |φ|, centered at zero. Base + Σφ = sample output (residual shown above).</p>
          </div>
          <div className="text-xs text-muted-foreground">
            <h3 className="font-semibold text-foreground">Limitations</h3>
            <ul className="mt-1 list-disc space-y-1 pl-5">
              {result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}
            </ul>
          </div>
        </>
      )}
    </section>
  );
}
