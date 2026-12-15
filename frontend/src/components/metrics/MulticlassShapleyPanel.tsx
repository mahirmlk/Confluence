"use client";

import React, { useEffect, useState } from "react";
import type { LocalRuntimeProvenance, MulticlassShapleyResult } from "@confluence/compute-core/local-ml";

export function MulticlassShapleyPanel({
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
  result: MulticlassShapleyResult | null;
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
  const [classIndex, setClassIndex] = useState(0);
  useEffect(() => {
    if (result) {
      const predictedPos = result.classes.indexOf(result.predicted_class);
      setClassIndex(predictedPos >= 0 ? predictedPos : 0);
    }
  }, [result]);

  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format = (v: number) => `${v}`) => (
    <label className="text-xs text-muted-foreground">
      {label} <output className="font-mono text-foreground">{format(value)}</output>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
    </label>
  );

  const contributions = result ? (result.per_class_contributions[classIndex] ?? []) : [];
  const maxAbs = result ? Math.max(...contributions.map((c) => Math.abs(c.shapley_value)), 1e-12) : 1;
  const shownClass = result ? (result.classes[classIndex] ?? result.classes[0]) : null;

  return (
    <section className="space-y-4" aria-labelledby="multiclass-shapley-title">
      <div>
        <h2 id="multiclass-shapley-title" className="text-sm font-semibold text-foreground">Multiclass SHAP attribution - exact, per class, local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Exact interventional Shapley values computed per class for one holdout sample: every coalition is enumerated against a
          capped background of training rows, once per output class, so base<sub>c</sub> + Σφ<sub>c</sub> = output<sub>c</sub> holds
          for every class c by construction (residuals shown below). Computed from the fitted model itself — no library is
          impersonated and no causal claim is made.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        {slider("Holdout sample index", sampleIndex, 0, 24, 1, onSampleIndexChange)}
        {slider("Background rows", backgroundSize, 2, 16, 2, onBackgroundSizeChange)}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Compute multiclass SHAP attributions"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Multiclass SHAP diagnostic unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · output: {result.output_semantics} · background {result.background_size} rows · efficiency residuals [{result.efficiency_residuals.map((r) => r.toExponential(1)).join(", ")}]
        </p>
      )}

      {result && (
        <>
          <p className="text-xs text-muted-foreground">{result.method_description}</p>
          <label className="text-xs text-muted-foreground">
            Attributed class
            <select aria-label="Attributed class" value={classIndex} onChange={(event) => setClassIndex(Number(event.target.value))} className="ml-2 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
              {result.classes.map((label, index) => (
                <option key={label} value={index}>class {label}{label === result.predicted_class ? " (predicted)" : ""}{label === result.actual_class ? " (actual)" : ""}</option>
              ))}
            </select>
          </label>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Base value (class {shownClass})</dt><dd className="mt-1 font-mono text-lg">{(result.base_values[classIndex] ?? 0).toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Sample output (class {shownClass})</dt><dd className="mt-1 font-mono text-lg">{(result.sample_outputs[classIndex] ?? 0).toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Prediction vs actual</dt><dd className="mt-1 font-mono text-lg">{result.predicted_class} vs {result.actual_class} {result.correct ? "✓" : "✗"}</dd></div>
          </dl>
          <div className="space-y-2" role="img" aria-label={`Per-class Shapley contributions for class ${shownClass}: ${contributions.map((c) => `${c.feature} ${c.shapley_value >= 0 ? "+" : ""}${c.shapley_value.toFixed(4)}`).join(", ")}`}>
            {contributions.map((contribution) => (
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
            <p className="text-[11px] text-muted-foreground">Blue pushes toward class {shownClass}, amber away; bar length proportional to |φ|, centered at zero. Base + Σφ = sample output for this class (residual shown above).</p>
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
