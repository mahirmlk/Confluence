"use client";

import React from "react";
import type { PermutationImportanceResponse } from "@confluence/api-core/client";
import type { LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

export type PermutationScoring = "accuracy" | "balanced_accuracy" | "f1_macro";

export function PermutationImportancePanel({
  result,
  provenance,
  inputDescription,
  scoring,
  repeats,
  loading,
  error,
  progress,
  onScoringChange,
  onRepeatsChange,
  onRun,
  onCancel,
}: {
  result: PermutationImportanceResponse | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  scoring: PermutationScoring;
  repeats: number;
  loading: boolean;
  error: string;
  progress: string;
  onScoringChange: (value: PermutationScoring) => void;
  onRepeatsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const maxAbsImportance = Math.max(0.000001, ...(result?.features.map((item) => Math.abs(item.importance_mean)) ?? []));

  return (
    <section className="space-y-4" aria-labelledby="permutation-importance-title">
      <div>
        <h2 id="permutation-importance-title" className="text-sm font-semibold text-foreground">Held-out permutation importance · local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Fit on one stratified training split, then shuffle one feature at a time on the untouched holdout. A larger score decrease means this fitted model relied more on that feature for this dataset and split; it does not show a causal effect. Correlated features may share or mask importance.
        </p>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <label className="text-xs text-muted-foreground">
          Holdout score
          <select value={scoring} onChange={(event) => onScoringChange(event.target.value as PermutationScoring)} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="accuracy">Accuracy</option>
            <option value="balanced_accuracy">Balanced accuracy</option>
            <option value="f1_macro">Macro F1</option>
          </select>
        </label>
        <label className="text-xs text-muted-foreground">
          Shuffle repeats
          <select value={repeats} onChange={(event) => onRepeatsChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {[2, 3, 5].map((value) => <option key={value} value={value}>{value} repeats</option>)}
          </select>
        </label>
      </div>

      <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">
        {loading ? "Computing locally…" : result ? "Recompute on holdout" : "Compute on holdout"}
      </button>
      {loading && <><button type="button" onClick={onCancel} className="ml-2 min-h-9 rounded-md border border-border px-3 py-2 text-xs">Cancel</button><p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress || "Running seeded permutation repeats in the Pyodide worker…"}</p></>}
      {error && <p className="text-xs text-destructive" role="alert">Local permutation importance failed: {error}</p>}
      {result && (result.scoring !== scoring || result.n_repeats !== repeats) && <p className="text-xs text-muted-foreground" role="status">Controls changed. The displayed result uses {result.scoring.replace(/_/g, " ")} and {result.n_repeats} repeats; recompute to use the selected settings.</p>}

      {result && (
        <>
          <dl className="grid grid-cols-2 gap-2 text-xs">
            <div className="rounded-lg border border-border bg-card p-3"><dt className="text-muted-foreground">Untouched holdout baseline</dt><dd className="mt-1 font-mono font-semibold">{(result.baseline_score * 100).toFixed(1)}%</dd></div>
            <div className="rounded-lg border border-border bg-card p-3"><dt className="text-muted-foreground">Fit / scored rows</dt><dd className="mt-1 font-mono font-semibold">{result.n_train} / {result.n_test}</dd></div>
          </dl>
          <p className="text-[11px] text-muted-foreground">Metric: {result.scoring.replace(/_/g, " ")} · {result.n_repeats} shuffles · seed {result.random_state} · {result.test_fraction * 100}% stratified holdout</p>
          <p className="text-[10px] text-muted-foreground">Bars show score decrease after shuffling: right is a decrease, left is a score increase after shuffle. Length is scaled to the largest absolute measured change; exact mean and repeat standard deviation are listed.</p>
          <div className="space-y-3">
            {result.features.map((feature) => {
              const width = `${Math.abs(feature.importance_mean) / maxAbsImportance * 50}%`;
              return (
                <div key={feature.feature_index}>
                  <div className="mb-1 flex items-baseline justify-between gap-2 text-xs">
                    <span className="font-medium">{feature.feature}</span>
                    <span className="font-mono tabular-nums">{feature.importance_mean >= 0 ? "+" : ""}{(feature.importance_mean * 100).toFixed(2)} ± {(feature.importance_repeat_std * 100).toFixed(2)} pp</span>
                  </div>
                  <div className="relative h-2 border-y border-border bg-secondary" aria-hidden="true">
                    <span className="absolute left-1/2 top-0 h-full w-px bg-foreground/60" />
                    <span className={`absolute top-0 h-full ${feature.importance_mean >= 0 ? "left-1/2 bg-primary" : "right-1/2 bg-destructive"}`} style={{ width }} />
                  </div>
                </div>
              );
            })}
          </div>
          <p className="text-[10px] text-muted-foreground">{result.repeat_std_note}</p>
          <ul className="list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">
            {result.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}
          </ul>
          <p className="text-[10px] text-muted-foreground">Computed by the existing shared Python implementation in a Pyodide Web Worker. Runtime: Pyodide {provenance?.pyodide_version ?? "loading"}, Python {provenance?.python_version ?? "loading"}, scikit-learn {provenance?.scikit_learn_version ?? "loading"}. Core wheel SHA-256: {provenance?.ml_core_sha256 ?? "unavailable"}. Inputs: {inputDescription}.</p>
        </>
      )}
    </section>
  );
}
