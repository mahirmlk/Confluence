"use client";

import React from "react";
import type { LocalRuntimeProvenance, MulticlassCounterfactualResult } from "@confluence/compute-core/local-ml";

export function MulticlassCounterfactualPanel({
  result,
  provenance,
  inputDescription,
  immutableFeature,
  loading,
  error,
  progress,
  onImmutableChange,
  onRun,
  onCancel,
}: {
  result: MulticlassCounterfactualResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  immutableFeature: number | null;
  loading: boolean;
  error: string;
  progress: string;
  onImmutableChange: (value: number | null) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const sample = result?.sample ?? null;
  const counterfactual = result?.counterfactual ?? null;
  const displayedCandidate = counterfactual ?? result?.best_attempt ?? null;

  return (
    <section className="space-y-4" aria-labelledby="multiclass-counterfactual-title">
      <div>
        <h2 id="multiclass-counterfactual-title" className="text-sm font-semibold text-foreground">Multiclass counterfactual search - local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Train on the stratified training rows, take the first misclassified held-out sample, and search training-quantile values of a single mutable feature for the smallest change (in training-standard-deviation units) that flips the prediction to the sample&apos;s true class among {result ? result.n_classes : "three or more"}. A counterfactual is a hypothetical model input - it does not prove changing the real feature would change the outcome.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-muted-foreground">
          Immutable feature
          <select
            value={immutableFeature === null ? "none" : String(immutableFeature)}
            onChange={(event) => onImmutableChange(event.target.value === "none" ? null : Number(event.target.value))}
            className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground"
          >
            <option value="none">None (all mutable)</option>
            <option value="0">Feature 1 immutable</option>
            <option value="1">Feature 2 immutable</option>
          </select>
        </label>
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Searching…" : "Find multiclass counterfactual"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Multiclass counterfactual search unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · {result.n_train} train / {result.n_test} holdout rows · {result.n_misclassified} misclassified holdout sample(s) · classes [{result.classes.join(", ")}]
        </p>
      )}

      {result?.status === "no-misclassified-holdout-sample" && (
        <p className="text-xs text-muted-foreground" role="status">
          No misclassified held-out sample exists for this configuration, so there is nothing to flip. This is a property of this split and estimator, not evidence the model is correct in general.
        </p>
      )}

      {sample && (
        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full min-w-[440px] text-left text-sm">
            <caption className="sr-only">Original held-out sample and multiclass counterfactual candidate features</caption>
            <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
              <tr><th className="px-3 py-2">Feature</th><th className="px-3 py-2">Original</th><th className="px-3 py-2">{counterfactual ? "Counterfactual" : "Best attempt"}</th></tr>
            </thead>
            <tbody className="divide-y divide-border">
              {sample.features.map((value, index) => (
                <tr key={index} className={displayedCandidate?.changed_feature_index === index ? "bg-secondary/70" : undefined}>
                  <th scope="row" className="px-3 py-2 font-medium">{sample.feature_names[index] ?? `Feature ${index + 1}`}</th>
                  <td className="px-3 py-2 font-mono">{value.toFixed(4)}</td>
                  <td className="px-3 py-2 font-mono">{displayedCandidate ? displayedCandidate.features[index]?.toFixed(4) : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {sample && (
        <dl className="grid gap-2 text-sm sm:grid-cols-2">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Original prediction</dt>
            <dd className="mt-1 font-mono">class {sample.predicted_label} (true {sample.true_label}){sample.probability_true_class !== null ? ` · P(true) = ${sample.probability_true_class.toFixed(4)}` : ""}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{counterfactual ? "Counterfactual" : "Best attempt (no flip)"}</dt>
            <dd className="mt-1 font-mono">
              {displayedCandidate
                ? `${displayedCandidate.changed_feature}: ${displayedCandidate.from.toFixed(4)} → ${displayedCandidate.to.toFixed(4)} · Δ ${displayedCandidate.normalized_distance.toFixed(3)}σ · predicted class ${displayedCandidate.predicted_label}${displayedCandidate.probability_desired_class !== null ? ` · P(true) = ${displayedCandidate.probability_desired_class.toFixed(4)}` : ""}`
                : "no single-feature candidate evaluated"}
            </dd>
          </div>
        </dl>
      )}

      {result && (
        <div className="text-xs text-muted-foreground">
          <h3 className="font-semibold text-foreground">Limitations</h3>
          <ul className="mt-1 list-disc space-y-1 pl-5">
            {result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}
          </ul>
        </div>
      )}
    </section>
  );
}
