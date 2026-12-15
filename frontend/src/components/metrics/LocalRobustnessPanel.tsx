"use client";

import React from "react";
import type { LocalRobustnessResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";
import { compareShiftHoldouts } from "@confluence/compute-core/robustness-metrics";

type ShiftKind = "covariate" | "label";

function formatRate(value: number | null, interval: { lower: number; upper: number } | null): string {
  if (value === null) return "Unavailable (empty denominator)";
  if (!interval) return `${(value * 100).toFixed(1)}%`;
  return `${(value * 100).toFixed(1)}% · 95% Wilson ${(interval.lower * 100).toFixed(1)}–${(interval.upper * 100).toFixed(1)}%`;
}

export function LocalRobustnessPanel({
  result,
  provenance,
  inputDescription,
  featureNames,
  standardizedFeatureShift,
  shiftKind,
  feature,
  shiftValue,
  positivePrevalence,
  loading,
  error,
  progress,
  onShiftKindChange,
  onFeatureChange,
  onShiftValueChange,
  onPositivePrevalenceChange,
  onRun,
  onCancel,
}: {
  result: LocalRobustnessResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  featureNames: string[];
  standardizedFeatureShift: boolean;
  shiftKind: ShiftKind;
  feature: number;
  shiftValue: number;
  positivePrevalence: number;
  loading: boolean;
  error: string;
  progress: string;
  onShiftKindChange: (value: ShiftKind) => void;
  onFeatureChange: (value: number) => void;
  onShiftValueChange: (value: number) => void;
  onPositivePrevalenceChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const selectedFeature = Math.max(0, Math.min(feature, featureNames.length - 1));
  const [threshold, setThreshold] = React.useState(0.5);
  const comparison = result
    ? compareShiftHoldouts(result.baseline_scores, result.shifted_scores, threshold, {
      // With-replacement label bootstraps contain duplicate rows, so a binomial
      // interval would overstate how much independent evidence they provide.
      shiftedIntervalsApplicable: result.shift_kind !== "label",
    })
    : null;
  const distribution = result?.shift_kind === "covariate"
    ? result.feature_distributions[result.shift_feature_index]
    : null;

  return (
    <section className="space-y-4" aria-labelledby="local-robustness-title">
      <div>
        <h2 id="local-robustness-title" className="text-sm font-semibold text-foreground">Robustness and distribution shift · local</h2>
        <p className="mt-1 text-xs text-muted-foreground">The same fitted classifier is measured on a seeded holdout from {inputDescription} before and after a controlled shift. A distribution change and a performance change are reported separately.</p>
        {standardizedFeatureShift && <p className="mt-1 text-[10px] text-muted-foreground">Mapped CSV rows stay in this browser and are not sent to a server. This is a controlled what-if experiment, not an estimate of production drift.</p>}
      </div>

      <div className="grid grid-cols-2 gap-2">
        <label className="text-xs text-muted-foreground">Shift type
          <select value={shiftKind} onChange={(event) => onShiftKindChange(event.target.value as ShiftKind)} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="covariate">Covariate · perturb one feature</option>
            <option value="label">Label · change class prevalence</option>
          </select>
        </label>
        {shiftKind === "covariate" ? <label className="text-xs text-muted-foreground">Feature to perturb
          <select value={selectedFeature} onChange={(event) => onFeatureChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {featureNames.map((name, index) => <option key={`${index}-${name}`} value={index}>{name}</option>)}
          </select>
        </label> : <label className="text-xs text-muted-foreground">Shifted positive prevalence
          <select value={positivePrevalence} onChange={(event) => onPositivePrevalenceChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((value) => <option key={value} value={value}>{Math.round(value * 100)}%</option>)}
          </select>
        </label>}
      </div>

      {shiftKind === "covariate" ? <div className="space-y-1">
        <label htmlFor="covariate-shift-amount" className="block text-xs text-muted-foreground">Add to {featureNames[selectedFeature] ?? `feature ${selectedFeature + 1}`} {standardizedFeatureShift ? "(training standard deviations)" : "(feature units)"}: <span className="font-mono text-foreground">{shiftValue.toFixed(2)}</span></label>
        <input id="covariate-shift-amount" type="range" min="-5" max="5" step="0.25" value={shiftValue} onChange={(event) => onShiftValueChange(Number(event.target.value))} className="w-full accent-primary" aria-valuetext={shiftValue.toFixed(2)} />
      </div> : <p className="text-[10px] text-muted-foreground">Rows are bootstrapped within each observed class to change prevalence; the model is not refit and within-class feature values come from the same holdout.</p>}

      <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">
        {loading ? "Measuring locally…" : result ? "Recompute shifted holdout" : "Measure robustness"}
      </button>
      {loading && <><button type="button" onClick={onCancel} className="ml-2 min-h-9 rounded-md border border-border px-3 py-2 text-xs">Cancel</button><p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress || "Fitting on training rows and evaluating the holdout…"}</p></>}
      {error && <p className="text-xs text-destructive" role="alert">Local robustness analysis failed: {error}</p>}
      {result && (result.shift_kind !== shiftKind || (shiftKind === "covariate" && (result.shift_feature_index !== selectedFeature || result.shift_value !== shiftValue)) || (shiftKind === "label" && result.requested_positive_prevalence !== positivePrevalence)) && <p className="text-xs text-muted-foreground" role="status">Shift controls changed. Displayed scores are from the previous shift; recompute to apply the current settings.</p>}

      {result && comparison && <>
        <dl className="grid grid-cols-2 gap-2 text-[10px]">
          <div className="rounded-lg border border-border bg-card p-2"><dt className="text-muted-foreground">Training / baseline / shifted rows</dt><dd className="mt-1 font-mono font-semibold">{result.n_train} / {result.n_baseline} / {result.n_shifted}</dd></div>
          <div className="rounded-lg border border-border bg-card p-2"><dt className="text-muted-foreground">Positive prevalence</dt><dd className="mt-1 font-mono font-semibold">{(result.baseline_positive_prevalence * 100).toFixed(1)}% → {(result.shifted_positive_prevalence * 100).toFixed(1)}%</dd></div>
        </dl>

        <div className="space-y-2 rounded-lg border border-border p-3">
          <h3 className="text-xs font-semibold">Decision threshold · same model</h3>
          <label className="block text-xs text-muted-foreground" htmlFor="robustness-threshold">Predict positive when class {result.positive_class} score ≥ <span className="font-mono text-foreground">{threshold.toFixed(2)}</span></label>
          <input id="robustness-threshold" type="range" min="0" max="1" step="0.01" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} className="w-full accent-primary" aria-valuetext={threshold.toFixed(2)} />
          <p className="text-[10px] text-muted-foreground">Threshold changes recompute metrics from returned scores; the model is not refit. Wilson intervals are shown where independent holdout rows support them.</p>
        </div>

        <div className="overflow-x-auto rounded-lg border border-border p-2">
          <table className="w-full text-[10px]">
            <caption className="sr-only">Measured baseline and shifted holdout classifier metrics with Wilson intervals where defined.</caption>
            <thead><tr><th scope="col" className="px-1 py-1 text-left">Metric</th><th scope="col" className="px-1 py-1 text-right">Baseline</th><th scope="col" className="px-1 py-1 text-right">Shifted</th></tr></thead>
            <tbody>
              {([
                ["Selection rate", comparison.baseline.selection_rate, comparison.shifted.selection_rate],
                ["Accuracy", comparison.baseline.accuracy, comparison.shifted.accuracy],
                ["Balanced accuracy", comparison.baseline.balanced_accuracy, comparison.shifted.balanced_accuracy],
                ["True-positive rate", comparison.baseline.true_positive_rate, comparison.shifted.true_positive_rate],
                ["False-positive rate", comparison.baseline.false_positive_rate, comparison.shifted.false_positive_rate],
                ["Precision", comparison.baseline.precision, comparison.shifted.precision],
              ] as const).map(([label, before, after]) => <tr key={label}>
                <th scope="row" className="px-1 py-2 text-left font-medium">{label}</th>
                <td className="px-1 py-2 text-right font-mono">{formatRate(before.value, before.interval)}</td>
                <td className="px-1 py-2 text-right font-mono">{formatRate(after.value, after.interval)}</td>
              </tr>)}
            </tbody>
          </table>
        </div>

        <p className="text-[10px] text-muted-foreground">Accuracy change: {comparison.accuracy_delta === null ? "unavailable" : `${(comparison.accuracy_delta * 100).toFixed(1)} percentage points`} · selection-rate change: {comparison.selection_rate_delta === null ? "unavailable" : `${(comparison.selection_rate_delta * 100).toFixed(1)} percentage points`} · threshold {threshold.toFixed(2)} · seed {result.random_state}.</p>

        {distribution && <figure className="rounded-lg border border-border bg-card p-2" aria-labelledby="shift-histogram-caption">
          <div className="mb-1 flex justify-center gap-4 text-[10px] text-muted-foreground"><span><i className="mr-1 inline-block h-2 w-2 bg-primary" />Baseline holdout</span><span><i className="mr-1 inline-block h-2 w-2" style={{ backgroundColor: "var(--data-amber)" }} />Shifted holdout</span></div>
          <svg viewBox="0 0 300 150" className="mx-auto w-full max-w-[340px]" role="img" aria-label={`Baseline and shifted holdout counts for ${distribution.feature}, binned using training quantiles.`}>
            <text x="8" y="12" className="fill-current text-muted-foreground text-[8px]">Rows</text>
            {distribution.baseline_counts.map((count, index) => {
              const maximum = Math.max(1, ...distribution.baseline_counts, ...distribution.shifted_counts);
              const x = 34 + index * 25;
              const baselineHeight = 100 * count / maximum;
              const shiftedHeight = 100 * distribution.shifted_counts[index] / maximum;
              return <g key={index}>
                <rect x={x} y={122 - baselineHeight} width="9" height={baselineHeight} className="fill-primary transition-opacity duration-150 hover:opacity-75 motion-reduce:transition-none"><title>{`Bin ${index + 1} baseline: ${count} rows`}</title></rect>
                <rect x={x + 10} y={122 - shiftedHeight} width="9" height={shiftedHeight} fill="var(--data-amber)" className="transition-opacity duration-150 hover:opacity-75 motion-reduce:transition-none"><title>{`Bin ${index + 1} shifted: ${distribution.shifted_counts[index]} rows`}</title></rect>
                <text x={x + 9} y="135" textAnchor="middle" className="fill-current text-muted-foreground text-[6px]">{index + 1}</text>
              </g>;
            })}
            <line x1="30" y1="122" x2="285" y2="122" stroke="currentColor" strokeOpacity="0.4" />
          </svg>
          <figcaption id="shift-histogram-caption" className="text-center text-[10px] text-muted-foreground">{distribution.feature} bins use quantile edges learned from training rows. PSI: {distribution.psi.toFixed(3)} (0.5 pseudocount; descriptive, no universal threshold) · KS: {distribution.ks_statistic.toFixed(3)} · Wasserstein-1: {distribution.wasserstein1.toFixed(3)} ({distribution.wasserstein1_over_training_std === null ? "training std 0" : `${distribution.wasserstein1_over_training_std.toFixed(3)} training σ`}; exact two-sample distances on the raw feature values, likewise descriptive). Bin edge values and counts are available in the numerical result.</figcaption>
          <details className="mt-2 text-[10px]">
            <summary className="cursor-pointer text-muted-foreground">Inspect training bin edges and measured counts</summary>
            <div className="mt-2 overflow-x-auto">
              <table className="w-full">
                <caption className="sr-only">Training-derived feature bins with baseline and shifted holdout counts.</caption>
                <thead><tr><th scope="col" className="px-1 py-1 text-left">Bin</th><th scope="col" className="px-1 py-1 text-right">Baseline</th><th scope="col" className="px-1 py-1 text-right">Shifted</th></tr></thead>
                <tbody>{distribution.baseline_counts.map((count, index) => {
                  const edges = distribution.training_quantile_edges;
                  const range = index === 0 ? `< ${edges[0]?.toFixed(3) ?? "—"}`
                    : index === distribution.baseline_counts.length - 1 ? `≥ ${edges.at(-1)?.toFixed(3) ?? "—"}`
                      : `≥ ${edges[index - 1]?.toFixed(3) ?? "—"} and < ${edges[index]?.toFixed(3) ?? "—"}`;
                  return <tr key={index}><th scope="row" className="px-1 py-1 text-left font-normal">Bin {index + 1} · {range}</th><td className="px-1 py-1 text-right font-mono">{count}</td><td className="px-1 py-1 text-right font-mono">{distribution.shifted_counts[index]}</td></tr>;
                })}</tbody>
              </table>
            </div>
          </details>
        </figure>}

        {result.shift_kind === "covariate" && standardizedFeatureShift && <p className="rounded-lg border border-border bg-card p-2 text-[10px] text-muted-foreground">Requested perturbation: {result.shift_value?.toFixed(2)} training standard deviations on {result.shift_feature}. The scale is computed from training rows only ({result.shift_scale?.toPrecision(4)}); applied raw-unit change: {result.applied_shift?.toPrecision(4)}. The display projection is not used for this diagnostic.</p>}

        {result.shift_kind === "label" && <p className="rounded-lg border border-border bg-card p-2 text-[10px] text-muted-foreground">Label shift is a seeded bootstrap of baseline holdout examples within each class. It changes class prevalence while reusing observed within-class examples; shifted rows may repeat, so shifted-side Wilson intervals are omitted. This is a controlled demonstration, not an observed production drift estimate.</p>}
        {result.baseline_row_ids.length > 0 && <details className="rounded-lg border border-border p-2 text-[10px]">
          <summary className="cursor-pointer text-muted-foreground">Inspect source row IDs used for each measured score</summary>
          <div className="mt-2 grid gap-3 sm:grid-cols-2">
            <div><h4 className="font-semibold">Baseline holdout</h4><ol className="mt-1 max-h-40 list-decimal overflow-auto pl-5 font-mono">{result.baseline_row_ids.map((rowId, index) => <li key={`${index}-${rowId}`}>{rowId}</li>)}</ol></div>
            <div><h4 className="font-semibold">Shifted sample</h4><ol className="mt-1 max-h-40 list-decimal overflow-auto pl-5 font-mono">{result.shifted_row_ids.map((rowId, index) => <li key={`${index}-${rowId}`}>{rowId}</li>)}</ol></div>
          </div>
          {result.shift_kind === "label" && <p className="mt-2 text-muted-foreground">Repeated IDs reflect bootstrap resampling with replacement.</p>}
        </details>}
        <ul className="list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">{result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>
        <p className="text-[10px] text-muted-foreground">Computed locally with shared Python and the existing classifier factory. Runtime: Pyodide {provenance?.pyodide_version ?? "loading"}, Python {provenance?.python_version ?? "loading"}, scikit-learn {provenance?.scikit_learn_version ?? "loading"}. Core wheel SHA-256: {provenance?.ml_core_sha256 ?? "unavailable"}.</p>
      </>}
    </section>
  );
}
