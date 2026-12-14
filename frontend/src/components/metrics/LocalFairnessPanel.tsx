"use client";

import React from "react";
import type { LocalFairnessResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";
import { summarizeFairnessHoldout, type ProportionWithWilsonInterval } from "@confluence/compute-core/fairness-metrics";

function formatRate(rate: ProportionWithWilsonInterval): string {
  if (rate.value === null || !rate.interval) return "Unavailable (empty denominator)";
  return `${(rate.value * 100).toFixed(1)}% · 95% Wilson ${(rate.interval.lower * 100).toFixed(1)}–${(rate.interval.upper * 100).toFixed(1)}%`;
}

export function LocalFairnessPanel({
  result,
  provenance,
  inputDescription,
  featureNames,
  feature,
  quantile,
  loading,
  error,
  progress,
  onFeatureChange,
  onQuantileChange,
  onRun,
  onCancel,
}: {
  result: LocalFairnessResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  featureNames: string[];
  feature: number;
  quantile: number;
  loading: boolean;
  error: string;
  progress: string;
  onFeatureChange: (value: number) => void;
  onQuantileChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const [threshold, setThreshold] = React.useState(0.5);
  const summary = result ? summarizeFairnessHoldout(result.holdout_scores, threshold) : null;

  return (
    <section className="space-y-4" aria-labelledby="local-fairness-title">
      <div>
        <h2 id="local-fairness-title" className="text-sm font-semibold text-foreground">Exploratory group metrics · local</h2>
        <p className="mt-1 text-xs text-muted-foreground">Choose a feature and empirical cutoff to define two exploratory slices in {inputDescription}. The grouping feature is not inferred to be sensitive and is not used as a protected attribute. Its cutoff is determined from training rows; all group rates use the separate stratified holdout.</p>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <label className="text-xs text-muted-foreground">
          Slice by feature
          <select value={feature} onChange={(event) => onFeatureChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {featureNames.map((name, index) => <option key={`${index}-${name}`} value={index}>{name}</option>)}
          </select>
        </label>
        <label className="text-xs text-muted-foreground">
          Cutoff quantile
          <select value={quantile} onChange={(event) => onQuantileChange(Number(event.target.value))} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            {[0.25, 0.35, 0.5, 0.65, 0.75].map((value) => <option key={value} value={value}>{Math.round(value * 100)}th percentile</option>)}
          </select>
        </label>
      </div>

      <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">
        {loading ? "Computing locally…" : result ? "Recompute subgroup holdout" : "Compute subgroup metrics"}
      </button>
      {loading && <><button type="button" onClick={onCancel} className="ml-2 min-h-9 rounded-md border border-border px-3 py-2 text-xs">Cancel</button><p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress || "Fitting on training rows and measuring the holdout…"}</p></>}
      {error && <p className="text-xs text-destructive" role="alert">Local subgroup analysis failed: {error}</p>}
      {result && (result.group_feature_index !== feature || result.group_quantile !== quantile) && <p className="text-xs text-muted-foreground" role="status">Group controls changed. The displayed result uses {result.group_feature} at its {Math.round(result.group_quantile * 100)}th percentile; recompute to apply the current selection.</p>}

      {result && summary && <>
        <dl className="grid grid-cols-2 gap-2 text-[10px]">
          <div className="rounded-lg border border-border bg-card p-2"><dt className="text-muted-foreground">Training / holdout rows</dt><dd className="mt-1 font-mono font-semibold">{result.n_train} / {result.n_test}</dd></div>
          <div className="rounded-lg border border-border bg-card p-2"><dt className="text-muted-foreground">Feature cutoff</dt><dd className="mt-1 font-mono font-semibold">{result.group_feature} ≥ {result.group_cutoff.toFixed(3)}</dd></div>
        </dl>

        <div className="space-y-2 rounded-lg border border-border p-3" aria-labelledby="fairness-threshold-title">
          <h3 id="fairness-threshold-title" className="text-xs font-semibold">Decision threshold · same holdout</h3>
          <label className="block text-xs text-muted-foreground" htmlFor="fairness-threshold">Predict positive when class {result.positive_class} score ≥ <span className="font-mono text-foreground">{threshold.toFixed(2)}</span></label>
          <input id="fairness-threshold" type="range" min="0" max="1" step="0.01" value={threshold} onChange={(event) => setThreshold(Number(event.target.value))} className="w-full accent-primary" aria-valuetext={threshold.toFixed(2)} />
          <p className="text-[10px] text-muted-foreground">Rates below are recalculated from measured holdout scores; no threshold is optimized.</p>
        </div>

        <div className="overflow-x-auto rounded-lg border border-border p-2">
          <table className="w-full text-[9px]">
            <caption className="sr-only">Measured group counts and rates with 95 percent Wilson score intervals when denominators are non-empty.</caption>
            <thead><tr><th scope="col" className="px-1 py-1 text-left">Feature slice</th><th scope="col" className="px-1 py-1 text-right">Train / holdout / actual+ / predicted+</th><th scope="col" className="px-1 py-1 text-right">Selection</th><th scope="col" className="px-1 py-1 text-right">TPR</th><th scope="col" className="px-1 py-1 text-right">FPR</th><th scope="col" className="px-1 py-1 text-right">Precision</th><th scope="col" className="px-1 py-1 text-right">Accuracy</th></tr></thead>
            <tbody>{summary.groups.map((group) => <tr key={group.group_code}>
              <th scope="row" className="px-1 py-2 text-left font-medium">{result.group_labels[group.group_code]}</th>
              <td className="px-1 py-2 text-right font-mono">{result.group_train_counts[group.group_code]} / {group.count} / {group.actual_positive} / {group.predicted_positive}</td>
              <td className="px-1 py-2 text-right font-mono">{formatRate(group.selection_rate)}</td>
              <td className="px-1 py-2 text-right font-mono">{formatRate(group.true_positive_rate)}</td>
              <td className="px-1 py-2 text-right font-mono">{formatRate(group.false_positive_rate)}</td>
              <td className="px-1 py-2 text-right font-mono">{formatRate(group.precision)}</td>
              <td className="px-1 py-2 text-right font-mono">{formatRate(group.accuracy)}</td>
            </tr>)}</tbody>
          </table>
        </div>

        <figure className="rounded-lg border border-border bg-card p-2" aria-labelledby="selection-rate-caption">
          <svg viewBox="0 0 240 100" className="mx-auto w-full max-w-[250px]" role="img" aria-label={`Measured selection rates by feature slice at threshold ${threshold.toFixed(2)} with 95 percent Wilson intervals.`}>
            {[0, 0.5, 1].map((tick) => <g key={tick} className="fill-current text-muted-foreground text-[8px]"><text x={32 + tick * 180} y="94" textAnchor="middle">{tick.toFixed(1)}</text><line x1={32 + tick * 180} y1="10" x2={32 + tick * 180} y2="78" stroke="currentColor" strokeOpacity="0.12" /></g>)}
            {summary.groups.map((group, index) => {
              const rate = group.selection_rate;
              if (rate.value === null || !rate.interval) return <text key={group.group_code} x="120" y={34 + index * 32} textAnchor="middle" className="fill-current text-muted-foreground text-[8px]">{result.group_labels[group.group_code]}: unavailable</text>;
              const y = 30 + index * 32;
              const start = 32 + rate.interval.lower * 180;
              const end = 32 + rate.interval.upper * 180;
              const measured = 32 + rate.value * 180;
              return <g key={group.group_code}><text x="29" y={y + 3} textAnchor="end" className="fill-current text-muted-foreground text-[7px]">{group.group_code === 0 ? "G0" : "G1"}</text><line x1={start} y1={y} x2={end} y2={y} stroke="currentColor" strokeWidth="2" /><circle cx={measured} cy={y} r="4" className="fill-primary stroke-background" strokeWidth="1.5"><title>{`${result.group_labels[group.group_code]} selection rate ${(rate.value * 100).toFixed(1)}%, 95% Wilson interval ${(rate.interval.lower * 100).toFixed(1)}% to ${(rate.interval.upper * 100).toFixed(1)}%`}</title></circle></g>;
            })}
            <text x="122" y="8" textAnchor="middle" className="fill-current text-muted-foreground text-[8px]">Selection rate with 95% Wilson interval</text>
          </svg>
          <figcaption id="selection-rate-caption" className="text-center text-[10px] text-muted-foreground">Intervals describe binomial sampling uncertainty per group; they are not a significance test or a claim of fairness.</figcaption>
        </figure>

        <p className="text-[10px] text-muted-foreground">Selection-rate difference (slice 1 − slice 0): {summary.selection_rate_difference === null ? "unavailable" : `${(summary.selection_rate_difference * 100).toFixed(1)} percentage points`} · threshold {threshold.toFixed(2)} · seed {result.random_state} · {result.test_fraction * 100}% stratified holdout.</p>
        <ul className="list-disc space-y-1 pl-4 text-[10px] text-muted-foreground">{result.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>
        <p className="text-[10px] text-muted-foreground">Computed locally with shared Python and the existing classifier factory. Runtime: Pyodide {provenance?.pyodide_version ?? "loading"}, Python {provenance?.python_version ?? "loading"}, scikit-learn {provenance?.scikit_learn_version ?? "loading"}. Core wheel SHA-256: {provenance?.ml_core_sha256 ?? "unavailable"}.</p>
      </>}
    </section>
  );
}
