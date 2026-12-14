"use client";

import React from "react";
import type { ImbalanceResult, LocalImbalanceRequest, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 220;
const PAD = { left: 40, right: 12, top: 12, bottom: 28 };

function SweepChart({ result }: { result: ImbalanceResult }) {
  const sweep = result.threshold_sweep;
  if (sweep.length === 0) return null;
  const toX = (threshold: number) => PAD.left + ((threshold - 0.1) / 0.8) * (WIDTH - PAD.left - PAD.right);
  const toY = (value: number) => PAD.top + (1 - Math.max(0, Math.min(1, value))) * (HEIGHT - PAD.top - PAD.bottom);
  const line = (pick: (row: (typeof sweep)[number]) => number) => sweep.map((row) => `${toX(row.threshold).toFixed(2)},${toY(pick(row)).toFixed(2)}`).join(" ");
  return (
    <figure aria-labelledby="sweep-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="sweep-title sweep-desc">
          <title id="sweep-title">Precision, recall and F1 versus classification threshold</title>
          <desc id="sweep-desc">Three curves over threshold 0.1 to 0.9 on the untouched holdout. Raising the threshold trades recall for precision; the cost-optimal point depends on the FN/FP cost ratio, not on accuracy.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {[0, 0.5, 1].map((tick) => (
            <g key={tick}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(1)}</text>
            </g>
          ))}
          <polyline points={line((row) => row.precision)} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          <polyline points={line((row) => row.recall)} fill="none" stroke="var(--data-amber)" strokeWidth="2.5" />
          <polyline points={line((row) => row.f1)} fill="none" stroke="var(--data-purple)" strokeWidth="2.5" strokeDasharray="5 3" />
          <line x1={toX(result.threshold)} x2={toX(result.threshold)} y1={PAD.top} y2={HEIGHT - PAD.bottom} stroke="var(--data-green)" strokeWidth="1.5" strokeDasharray="3 3" />
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">threshold</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">0.1</text>
        </svg>
      </div>
      <figcaption id="sweep-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />precision</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-amber)" }} />recall</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed" style={{ borderColor: "var(--data-purple)" }} />F1</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t border-dashed" style={{ borderColor: "var(--data-green)" }} />chosen threshold {result.threshold.toFixed(2)}</span>
      </figcaption>
    </figure>
  );
}

export function ImbalancePanel({
  result,
  provenance,
  inputDescription,
  targetPrevalence,
  resampling,
  classWeight,
  threshold,
  costFalsePositive,
  costFalseNegative,
  loading,
  error,
  progress,
  onTargetPrevalenceChange,
  onResamplingChange,
  onClassWeightChange,
  onThresholdChange,
  onCostFalsePositiveChange,
  onCostFalseNegativeChange,
  onRun,
  onCancel,
}: {
  result: ImbalanceResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  targetPrevalence: number;
  resampling: LocalImbalanceRequest["resampling"];
  classWeight: "balanced" | null;
  threshold: number;
  costFalsePositive: number;
  costFalseNegative: number;
  loading: boolean;
  error: string;
  progress: string;
  onTargetPrevalenceChange: (value: number) => void;
  onResamplingChange: (value: LocalImbalanceRequest["resampling"]) => void;
  onClassWeightChange: (value: "balanced" | null) => void;
  onThresholdChange: (value: number) => void;
  onCostFalsePositiveChange: (value: number) => void;
  onCostFalseNegativeChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const metrics = result?.metrics_at_threshold;
  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format = (v: number) => v.toFixed(2)) => (
    <label className="text-xs text-muted-foreground">
      {label} <output className="font-mono text-foreground">{format(value)}</output>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
    </label>
  );

  return (
    <section className="space-y-4" aria-labelledby="imbalance-title">
      <div>
        <h2 id="imbalance-title" className="text-sm font-semibold text-foreground">Class imbalance — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Adjust training prevalence and resampling (training rows only — the holdout is never resampled), then sweep the decision threshold with precision/recall/F1, PR/ROC areas and an explicit FN/FP cost. Accuracy alone hides the failure mode here: watch recall collapse as prevalence drops.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        {slider("Target train prevalence", targetPrevalence, 0.05, 0.95, 0.05, onTargetPrevalenceChange, (v) => `${Math.round(v * 100)}%`)}
        {slider("Decision threshold", threshold, 0.05, 0.95, 0.05, onThresholdChange)}
        {slider("Cost per false positive", costFalsePositive, 0.5, 10, 0.5, onCostFalsePositiveChange, (v) => v.toFixed(1))}
        {slider("Cost per false negative", costFalseNegative, 0.5, 10, 0.5, onCostFalseNegativeChange, (v) => v.toFixed(1))}
        <label className="text-xs text-muted-foreground">
          Resampling (train only)
          <select value={resampling} onChange={(event) => onResamplingChange(event.target.value as LocalImbalanceRequest["resampling"])} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="none">None</option>
            <option value="undersample-majority">Undersample majority</option>
            <option value="oversample-minority">Oversample minority</option>
          </select>
        </label>
        <label className="text-xs text-muted-foreground">
          Class weight
          <select value={classWeight ?? "none"} onChange={(event) => onClassWeightChange(event.target.value === "balanced" ? "balanced" : null)} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="none">None</option>
            <option value="balanced">Balanced</option>
          </select>
        </label>
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Run imbalance diagnostic"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Imbalance diagnostic unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · train {result.n_train_original} → {result.n_train_adjusted} rows (prevalence {result.original_train_prevalence.toFixed(3)} → {result.adjusted_train_prevalence.toFixed(3)}) · holdout prevalence {result.test_prevalence.toFixed(3)} untouched
        </p>
      )}

      {result && metrics && (
        <>
          <SweepChart result={result} />
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Precision @ threshold</dt><dd className="mt-1 font-mono text-lg">{metrics.precision.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Recall @ threshold</dt><dd className="mt-1 font-mono text-lg">{metrics.recall.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">F1 @ threshold</dt><dd className="mt-1 font-mono text-lg">{metrics.f1.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">PR-AUC (avg precision)</dt><dd className="mt-1 font-mono text-lg">{result.pr_auc_average_precision === null ? "unavailable" : result.pr_auc_average_precision.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ROC-AUC</dt><dd className="mt-1 font-mono text-lg">{result.roc_auc === null ? "unavailable" : result.roc_auc.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Cost (total / per sample)</dt><dd className="mt-1 font-mono text-lg">{metrics.cost_total.toFixed(1)} / {metrics.cost_per_sample.toFixed(3)}</dd></div>
          </dl>
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[460px] text-left text-sm">
              <caption className="sr-only">Confusion matrix at chosen threshold and baseline comparison</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Confusion (holdout)</th><th className="px-3 py-2">Predicted −</th><th className="px-3 py-2">Predicted +</th></tr></thead>
              <tbody className="divide-y divide-border">
                <tr><th scope="row" className="px-3 py-2 font-medium">Actual −</th><td className="px-3 py-2 font-mono">{metrics.confusion_matrix[0][0]}</td><td className="px-3 py-2 font-mono">{metrics.confusion_matrix[0][1]}</td></tr>
                <tr><th scope="row" className="px-3 py-2 font-medium">Actual +</th><td className="px-3 py-2 font-mono">{metrics.confusion_matrix[1][0]}</td><td className="px-3 py-2 font-mono">{metrics.confusion_matrix[1][1]}</td></tr>
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">
            Baseline (no adjustment, threshold 0.5): precision {result.baseline.metrics.precision.toFixed(4)}, recall {result.baseline.metrics.recall.toFixed(4)}, F1 {result.baseline.metrics.f1.toFixed(4)}, cost {result.baseline.metrics.cost_total.toFixed(1)}. Accuracy is deliberately not the headline — recall and cost expose the imbalance failure accuracy hides.
          </p>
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
