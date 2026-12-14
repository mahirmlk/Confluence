"use client";

import React from "react";
import type { AnomalyResult, LocalAnomalyRequest, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

export function AnomalyPanel({
  result,
  provenance,
  inputDescription,
  detector,
  contamination,
  nAnomalies,
  loading,
  error,
  progress,
  onDetectorChange,
  onContaminationChange,
  onNAnomaliesChange,
  onRun,
  onCancel,
}: {
  result: AnomalyResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  detector: LocalAnomalyRequest["detector"];
  contamination: number;
  nAnomalies: number;
  loading: boolean;
  error: string;
  progress: string;
  onDetectorChange: (value: LocalAnomalyRequest["detector"]) => void;
  onContaminationChange: (value: number) => void;
  onNAnomaliesChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format = (v: number) => v.toFixed(2)) => (
    <label className="text-xs text-muted-foreground">
      {label} <output className="font-mono text-foreground">{format(value)}</output>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
    </label>
  );

  return (
    <section className="space-y-4" aria-labelledby="anomaly-title">
      <div>
        <h2 id="anomaly-title" className="text-sm font-semibold text-foreground">Anomaly detection — local (novelty semantics)</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          The detector fits a clean training split only. The holdout mixes untouched normal points with seeded planted anomalies (labeled by construction), and the threshold comes from the training-score quantile — never tuned on the holdout. Labels of the source fixture are ignored; this is one-class/novelty detection, not classification.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <label className="text-xs text-muted-foreground">
          Detector
          <select value={detector} onChange={(event) => onDetectorChange(event.target.value as LocalAnomalyRequest["detector"])} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 text-foreground">
            <option value="isolation-forest">Isolation Forest</option>
            <option value="lof">LOF (novelty)</option>
            <option value="one-class-svm">One-Class SVM</option>
          </select>
        </label>
        {slider("Contamination (train quantile)", contamination, 0.01, 0.4, 0.01, onContaminationChange, (v) => `${Math.round(v * 100)}%`)}
        {slider("Planted anomalies", nAnomalies, 4, 100, 4, onNAnomaliesChange, (v) => `${v}`)}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Run anomaly diagnostic"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Anomaly diagnostic unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · train {result.n_train} clean rows · holdout {result.n_holdout_normal} normal + {result.n_planted_anomalies} planted · threshold {result.threshold.toFixed(3)}
        </p>
      )}

      {result && (
        <>
          <p className="text-xs text-muted-foreground">{result.detector_description} {result.score_semantics}</p>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Precision (planted)</dt><dd className="mt-1 font-mono text-lg">{result.precision.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Recall (planted)</dt><dd className="mt-1 font-mono text-lg">{result.recall.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">F1</dt><dd className="mt-1 font-mono text-lg">{result.f1.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ROC-AUC</dt><dd className="mt-1 font-mono text-lg">{result.roc_auc.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Avg precision</dt><dd className="mt-1 font-mono text-lg">{result.average_precision.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Confusion TP/FP/FN/TN</dt><dd className="mt-1 font-mono text-lg">{result.confusion.tp}/{result.confusion.fp}/{result.confusion.fn}/{result.confusion.tn}</dd></div>
          </dl>
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[460px] text-left text-sm">
              <caption className="sr-only">First holdout rows with planted labels, scores and predictions</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Holdout row</th><th className="px-3 py-2">Planted anomaly</th><th className="px-3 py-2">Score (↑ anomalous)</th><th className="px-3 py-2">Predicted</th></tr></thead>
              <tbody className="divide-y divide-border">
                {result.rows.map((row) => (
                  <tr key={row.index}>
                    <th scope="row" className="px-3 py-2 font-mono font-medium">{row.index}</th>
                    <td className="px-3 py-2">{row.planted_anomaly ? "yes" : "no"}</td>
                    <td className="px-3 py-2 font-mono">{row.score.toFixed(3)}</td>
                    <td className="px-3 py-2">{row.predicted_anomaly ? "anomaly" : "normal"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">
            Planted anomalies are seeded shifted copies of training rows (~3.5σ), so detection here measures ranking quality on constructed outliers — real-world anomaly prevalence and kinds differ. A detector that scores high here can still miss subtle in-distribution faults.
          </p>
        </>
      )}
    </section>
  );
}
