"use client";

import React from "react";
import type { ActiveLearningResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 220;
const PAD = { left: 44, right: 12, top: 12, bottom: 28 };

function CurveChart({ result }: { result: ActiveLearningResult }) {
  const points = result.curves["uncertainty-margin"] ?? [];
  const randomPoints = result.curves["random"] ?? [];
  if (points.length < 2) return null;
  const maxLabeled = Math.max(...points.map((p) => p.labeled_count), ...randomPoints.map((p) => p.labeled_count));
  const toX = (labeled: number) => PAD.left + (labeled / Math.max(1, maxLabeled)) * (WIDTH - PAD.left - PAD.right);
  const toY = (accuracy: number) => PAD.top + (1 - Math.max(0, Math.min(1, accuracy))) * (HEIGHT - PAD.top - PAD.bottom);
  const line = (rows: typeof points) => rows.map((row) => `${toX(row.labeled_count).toFixed(2)},${toY(row.accuracy).toFixed(2)}`).join(" ");
  return (
    <figure aria-labelledby="al-curve-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="al-curve-title al-curve-desc">
          <title id="al-curve-title">Holdout accuracy versus labeled count for uncertainty and random sampling</title>
          <desc id="al-curve-desc">Two learning curves from the same seeded initial labeled set. Uncertainty sampling queries points nearest the logistic decision boundary; random sampling draws uniformly from the pool. The fixed holdout is never queried.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {[0, 0.5, 1].map((tick) => (
            <g key={tick}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(1)}</text>
            </g>
          ))}
          <polyline points={line(points)} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          <polyline points={line(randomPoints)} fill="none" stroke="var(--data-amber)" strokeWidth="2.5" strokeDasharray="5 3" />
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">{maxLabeled} labeled</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">{result.initial_labeled}</text>
        </svg>
      </div>
      <figcaption id="al-curve-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />uncertainty (margin)</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed" style={{ borderColor: "var(--data-amber)" }} />random</span>
        <span>y: holdout accuracy (never queried)</span>
      </figcaption>
    </figure>
  );
}

export function ActiveLearningPanel({
  result,
  provenance,
  inputDescription,
  initialLabeled,
  batchSize,
  rounds,
  loading,
  error,
  progress,
  onInitialLabeledChange,
  onBatchSizeChange,
  onRoundsChange,
  onRun,
  onCancel,
}: {
  result: ActiveLearningResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  initialLabeled: number;
  batchSize: number;
  rounds: number;
  loading: boolean;
  error: string;
  progress: string;
  onInitialLabeledChange: (value: number) => void;
  onBatchSizeChange: (value: number) => void;
  onRoundsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format = (v: number) => `${v}`) => (
    <label className="text-xs text-muted-foreground">
      {label} <output className="font-mono text-foreground">{format(value)}</output>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-1 w-full accent-[var(--data-blue)]" />
    </label>
  );

  return (
    <section className="space-y-4" aria-labelledby="active-learning-title">
      <div>
        <h2 id="active-learning-title" className="text-sm font-semibold text-foreground">Active learning — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Both strategies start from the identical seeded labeled set and add equal batches: uncertainty sampling queries the pool points nearest the logistic boundary (|p−0.5| smallest), random draws uniformly. Accuracy is measured on a fixed holdout that is never queried — query efficiency is the measured gap between curves, not an assumption.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        {slider("Initial labeled", initialLabeled, 4, 40, 2, onInitialLabeledChange)}
        {slider("Batch per round", batchSize, 2, 32, 2, onBatchSizeChange)}
        {slider("Rounds", rounds, 2, 20, 1, onRoundsChange)}
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Running…" : "Run active-learning curves"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Active learning unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · pool {result.n_pool} · holdout {result.n_test} (never queried)
        </p>
      )}

      {result && (
        <>
          <CurveChart result={result} />
          <dl className="grid gap-2 text-sm sm:grid-cols-2">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final accuracy · uncertainty</dt><dd className="mt-1 font-mono text-lg">{result.final_accuracy["uncertainty-margin"]?.toFixed(4) ?? "—"}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final accuracy · random</dt><dd className="mt-1 font-mono text-lg">{result.final_accuracy["random"]?.toFixed(4) ?? "—"}</dd></div>
          </dl>
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[420px] text-left text-sm">
              <caption className="sr-only">Learning curves per round</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Round</th><th className="px-3 py-2">Labeled</th><th className="px-3 py-2">Uncertainty acc</th><th className="px-3 py-2">Random acc</th></tr></thead>
              <tbody className="divide-y divide-border">
                {(result.curves["uncertainty-margin"] ?? []).map((point, i) => (
                  <tr key={point.round}>
                    <th scope="row" className="px-3 py-2 font-medium">{point.round}</th>
                    <td className="px-3 py-2 font-mono">{point.labeled_count}</td>
                    <td className="px-3 py-2 font-mono">{point.accuracy.toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{result.curves["random"]?.[i]?.accuracy.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-muted-foreground">{result.score_semantics} Uncertainty sampling can underperform when the model class mismatches the data — the curves, not the strategy name, are the evidence.</p>
        </>
      )}
    </section>
  );
}
