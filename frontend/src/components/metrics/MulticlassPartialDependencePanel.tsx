"use client";

import React, { useState } from "react";
import type { LocalRuntimeProvenance, MulticlassPartialDependenceResult } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 240;
const PAD = { left: 44, right: 12, top: 12, bottom: 30 };

function PdpChart({ result, classIndex }: { result: MulticlassPartialDependenceResult; classIndex: number }) {
  const entry = result.per_class[classIndex];
  if (!entry) return null;
  const allValues = [...entry.pdp_values, ...entry.ice_curves.flat()];
  const finiteValues = allValues.filter((value) => Number.isFinite(value));
  const rawMin = Math.min(...finiteValues, 0);
  const rawMax = Math.max(...finiteValues, 1);
  const span = Math.max(rawMax - rawMin, 1e-9);
  const yMin = rawMin - span * 0.08;
  const yMax = rawMax + span * 0.08;
  const xMin = Math.min(...result.grid_values);
  const xMax = Math.max(...result.grid_values);
  const xSpan = Math.max(xMax - xMin, 1e-9);
  const toX = (value: number) => PAD.left + ((value - xMin) / xSpan) * (WIDTH - PAD.left - PAD.right);
  const toY = (value: number) => PAD.top + (1 - (value - yMin) / (yMax - yMin)) * (HEIGHT - PAD.top - PAD.bottom);
  const line = (values: number[]) => result.grid_values.map((gridValue, index) => `${toX(gridValue).toFixed(2)},${toY(values[index]).toFixed(2)}`).join(" ");
  const yTicks = [yMin + (yMax - yMin) * 0.25, (yMin + yMax) / 2, yMin + (yMax - yMin) * 0.75];
  const axisLabel = result.score_semantics === "predicted_probability_per_class"
    ? `predicted probability of class ${entry.class_label}`
    : "decision function score per class (not a probability)";

  return (
    <figure aria-labelledby="multiclass-pdp-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="multiclass-pdp-title multiclass-pdp-desc">
          <title id="multiclass-pdp-title">Per-class partial dependence and ICE curves for class {entry.class_label}</title>
          <desc id="multiclass-pdp-desc">
            Faint lines are individual holdout rows with the selected feature set to each grid value; the bold line is their average (PDP) for class {entry.class_label}. The vertical axis is {axisLabel}.
          </desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {yTicks.map((tick, index) => (
            <g key={index}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(2)}</text>
            </g>
          ))}
          {entry.ice_curves.map((curve, index) => (
            <polyline key={index} points={line(curve)} fill="none" stroke="var(--muted-foreground)" strokeWidth="0.8" opacity="0.4" />
          ))}
          <polyline points={line(entry.pdp_values)} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          {entry.pdp_values.map((value, index) => (
            <circle key={index} cx={toX(result.grid_values[index])} cy={toY(value)} r="3" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" className="transition-opacity duration-150 hover:opacity-70 motion-reduce:transition-none"><title>{`${result.feature} = ${result.grid_values[index].toFixed(4)}, PDP class ${entry.class_label} ${value.toFixed(4)}`}</title></circle>
          ))}
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">{result.feature} (training quantiles)</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">{xMin.toFixed(2)}</text>
        </svg>
      </div>
      <figcaption id="multiclass-pdp-caption" className="mt-2 text-xs text-muted-foreground">
        Bold: PDP for class {entry.class_label} (mean over {entry.ice_curves.length} holdout rows). Faint: ICE curves per row. Axis: {result.score_semantics === "predicted_probability_per_class" ? `P(class ${entry.class_label})` : "decision score"}.
        {result.score_semantics === "predicted_probability_per_class" ? " Per-class PDPs sum to 1 at every grid point." : ""}
      </figcaption>
    </figure>
  );
}

export function MulticlassPartialDependencePanel({
  result,
  provenance,
  inputDescription,
  feature,
  gridPoints,
  loading,
  error,
  progress,
  onFeatureChange,
  onGridPointsChange,
  onRun,
  onCancel,
}: {
  result: MulticlassPartialDependenceResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  feature: number;
  gridPoints: number;
  loading: boolean;
  error: string;
  progress: string;
  onFeatureChange: (value: number) => void;
  onGridPointsChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const [classIndex, setClassIndex] = useState(0);
  const shownClass = result ? Math.min(classIndex, result.classes.length - 1) : 0;
  const entry = result ? result.per_class[shownClass] : null;

  return (
    <section className="space-y-4" aria-labelledby="multiclass-pdp-heading">
      <div>
        <h2 id="multiclass-pdp-heading" className="text-sm font-semibold text-foreground">Multiclass partial dependence &amp; ICE - local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Fit on train rows, then set the chosen feature to each training-quantile grid value for every holdout row: per class, the bold curve averages those ICE curves. PDP can hide opposing individual curves and may average over unrealistic combinations when features are correlated — read the spread, not just the mean.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-muted-foreground">
          Feature
          <select value={feature} onChange={(event) => onFeatureChange(Number(event.target.value))} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            <option value={0}>Feature 1</option>
            <option value={1}>Feature 2</option>
          </select>
        </label>
        <label className="text-xs text-muted-foreground">
          Grid points
          <select value={gridPoints} onChange={(event) => onGridPointsChange(Number(event.target.value))} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            {[5, 10, 20].map((value) => <option key={value} value={value}>{value} points</option>)}
          </select>
        </label>
        {result && (
          <label className="text-xs text-muted-foreground">
            Class
            <select aria-label="PDP class" value={shownClass} onChange={(event) => setClassIndex(Number(event.target.value))} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
              {result.classes.map((label, index) => (
                <option key={label} value={index}>class {label}</option>
              ))}
            </select>
          </label>
        )}
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Computing…" : "Compute multiclass PDP/ICE"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Multiclass partial dependence unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · {result.n_train} train / {result.n_test} holdout rows · semantics: {result.score_semantics}
        </p>
      )}

      {result && entry && (
        <>
          <PdpChart result={result} classIndex={shownClass} />
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[460px] text-left text-sm">
              <caption className="sr-only">Per-class PDP values and ICE spread per grid value (class {entry.class_label})</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Grid value</th><th className="px-3 py-2">PDP class {entry.class_label} (mean)</th><th className="px-3 py-2">ICE std</th></tr></thead>
              <tbody className="divide-y divide-border">
                {result.grid_values.map((value, index) => (
                  <tr key={index}>
                    <th scope="row" className="px-3 py-2 font-mono font-medium">{value.toFixed(4)}</th>
                    <td className="px-3 py-2 font-mono">{entry.pdp_values[index].toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{entry.ice_std[index].toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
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
