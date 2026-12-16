"use client";

import React from "react";
import type { LocalRuntimeProvenance, PartialDependenceResult } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 240;
const PAD = { left: 44, right: 12, top: 12, bottom: 30 };

function PdpChart({ result }: { result: PartialDependenceResult }) {
  const allValues = [...result.pdp_values, ...result.ice_curves.flat()];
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

  return (
    <figure aria-labelledby="pdp-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="pdp-title pdp-desc">
          <title id="pdp-title">Partial dependence and ICE curves</title>
          <desc id="pdp-desc">
            Faint lines are individual holdout rows with the selected feature set to each grid value; the bold line is their average (PDP). The vertical axis is {result.score_semantics === "predicted_probability_class_1" ? "predicted probability of class 1" : "decision function score (not a probability)"}.
          </desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {yTicks.map((tick, index) => (
            <g key={index}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(2)}</text>
            </g>
          ))}
          {result.ice_curves.map((curve, index) => (
            <polyline key={index} points={line(curve)} fill="none" stroke="var(--muted-foreground)" strokeWidth="0.8" opacity="0.4" />
          ))}
          <polyline points={line(result.pdp_values)} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          {result.pdp_values.map((value, index) => (
            <circle key={index} cx={toX(result.grid_values[index])} cy={toY(value)} r="3" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" className="transition-opacity duration-150 hover:opacity-70 motion-reduce:transition-none"><title>{`${result.feature} = ${result.grid_values[index].toFixed(4)}, PDP ${value.toFixed(4)}`}</title></circle>
          ))}
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">{result.feature} (training quantiles)</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">{xMin.toFixed(2)}</text>
        </svg>
      </div>
      <figcaption id="pdp-caption" className="mt-2 text-xs text-muted-foreground">
        Bold: PDP (mean over {result.ice_curves.length} holdout rows). Faint: ICE curves per row. Axis: {result.score_semantics === "predicted_probability_class_1" ? "P(class 1)" : "decision score"}.
      </figcaption>
    </figure>
  );
}

export function PartialDependencePanel({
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
  result: PartialDependenceResult | null;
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
  return (
    <section className="space-y-4" aria-labelledby="pdp-title-heading">
      <div>
        <h2 id="pdp-title-heading" className="text-sm font-semibold text-foreground">Partial dependence &amp; ICE — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Fit on train rows, then set the chosen feature to each training-quantile grid value for every holdout row: the bold curve averages those ICE curves. PDP can hide opposing individual curves and may average over unrealistic combinations when features are correlated — read the spread, not just the mean.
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
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Computing…" : "Compute PDP/ICE"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Partial dependence unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · {result.n_train} train / {result.n_test} holdout rows · semantics: {result.score_semantics}
        </p>
      )}

      {result && (
        <>
          <PdpChart result={result} />
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[460px] text-left text-sm">
              <caption className="sr-only">PDP values and ICE spread per grid value</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Grid value</th><th className="px-3 py-2">PDP (mean)</th><th className="px-3 py-2">ICE std</th></tr></thead>
              <tbody className="divide-y divide-border">
                {result.grid_values.map((value, index) => (
                  <tr key={index}>
                    <th scope="row" className="px-3 py-2 font-mono font-medium">{value.toFixed(4)}</th>
                    <td className="px-3 py-2 font-mono">{result.pdp_values[index].toFixed(4)}</td>
                    <td className="px-3 py-2 font-mono">{result.ice_std[index].toFixed(4)}</td>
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
