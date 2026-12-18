"use client";

import React from "react";
import type { HyperparameterGridResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 170;
const PAD = { left: 40, right: 12, top: 12, bottom: 28 };

function MarginalChart({ result, paramName }: { result: HyperparameterGridResult; paramName: string }) {
  const values = result.param_values[paramName] ?? [];
  const means = values.map((value) => {
    const scores = result.trials
      .filter((trial) => trial.params[paramName] === value)
      .map((trial) => trial.validation_score);
    return scores.length ? scores.reduce((sum, score) => sum + score, 0) / scores.length : null;
  });
  const plotted = values.map((value, index) => ({ value, index, mean: means[index] })).filter((point) => point.mean !== null);
  if (plotted.length < 2) return null;
  const scores = plotted.map((point) => point.mean as number);
  const logScale = values.every((value) => value > 0) && Math.max(...values) / Math.min(...values) >= 20;
  const coord = (value: number, index: number) => (logScale
    ? (Math.log10(value) - Math.log10(values[0])) / Math.max(Math.log10(values[values.length - 1]) - Math.log10(values[0]), 1e-12)
    : values.length > 1 ? index / (values.length - 1) : 0.5);
  const toX = (value: number, index: number) => PAD.left + coord(value, index) * (WIDTH - PAD.left - PAD.right);
  const minScore = Math.min(...scores, 0);
  const maxScore = Math.max(...scores, 1);
  const span = Math.max(maxScore - minScore, 1e-9);
  const toY = (score: number) => PAD.top + (1 - (score - minScore) / span) * (HEIGHT - PAD.top - PAD.bottom);
  const line = plotted.map((point) => `${toX(point.value, point.index).toFixed(2)},${toY(point.mean as number).toFixed(2)}`).join(" ");
  const bestValue = result.best_params[paramName];
  const bestPoint = plotted.find((point) => point.value === bestValue);
  return (
    <figure aria-labelledby={`marginal-${paramName}-caption`}>
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby={`marginal-${paramName}-title`}>
          <title id={`marginal-${paramName}-title`}>Mean validation {result.scoring} versus {paramName}, averaged over the other grid parameters</title>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {[minScore, (minScore + maxScore) / 2, maxScore].map((tick, index) => (
            <g key={index}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(2)}</text>
            </g>
          ))}
          <polyline points={line} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          {plotted.map((point) => (
            <circle key={point.value} cx={toX(point.value, point.index)} cy={toY(point.mean as number)} r="3.5" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1"><title>{`${paramName} = ${point.value}, mean validation ${result.scoring} ${(point.mean as number).toFixed(4)}`}</title></circle>
          ))}
          {bestPoint && <circle cx={toX(bestPoint.value, bestPoint.index)} cy={toY(bestPoint.mean as number)} r="8" fill="none" stroke="var(--data-green)" strokeWidth="2" pointerEvents="none" />}
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">{paramName}{logScale ? " (log scale)" : ""}</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">{values[0]}</text>
        </svg>
      </div>
      <figcaption id={`marginal-${paramName}-caption`} className="mt-2 text-xs text-muted-foreground">
        Mean validation {result.scoring} per {paramName} value (averaged over the other parameters).
        {bestPoint ? ` Ring marks the value in the selected combination (${bestValue}).` : ""}
      </figcaption>
    </figure>
  );
}

export function HyperparameterGridSearchPanel({
  result,
  provenance,
  inputDescription,
  tunableParams,
  paramNameA,
  paramNameB,
  candidatesAText,
  candidatesBText,
  scoring,
  loading,
  error,
  progress,
  onParamNameAChange,
  onParamNameBChange,
  onCandidatesAChange,
  onCandidatesBChange,
  onScoringChange,
  onRun,
  onCancel,
}: {
  result: HyperparameterGridResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  tunableParams: string[];
  paramNameA: string;
  paramNameB: string;
  candidatesAText: string;
  candidatesBText: string;
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  loading: boolean;
  error: string;
  progress: string;
  onParamNameAChange: (value: string) => void;
  onParamNameBChange: (value: string) => void;
  onCandidatesAChange: (value: string) => void;
  onCandidatesBChange: (value: string) => void;
  onScoringChange: (value: "accuracy" | "balanced_accuracy" | "f1_macro") => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const paramSelect = (label: string, value: string, onChange: (next: string) => void) => (
    <label className="text-xs text-muted-foreground">
      {label}
      <select value={value} onChange={(event) => onChange(event.target.value)} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
        {tunableParams.map((param) => <option key={param} value={param}>{param}</option>)}
      </select>
    </label>
  );
  const candidatesInput = (label: string, value: string, onChange: (next: string) => void) => (
    <label className="min-w-[160px] flex-1 text-xs text-muted-foreground">
      {label} (comma-separated, 2–8 distinct numbers)
      <input type="text" value={value} onChange={(event) => onChange(event.target.value)} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 font-mono text-foreground" />
    </label>
  );
  return (
    <section className="space-y-4" aria-labelledby="hp-grid-title">
      <div>
        <h2 id="hp-grid-title" className="text-sm font-semibold text-foreground">Hyperparameter grid search — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Sweep two parameters over every listed combination (at most 24 fits): each trial fits the same 60% training split and is scored on the same 20% validation split, so interactions inside the grid are explored. The winner is refit on train+validation and scored once on the untouched 20% test split — selection never sees the test data.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        {paramSelect("Parameter 1", paramNameA, onParamNameAChange)}
        {candidatesInput("Candidates for parameter 1", candidatesAText, onCandidatesAChange)}
        {paramSelect("Parameter 2", paramNameB, onParamNameBChange)}
        {candidatesInput("Candidates for parameter 2", candidatesBText, onCandidatesBChange)}
        <label className="text-xs text-muted-foreground">
          Validation score
          <select value={scoring} onChange={(event) => onScoringChange(event.target.value as typeof scoring)} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            <option value="accuracy">Accuracy</option>
            <option value="balanced_accuracy">Balanced accuracy</option>
            <option value="f1_macro">Macro F1</option>
          </select>
        </label>
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Searching…" : "Run grid search"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Hyperparameter grid search unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · splits train {result.n_train} / validation {result.n_validation} / test {result.n_test} · {result.trials.length} combinations
        </p>
      )}

      {result && (
        <>
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Selected combination</dt><dd className="mt-1 font-mono text-base">{result.param_names.map((name) => `${name} = ${result.best_params[name]}`).join(" · ")}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Best validation {result.scoring}</dt><dd className="mt-1 font-mono text-lg">{result.best_validation_score.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test accuracy (refit)</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.accuracy.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test balanced accuracy</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.balanced_accuracy.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test macro F1</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.f1_macro.toFixed(4)}</dd></div>
          </dl>
          {result.param_names.map((name) => <MarginalChart key={name} result={result} paramName={name} />)}
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[460px] text-left text-sm">
              <caption className="sr-only">All hyperparameter grid trials with validation scores</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
                <tr>
                  <th className="px-3 py-2">Trial</th>
                  {result.param_names.map((name) => <th key={name} className="px-3 py-2">{name}</th>)}
                  <th className="px-3 py-2">Validation {result.scoring}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {result.trials.map((trial) => (
                  <tr key={trial.index} className={trial.index === result.best_index ? "bg-secondary/70" : undefined}>
                    <th scope="row" className="px-3 py-2 font-medium">{trial.index + 1}{trial.index === result.best_index ? " · selected" : ""}</th>
                    {result.param_names.map((name) => <td key={name} className="px-3 py-2 font-mono">{trial.params[name]}</td>)}
                    <td className="px-3 py-2 font-mono">{trial.validation_score.toFixed(4)}</td>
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
