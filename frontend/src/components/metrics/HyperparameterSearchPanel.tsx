"use client";

import React from "react";
import type { HyperparameterSearchResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

const WIDTH = 520;
const HEIGHT = 220;
const PAD = { left: 40, right: 12, top: 12, bottom: 28 };

function TraceChart({ result }: { result: HyperparameterSearchResult }) {
  const values = result.trials.map((trial) => trial.value);
  const scores = result.trials.map((trial) => trial.validation_score);
  const logScale = values.every((value) => value > 0) && Math.max(...values) / Math.min(...values) >= 20;
  const coord = (value: number, index: number) => (logScale
    ? (Math.log10(value) - Math.log10(values[0])) / Math.max(Math.log10(values[values.length - 1]) - Math.log10(values[0]), 1e-12)
    : values.length > 1 ? index / (values.length - 1) : 0.5);
  const toX = (value: number, index: number) => PAD.left + coord(value, index) * (WIDTH - PAD.left - PAD.right);
  const minScore = Math.min(...scores, 0);
  const maxScore = Math.max(...scores, 1);
  const span = Math.max(maxScore - minScore, 1e-9);
  const toY = (score: number) => PAD.top + (1 - (score - minScore) / span) * (HEIGHT - PAD.top - PAD.bottom);
  const line = result.trials.map((trial, index) => `${toX(trial.value, index).toFixed(2)},${toY(trial.validation_score).toFixed(2)}`).join(" ");
  const best = result.trials[result.best_index];
  return (
    <figure aria-labelledby="trace-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background">
        <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="trace-title trace-desc">
          <title id="trace-title">Validation score versus {result.param_name}</title>
          <desc id="trace-desc">Each point is one candidate fitted on the training split and scored on validation. The green ring marks the selected best candidate; test metrics are reported separately after refitting.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {[minScore, (minScore + maxScore) / 2, maxScore].map((tick, index) => (
            <g key={index}>
              <line x1={PAD.left} x2={WIDTH - PAD.right} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.12" />
              <text x={PAD.left - 6} y={toY(tick) + 4} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick.toFixed(2)}</text>
            </g>
          ))}
          <polyline points={line} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
          {result.trials.map((trial, index) => (
            <circle key={index} cx={toX(trial.value, index)} cy={toY(trial.validation_score)} r="3.5" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" className="transition-opacity duration-150 hover:opacity-70 motion-reduce:transition-none"><title>{`${result.param_name} = ${trial.value}, validation ${result.scoring} ${trial.validation_score.toFixed(4)}`}</title></circle>
          ))}
          {best && <circle cx={toX(best.value, result.best_index)} cy={toY(best.validation_score)} r="8" fill="none" stroke="var(--data-green)" strokeWidth="2" pointerEvents="none" />}
          <text x={WIDTH - PAD.right} y={HEIGHT - 8} textAnchor="end" className="fill-muted-foreground" fontSize="10">{result.param_name}{logScale ? " (log scale)" : ""}</text>
          <text x={PAD.left} y={HEIGHT - 8} className="fill-muted-foreground" fontSize="10">{values[0]}</text>
        </svg>
      </div>
      <figcaption id="trace-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>Validation {result.scoring} per candidate</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full border-2" style={{ borderColor: "var(--data-green)" }} />selected best: {result.param_name} = {result.best_value}</span>
        <span>Test metrics below come from refitting the winner — the test split never selected it.</span>
      </figcaption>
    </figure>
  );
}

export function HyperparameterSearchPanel({
  result,
  provenance,
  inputDescription,
  tunableParams,
  paramName,
  candidatesText,
  scoring,
  loading,
  error,
  progress,
  onParamNameChange,
  onCandidatesChange,
  onScoringChange,
  onRun,
  onCancel,
}: {
  result: HyperparameterSearchResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  tunableParams: string[];
  paramName: string;
  candidatesText: string;
  scoring: "accuracy" | "balanced_accuracy" | "f1_macro";
  loading: boolean;
  error: string;
  progress: string;
  onParamNameChange: (value: string) => void;
  onCandidatesChange: (value: string) => void;
  onScoringChange: (value: "accuracy" | "balanced_accuracy" | "f1_macro") => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  return (
    <section className="space-y-4" aria-labelledby="hp-search-title">
      <div>
        <h2 id="hp-search-title" className="text-sm font-semibold text-foreground">Hyperparameter search — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Sweep one parameter over the listed candidates: every trial fits the same 60% training split and is scored on the same 20% validation split. The winner is refit on train+validation and scored once on the untouched 20% test split — selection never sees the test data.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-muted-foreground">
          Parameter
          <select value={paramName} onChange={(event) => onParamNameChange(event.target.value)} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            {tunableParams.map((param) => <option key={param} value={param}>{param}</option>)}
          </select>
        </label>
        <label className="min-w-[200px] flex-1 text-xs text-muted-foreground">
          Candidates (comma-separated, 2–12 distinct numbers)
          <input type="text" value={candidatesText} onChange={(event) => onCandidatesChange(event.target.value)} className="mt-1 min-h-9 w-full rounded-md border border-border bg-background px-2 font-mono text-foreground" />
        </label>
        <label className="text-xs text-muted-foreground">
          Validation score
          <select value={scoring} onChange={(event) => onScoringChange(event.target.value as typeof scoring)} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            <option value="accuracy">Accuracy</option>
            <option value="balanced_accuracy">Balanced accuracy</option>
            <option value="f1_macro">Macro F1</option>
          </select>
        </label>
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Searching…" : "Run search"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Hyperparameter search unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · splits train {result.n_train} / validation {result.n_validation} / test {result.n_test}
        </p>
      )}

      {result && (
        <>
          <TraceChart result={result} />
          <dl className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Selected {result.param_name}</dt><dd className="mt-1 font-mono text-lg">{result.best_value}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Best validation {result.scoring}</dt><dd className="mt-1 font-mono text-lg">{result.best_validation_score.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test accuracy (refit)</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.accuracy.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test balanced accuracy</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.balanced_accuracy.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Test macro F1</dt><dd className="mt-1 font-mono text-lg">{result.test_metrics_refit.f1_macro.toFixed(4)}</dd></div>
          </dl>
          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[420px] text-left text-sm">
              <caption className="sr-only">All hyperparameter trials with validation scores</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Trial</th><th className="px-3 py-2">{result.param_name}</th><th className="px-3 py-2">Validation {result.scoring}</th></tr></thead>
              <tbody className="divide-y divide-border">
                {result.trials.map((trial) => (
                  <tr key={trial.index} className={trial.index === result.best_index ? "bg-secondary/70" : undefined}>
                    <th scope="row" className="px-3 py-2 font-medium">{trial.index + 1}{trial.index === result.best_index ? " · selected" : ""}</th>
                    <td className="px-3 py-2 font-mono">{trial.value}</td>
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
