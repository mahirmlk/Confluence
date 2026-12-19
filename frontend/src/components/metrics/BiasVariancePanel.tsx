"use client";

import React from "react";
import type { BiasVarianceResult, LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";

export function BiasVariancePanel({
  result,
  provenance,
  inputDescription,
  nBootstrap,
  loading,
  error,
  progress,
  onNBootstrapChange,
  onRun,
  onCancel,
}: {
  result: BiasVarianceResult | null;
  provenance: LocalRuntimeProvenance | null;
  inputDescription: string;
  nBootstrap: number;
  loading: boolean;
  error: string;
  progress: string;
  onNBootstrapChange: (value: number) => void;
  onRun: () => void;
  onCancel: () => void;
}) {
  const total = Math.max(result?.mean_refit_brier ?? 0, 1e-12);
  const segment = (value: number) => `${Math.max(0, Math.min(100, (value / total) * 100)).toFixed(2)}%`;
  return (
    <section className="space-y-4" aria-labelledby="bias-variance-title">
      <div>
        <h2 id="bias-variance-title" className="text-sm font-semibold text-foreground">Bias–variance decomposition — local</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          The classifier is refit on bootstrap resamples of an 80% training split and evaluated on the untouched 20% test split. Across refits, the spread of predicted probabilities estimates variance; the squared gap between the refit-mean prediction and the label estimates squared bias. Their sum plus a residual recomposes the mean per-refit Brier score.
        </p>
        <p className="mt-1 text-xs text-muted-foreground">{inputDescription}</p>
      </div>

      <div className="flex flex-wrap items-end gap-2">
        <label className="text-xs text-muted-foreground">
          Bootstrap refits
          <select value={nBootstrap} onChange={(event) => onNBootstrapChange(Number(event.target.value))} className="mt-1 min-h-9 rounded-md border border-border bg-background px-2 text-foreground">
            {[4, 8, 16, 32].map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <button type="button" onClick={onRun} disabled={loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs font-medium text-foreground disabled:opacity-50">
          {loading ? "Decomposing…" : "Run decomposition"}
        </button>
        <button type="button" onClick={onCancel} disabled={!loading} className="min-h-9 rounded-md border border-border bg-background px-3 text-xs text-foreground disabled:opacity-50">
          Cancel
        </button>
      </div>

      {progress && <p className="text-xs text-muted-foreground" role="status" aria-live="polite">{progress}</p>}
      {error && <p className="text-xs text-destructive" role="alert">Bias–variance decomposition unavailable: {error}</p>}

      {result && provenance && (
        <p className="break-all text-[11px] text-muted-foreground">
          {provenance.engine} · seed {provenance.seed} · train {result.n_train} / test {result.n_test} · {result.n_bootstrap} bootstrap refits
        </p>
      )}

      {result && (
        <>
          <dl className="grid gap-2 text-sm sm:grid-cols-2">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Squared bias</dt><dd className="mt-1 font-mono text-lg">{result.bias2.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Variance</dt><dd className="mt-1 font-mono text-lg">{result.variance.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Residual</dt><dd className="mt-1 font-mono text-lg">{result.residual.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean refit Brier</dt><dd className="mt-1 font-mono text-lg">{result.mean_refit_brier.toFixed(4)}</dd></div>
          </dl>

          <figure aria-labelledby="bv-bar-caption">
            <div className="flex h-5 w-full overflow-hidden rounded-md border border-border" role="img" aria-label={`Brier decomposition: squared bias ${result.bias2.toFixed(4)}, variance ${result.variance.toFixed(4)}, residual ${result.residual.toFixed(4)}`}>
              <div style={{ width: segment(result.bias2) }} className="bg-[var(--data-red)]" />
              <div style={{ width: segment(result.variance) }} className="bg-[var(--data-blue)]" />
              <div style={{ width: segment(result.residual) }} className="bg-[var(--data-amber)]" />
            </div>
            <figcaption id="bv-bar-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
              <span><span aria-hidden="true" className="mr-1 inline-block h-2 w-2 rounded-sm bg-[var(--data-red)]" />Bias² {result.bias2.toFixed(4)}</span>
              <span><span aria-hidden="true" className="mr-1 inline-block h-2 w-2 rounded-sm bg-[var(--data-blue)]" />Variance {result.variance.toFixed(4)}</span>
              <span><span aria-hidden="true" className="mr-1 inline-block h-2 w-2 rounded-sm bg-[var(--data-amber)]" />Residual {result.residual.toFixed(4)}{result.residual < 0 ? " (negative: finite-bootstrap covariance; bar segments clamp at zero)" : ""}</span>
            </figcaption>
          </figure>

          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[360px] text-left text-sm">
              <caption className="sr-only">Per-bootstrap refit Brier scores on the untouched test split</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
                <tr><th className="px-3 py-2">Refit</th><th className="px-3 py-2">Test Brier</th></tr>
              </thead>
              <tbody className="divide-y divide-border">
                {result.trials.map((trial) => (
                  <tr key={trial.index}>
                    <th scope="row" className="px-3 py-2 font-medium">{trial.index + 1}</th>
                    <td className="px-3 py-2 font-mono">{trial.test_brier.toFixed(4)}</td>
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
