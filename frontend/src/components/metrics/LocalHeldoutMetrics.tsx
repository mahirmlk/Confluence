"use client";

import React from "react";
import type { ModelAutopsyResponse } from "@confluence/api-core/client";

export function LocalHeldoutMetrics({ result, classNames, dataDescription, preprocessingNote, onSelectSample }: {
  result: ModelAutopsyResponse;
  classNames?: readonly string[];
  dataDescription?: string;
  preprocessingNote?: string;
  /** Confusion-cell drill-down (§5): receives a held-out case identity. The
   * host selects the plotted row only when identities line up; cells without
   * a returned case stay plain counts with no drill-down. */
  onSelectSample?: (sampleId: number, expectedClass: number, predictedClass: number) => void;
}) {
  const { metrics } = result;
  const className = (code: number) => classNames?.[code]
    ? `${classNames[code]} (Class ${code})`
    : `Class ${code}`;
  const classes = metrics.per_class.map((row) => className(row.class_label));

  return (
    <section className="space-y-4" aria-labelledby="local-heldout-metrics-title">
      <div>
        <h2 id="local-heldout-metrics-title" className="text-sm font-semibold text-foreground">Held-out metrics · local refit</h2>
        <p className="mt-1 text-xs text-muted-foreground">
          Pyodide refit on {dataDescription ?? (classNames ? "the complete mapped CSV rows" : "the seeded synthetic classification data")}: stratified 75% train / 25% holdout, seed 42. {preprocessingNote ?? (classNames ? "StandardScaler is fit on training rows only; the visualization PCA projection is not reused. Rows remain in this browser." : "No uploaded source rows are used; the visualization fit is not reused.")} This is a separate evaluation fit. Accuracy and class metrics below come from the held-out labels.
        </p>
      </div>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="rounded-lg border border-border bg-card p-3"><dt className="text-xs text-muted-foreground">Accuracy</dt><dd className="text-lg font-mono font-semibold">{(metrics.accuracy * 100).toFixed(1)}%</dd></div>
        <div className="rounded-lg border border-border bg-card p-3"><dt className="text-xs text-muted-foreground">Balanced accuracy</dt><dd className="text-lg font-mono font-semibold">{(metrics.balanced_accuracy * 100).toFixed(1)}%</dd></div>
        <div className="rounded-lg border border-border bg-card p-3"><dt className="text-xs text-muted-foreground">Errors</dt><dd className="text-lg font-mono font-semibold">{metrics.errors} / {metrics.total}</dd></div>
        <div className="rounded-lg border border-border bg-card p-3"><dt className="text-xs text-muted-foreground">Failure examples returned (max 1)</dt><dd className="text-lg font-mono font-semibold">{result.returned_failure_count}</dd></div>
      </dl>
      <div className="overflow-x-auto rounded-lg border border-border p-3">
        <h3 className="mb-2 text-xs font-medium">Held-out confusion matrix</h3>
        <table className="w-full text-xs">
          <caption className="sr-only">Rows are true class labels; columns are predicted class labels.</caption>
          <thead><tr><th className="px-2 py-1 text-left">True \ Predicted</th>{classes.map((label) => <th key={label} className="px-2 py-1 text-right">{label}</th>)}</tr></thead>
          <tbody>{metrics.confusion_matrix.map((row, index) => <tr key={classes[index]}>
            <th scope="row" className="px-2 py-1 text-left font-medium">{classes[index]}</th>
            {row.map((count, column) => {
              const expected = metrics.per_class[index]?.class_label ?? index;
              const predicted = metrics.per_class[column]?.class_label ?? column;
              const matchingCase = onSelectSample
                ? result.cases.find((entry) => entry.expected_class === expected && entry.predicted_class === predicted)
                : undefined;
              return (
                <td key={classes[column]} className="px-2 py-1 text-right font-mono">
                  {matchingCase ? (
                    <button
                      type="button"
                      className="min-h-11 min-w-11 rounded px-1 font-mono underline decoration-dotted underline-offset-2 transition-colors duration-150 hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      aria-label={`Inspect held-out row ${matchingCase.sample_id + 1}: ${className(expected)} predicted as ${className(predicted)}`}
                      onClick={() => onSelectSample?.(matchingCase.sample_id, expected, predicted)}
                    >
                      {count}
                    </button>
                  ) : count}
                </td>
              );
            })}
          </tr>)}</tbody>
        </table>
      </div>
      <div className="overflow-x-auto rounded-lg border border-border p-3">
        <h3 className="mb-2 text-xs font-medium">Per-class scores</h3>
        <table className="w-full text-xs">
          <caption className="sr-only">Precision, recall, F1 and support for each held-out class.</caption>
          <thead><tr><th className="px-2 py-1 text-left">Class</th><th className="px-2 py-1 text-right">Precision</th><th className="px-2 py-1 text-right">Recall</th><th className="px-2 py-1 text-right">F1</th><th className="px-2 py-1 text-right">Support</th></tr></thead>
          <tbody>{metrics.per_class.map((row) => <tr key={row.class_label}>
            <th scope="row" className="px-2 py-1 text-left font-medium">{className(row.class_label)}</th>
            <td className="px-2 py-1 text-right font-mono">{row.precision.toFixed(3)}</td>
            <td className="px-2 py-1 text-right font-mono">{row.recall.toFixed(3)}</td>
            <td className="px-2 py-1 text-right font-mono">{row.f1.toFixed(3)}</td>
            <td className="px-2 py-1 text-right font-mono">{row.support}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="text-[10px] text-muted-foreground">Source: existing shared Python Autopsy implementation in a Pyodide Web Worker. The holdout size is {metrics.total} and every reported score is computed locally for this configuration.</p>
    </section>
  );
}
