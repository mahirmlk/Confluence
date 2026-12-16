"use client";

import React from "react";

interface MetricCardProps {
  label: string;
  value: number;
  format?: "percent" | "decimal" | "number";
}

export function MetricCard({ label, value, format = "decimal" }: MetricCardProps) {
  const display = format === "percent"
    ? `${(value * 100).toFixed(1)}%`
    : format === "number"
    ? value.toFixed(4)
    : value.toFixed(4);

  return (
    <div className="rounded-lg border border-border bg-card p-3 transition-colors duration-150 hover:border-[var(--border-strong)] motion-reduce:transition-none">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="text-lg font-mono font-semibold tabular-nums text-foreground">{display}</div>
    </div>
  );
}

interface MetricsDashboardProps {
  local?: boolean;
  datasetName?: string;
  metrics?: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    log_loss?: number | null;
    confusion_matrix: number[][];
    roc_curve: { fpr: number[]; tpr: number[]; average?: "binary" | "micro" };
  };
}

export function MetricsDashboard({ metrics, local = false, datasetName = "selected dataset" }: MetricsDashboardProps) {
  if (!metrics) return null;

  const { confusion_matrix, roc_curve } = metrics;
  const auc = roc_curve.fpr && roc_curve.tpr
    ? roc_curve.fpr.reduce((acc, fpr, i) => {
        if (i === 0) return 0;
        const dx = fpr - roc_curve.fpr[i - 1];
        const avgY = (roc_curve.tpr[i] + roc_curve.tpr[i - 1]) / 2;
        return acc + dx * avgY;
      }, 0)
    : undefined;

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-semibold text-foreground">Metrics{local ? " · local" : ""}</h2>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          {local ? `Computed in this browser for ${datasetName}. ` : "Computed for the selected classification dataset. "}
          Scores use stratified cross-validation with at most five folds; each prediction comes from a fold that did not train on that row. The folds are not independent datasets, and this is not an untouched final test set.
        </p>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <MetricCard label="Accuracy" value={metrics.accuracy} format="percent" />
        <MetricCard label="Precision" value={metrics.precision} format="percent" />
        <MetricCard label="Recall" value={metrics.recall} format="percent" />
        <MetricCard label="F1 Score" value={metrics.f1} format="percent" />
      </div>
      {confusion_matrix.length > 0 && (
        <div className="border border-border rounded-lg p-3">
          <h3 className="text-xs font-medium text-foreground mb-2">Confusion Matrix</h3>
          <div className="flex justify-center">
            <table className="text-xs font-mono">
              <thead>
                <tr>
                  <th className="px-2 py-1"></th>
                  {confusion_matrix[0].map((_, i) => (
                    <th key={i} className="px-2 py-1 text-muted-foreground">Pred {i}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {confusion_matrix.map((row, i) => (
                  <tr key={i}>
                    <td className="px-2 py-1 text-muted-foreground">True {i}</td>
                    {row.map((val, j) => (
                      <td
                        key={j}
                        className="px-3 py-1 text-center font-bold tabular-nums"
                        style={{
                          color: i === j ? "var(--data-green)" : "var(--data-red)",
                          backgroundColor: i === j ? "color-mix(in oklch, var(--data-green) 10%, transparent)" : "color-mix(in oklch, var(--data-red) 7%, transparent)",
                        }}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      {roc_curve.fpr && roc_curve.tpr && (
        <div className="border border-border rounded-lg p-3">
          <h3 className="text-xs font-medium text-foreground mb-2">
            ROC Curve{roc_curve.average === "micro" ? " (micro-average)" : ""} {auc !== undefined && `(AUC = ${auc.toFixed(3)})`}
          </h3>
          <svg viewBox="0 0 200 200" className="w-full max-w-[200px] mx-auto" role="img" aria-label={`ROC curve${auc !== undefined ? `, AUC = ${auc.toFixed(3)}` : ""}. Dashed diagonal is chance performance.`}>
            <line x1="20" y1="180" x2="180" y2="180" stroke="var(--border)" strokeWidth="0.5" />
            <line x1="20" y1="180" x2="20" y2="20" stroke="var(--border)" strokeWidth="0.5" />
            <line x1="20" y1="180" x2="180" y2="20" stroke="var(--muted-foreground)" strokeWidth="0.5" strokeDasharray="4" />
            <polyline
              points={roc_curve.fpr.map((f, i) => {
                const x = 20 + f * 160;
                const y = 180 - roc_curve.tpr[i] * 160;
                return `${x},${y}`;
              }).join(" ")}
              fill="none"
              stroke="var(--data-blue)"
              strokeWidth="2"
            />
            {roc_curve.fpr.length > 0 && <circle cx={20 + roc_curve.fpr[roc_curve.fpr.length - 1] * 160} cy={180 - roc_curve.tpr[roc_curve.tpr.length - 1] * 160} r="2.5" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" pointerEvents="none" />}
          </svg>
        </div>
      )}
      <div className="text-xs text-muted-foreground text-center">
        Log Loss: {metrics.log_loss != null ? metrics.log_loss.toFixed(4) : "N/A"}
      </div>
    </div>
  );
}
