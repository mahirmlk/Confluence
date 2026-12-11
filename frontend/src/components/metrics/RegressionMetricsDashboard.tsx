"use client";

import React from "react";

interface MetricCardProps {
  label: string;
  value: number;
  format?: "percent" | "decimal" | "number";
}

function MetricCard({ label, value, format = "decimal" }: MetricCardProps) {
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

interface RegressionMetricsDashboardProps {
  local?: boolean;
  datasetName?: string;
  metrics: {
    r2: number;
    mse: number;
    rmse: number;
    mae: number;
    residuals: number[];
    predicted: number[];
    actual: number[];
  };
}

export function RegressionMetricsDashboard({ metrics, local = false, datasetName = "selected dataset" }: RegressionMetricsDashboardProps) {
  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-sm font-semibold text-foreground">Regression Metrics{local ? " · local" : ""}</h2>
        <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
          {local ? `Computed in this browser for ${datasetName} from ${metrics.actual.length} observations.` : "Computed for the selected regression dataset."} R², MSE, RMSE and MAE use shuffled five-fold cross-validation with seed 42. Each prediction is out of fold; this is not an independent final test set, and the five folds are not five independent datasets.
        </p>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <MetricCard label="R²" value={metrics.r2} format="decimal" />
        <MetricCard label="MSE" value={metrics.mse} format="number" />
        <MetricCard label="RMSE" value={metrics.rmse} format="number" />
        <MetricCard label="MAE" value={metrics.mae} format="number" />
      </div>

      {metrics.predicted.length > 0 && (
        <div className="border border-border rounded-lg p-3">
          <h3 className="text-xs font-medium text-foreground mb-2">Predicted vs Actual</h3>
          <PredictedVsActualPlot predicted={metrics.predicted} actual={metrics.actual} />
        </div>
      )}

      {metrics.residuals.length > 0 && (
        <div className="border border-border rounded-lg p-3">
          <h3 className="text-xs font-medium text-foreground mb-2">Residual Plot</h3>
          <ResidualPlot predicted={metrics.predicted} residuals={metrics.residuals} />
        </div>
      )}
    </div>
  );
}

function PredictedVsActualPlot({ predicted, actual }: { predicted: number[]; actual: number[] }) {
  const size = 200;
  const padding = 30;
  const plotSize = size - padding * 2;

  const allVals = [...predicted, ...actual];
  const min = Math.min(...allVals);
  const max = Math.max(...allVals);
  const range = max - min || 1;

  const points = predicted.map((p, i) => ({
    x: padding + ((p - min) / range) * plotSize,
    y: padding + plotSize - ((actual[i] - min) / range) * plotSize,
  }));

  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[200px] mx-auto" role="img" aria-label={`Predicted versus actual values for ${predicted.length} observations. Dashed diagonal is a perfect prediction.`}>
      <line x1={padding} y1={padding + plotSize} x2={padding + plotSize} y2={padding} stroke="var(--border)" strokeWidth="0.5" />
      <line x1={padding} y1={padding + plotSize} x2={padding + plotSize} y2={padding + plotSize} stroke="var(--border)" strokeWidth="0.5" />
      <line x1={padding} y1={padding} x2={padding} y2={padding + plotSize} stroke="var(--border)" strokeWidth="0.5" />
      {points.map((pt, i) => (
        <circle key={i} cx={pt.x} cy={pt.y} r="2" fill="var(--data-blue)" opacity="0.6" className="transition-opacity duration-150 hover:opacity-100 motion-reduce:transition-none"><title>{`Predicted ${predicted[i].toFixed(4)}, actual ${actual[i].toFixed(4)}`}</title></circle>
      ))}
      <line
        x1={padding} y1={padding + plotSize} x2={padding + plotSize} y2={padding}
        stroke="var(--data-red)" strokeWidth="1" strokeDasharray="4"
      />
      <text x={size / 2} y={size - 2} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)">Predicted</text>
      <text x={4} y={size / 2} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)" transform={`rotate(-90, 4, ${size / 2})`}>Actual</text>
    </svg>
  );
}

function ResidualPlot({ predicted, residuals }: { predicted: number[]; residuals: number[] }) {
  const size = 200;
  const padding = 30;
  const plotSize = size - padding * 2;

  const xMin = Math.min(...predicted);
  const xMax = Math.max(...predicted);
  const xRange = xMax - xMin || 1;
  const rMin = Math.min(...residuals);
  const rMax = Math.max(...residuals);
  const rRange = Math.max(Math.abs(rMin), Math.abs(rMax)) || 1;

  const points = predicted.map((p, i) => ({
    x: padding + ((p - xMin) / xRange) * plotSize,
    y: padding + plotSize / 2 - (residuals[i] / rRange) * (plotSize / 2),
  }));

  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[200px] mx-auto" role="img" aria-label={`Residuals versus predicted values for ${predicted.length} observations. Horizontal line is zero residual.`}>
      <line x1={padding} y1={padding + plotSize / 2} x2={padding + plotSize} y2={padding + plotSize / 2} stroke="var(--border-strong)" strokeWidth="0.5" />
      <line x1={padding} y1={padding} x2={padding} y2={padding + plotSize} stroke="var(--border)" strokeWidth="0.5" />
      {points.map((pt, i) => (
        <circle key={i} cx={pt.x} cy={pt.y} r="2" fill="var(--data-purple)" opacity="0.6" className="transition-opacity duration-150 hover:opacity-100 motion-reduce:transition-none"><title>{`Predicted ${predicted[i].toFixed(4)}, residual ${residuals[i].toFixed(4)}`}</title></circle>
      ))}
      <text x={size / 2} y={size - 2} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)">Predicted</text>
      <text x={4} y={size / 2} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)" transform={`rotate(-90, 4, ${size / 2})`}>Residual</text>
    </svg>
  );
}
