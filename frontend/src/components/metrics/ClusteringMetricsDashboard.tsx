"use client";

import React from "react";

interface ClusteringMetricsDashboardProps {
  metrics: {
    silhouette?: number;
    davies_bouldin?: number;
    calinski_harabasz?: number;
    inertia?: number;
    grid_assignment?: string;
  };
}

function MetricCard({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-lg border border-border bg-card p-3 transition-colors duration-150 hover:border-[var(--border-strong)] motion-reduce:transition-none max-md:p-2.5 min-w-0">
      <div className="text-xs max-md:text-[11px] text-muted-foreground break-words leading-tight">{label}</div>
      <div className="text-lg max-md:text-base font-mono font-semibold text-foreground tabular-nums">{value.toFixed(4)}</div>
    </div>
  );
}

export function ClusteringMetricsDashboard({ metrics }: ClusteringMetricsDashboardProps) {
  return (
    <div className="space-y-4">
      <h2 className="text-sm font-semibold text-foreground">Clustering Metrics</h2>
      <div className="grid grid-cols-2 gap-2">
        {metrics.silhouette !== undefined && <MetricCard label="Silhouette" value={metrics.silhouette} />}
        {metrics.davies_bouldin !== undefined && <MetricCard label="Davies-Bouldin" value={metrics.davies_bouldin} />}
        {metrics.calinski_harabasz !== undefined && <MetricCard label="Calinski-Harabasz" value={metrics.calinski_harabasz} />}
        {metrics.inertia !== undefined && <MetricCard label="Inertia" value={metrics.inertia} />}
      </div>
      {metrics.grid_assignment && (
        <p className="text-xs text-muted-foreground">
          Grid assignment: {metrics.grid_assignment}
        </p>
      )}
    </div>
  );
}

interface ElbowPlotProps {
  kValues: number[];
  inertias: number[];
  silhouettes: number[];
}

export function ElbowPlot({ kValues, inertias, silhouettes }: ElbowPlotProps) {
  const size = 240;
  const padding = 40;
  const plotW = size - padding * 2;
  const plotH = size - padding * 2;

  const iMin = Math.min(...inertias);
  const iMax = Math.max(...inertias);
  const iRange = iMax - iMin || 1;

  const sMin = Math.min(...silhouettes);
  const sMax = Math.max(...silhouettes);
  const sRange = sMax - sMin || 1;

  const xStep = plotW / (kValues.length - 1 || 1);

  const inertiaPoints = inertias.map((v, i) => ({
    x: padding + i * xStep,
    y: padding + plotH - ((v - iMin) / iRange) * plotH,
  }));

  const silhouettePoints = silhouettes.map((v, i) => ({
    x: padding + i * xStep,
    y: padding + plotH - ((v - sMin) / sRange) * plotH,
  }));

  const miniChart = (
    label: string,
    points: { x: number; y: number }[],
    values: number[],
    color: string,
    dashed: boolean,
    prefix: string,
  ) => (
    <figure className="min-w-0">
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-[240px]" role="img" aria-label={`${label} by k from ${kValues[0]} to ${kValues[kValues.length - 1]}, scaled to its own range.`}>
        <line x1={padding} y1={padding + plotH} x2={padding + plotW} y2={padding + plotH} stroke="var(--border)" strokeWidth="0.5" />
        <line x1={padding} y1={padding} x2={padding} y2={padding + plotH} stroke="var(--border)" strokeWidth="0.5" />
        <path d={points.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x} ${p.y}`).join(" ")} fill="none" stroke={color} strokeWidth="2" strokeDasharray={dashed ? "4" : undefined} />
        {points.map((p, i) => (
          <circle key={`${prefix}-${i}`} cx={p.x} cy={p.y} r="3" fill={color} stroke="var(--background)" strokeWidth="1" className="transition-opacity duration-150 hover:opacity-70 motion-reduce:transition-none"><title>{`k = ${kValues[i]}, ${label.toLowerCase()} ${values[i].toFixed(4)}`}</title></circle>
        ))}
        {kValues.map((k, i) => (
          <text key={k} x={padding + i * xStep} y={size - 5} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)">{k}</text>
        ))}
        <text x={size / 2} y={size - 0} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)">k</text>
      </svg>
      <figcaption className="mt-1 text-center text-[10px] font-medium text-muted-foreground">{label} by k</figcaption>
    </figure>
  );

  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium text-foreground">Elbow Analysis</h3>
      <div className="grid gap-3 sm:grid-cols-2">
        {miniChart("Inertia", inertiaPoints, inertias, "var(--data-blue)", false, "i")}
        {miniChart("Silhouette", silhouettePoints, silhouettes, "var(--data-green)", true, "s")}
      </div>
      <p className="text-[10px] text-muted-foreground">Small multiples: each chart uses its own vertical scale. Inertia should fall and flatten (the elbow); silhouette peaks near the most cohesive k. Read exact values from point tooltips.</p>
    </div>
  );
}
