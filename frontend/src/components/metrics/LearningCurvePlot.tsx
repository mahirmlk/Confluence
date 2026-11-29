"use client";

import React, { useId } from "react";
import {
  createLineChartContract,
  projectLineChart,
  summarizeLineChart,
  type LineChartContract,
} from "@/lib/visualization/line-chart-contract.mjs";

interface LearningCurvePlotProps {
  trainSizes: number[];
  trainScores: number[];
  validationScores: number[];
}

const COLORS = ["#2563eb", "#dc2626"];
const SVG_WIDTH = 320;
const SVG_HEIGHT = 250;
const PLOT = { left: 54, top: 22, width: 246, height: 168 };

function formatValue(value: number): string {
  return Number(value.toPrecision(4)).toString();
}

export function LearningCurvePlot({ trainSizes, trainScores, validationScores }: LearningCurvePlotProps) {
  const id = useId().replace(/:/g, "");
  let contract: LineChartContract | undefined;
  let projected: ReturnType<typeof projectLineChart> = [];
  let errorMessage: string | undefined;

  try {
    if (trainSizes.length !== trainScores.length || trainSizes.length !== validationScores.length) {
      throw new TypeError("Training sizes and both score series must have the same number of observations.");
    }
    if (trainSizes.length === 0) {
      throw new TypeError("No learning-curve observations were returned.");
    }
    contract = createLineChartContract({
      xAxis: { label: "Training size", unit: "examples" },
      yAxis: { label: "Metric score", unit: "unitless" },
      provenance: "live-computation",
      series: [
        { id: "training", label: "Training", points: trainSizes.map((x, i) => ({ x, y: trainScores[i] })) },
        { id: "validation", label: "Validation", points: trainSizes.map((x, i) => ({ x, y: validationScores[i] })) },
      ],
    });
    projected = projectLineChart(contract, PLOT);
  } catch (error) {
    errorMessage = error instanceof Error ? error.message : "The learning-curve data is invalid.";
  }

  if (!contract) {
    return (
      <p role="status" className="text-xs text-muted-foreground">
        Learning curve unavailable: {errorMessage}
      </p>
    );
  }

  const titleId = `${id}-title`;
  const summaryId = `${id}-summary`;
  const title = "Learning curve: training and validation scores by training size";
  const summary = summarizeLineChart(contract);

  return (
    <div className="space-y-3">
      <h3 className="text-xs font-medium text-foreground">Learning Curve</h3>
      <svg
        viewBox={`0 0 ${SVG_WIDTH} ${SVG_HEIGHT}`}
        className="mx-auto w-full max-w-[320px]"
        role="img"
        aria-labelledby={`${titleId} ${summaryId}`}
      >
        <title id={titleId}>{title}</title>
        <desc id={summaryId}>{summary}</desc>
        <line
          x1={PLOT.left}
          y1={PLOT.top + PLOT.height}
          x2={PLOT.left + PLOT.width}
          y2={PLOT.top + PLOT.height}
          stroke="var(--border)"
        />
        <line
          x1={PLOT.left}
          y1={PLOT.top}
          x2={PLOT.left}
          y2={PLOT.top + PLOT.height}
          stroke="var(--border)"
        />
        {[0, 1].map((tick) => {
          const y = PLOT.top + PLOT.height - tick * PLOT.height;
          const value = contract!.yDomain[0] + tick * (contract!.yDomain[1] - contract!.yDomain[0]);
          return (
            <g key={`y-${tick}`}>
              <line x1={PLOT.left - 3} y1={y} x2={PLOT.left + PLOT.width} y2={y} stroke="var(--border)" strokeDasharray={tick ? undefined : "2 3"} />
              <text x={PLOT.left - 7} y={y + 3} textAnchor="end" fontSize="8" fill="var(--muted-foreground)">{formatValue(value)}</text>
            </g>
          );
        })}

        {projected.map((series, seriesIndex) => {
          const color = COLORS[seriesIndex % COLORS.length];
          const path = series.points.map(({ px, py }, pointIndex) => `${pointIndex === 0 ? "M" : "L"} ${px} ${py}`).join(" ");
          return (
            <g key={series.id}>
              <path d={path} fill="none" stroke={color} strokeWidth="2" />
              {series.points.map(({ px, py, x, y }, pointIndex) => (
                <circle key={`${series.id}-${pointIndex}`} cx={px} cy={py} r="3" fill={color}>
                  <title>{`${series.label}: ${contract!.xAxis.label} ${formatValue(x)} ${contract!.xAxis.unit}, ${contract!.yAxis.label} ${formatValue(y)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}

        {[0, 1].map((tick) => {
          const x = PLOT.left + tick * PLOT.width;
          const value = contract!.xDomain[0] + tick * (contract!.xDomain[1] - contract!.xDomain[0]);
          return <text key={`x-${tick}`} x={x} y={PLOT.top + PLOT.height + 14} textAnchor="middle" fontSize="8" fill="var(--muted-foreground)">{formatValue(value)}</text>;
        })}
        <text x={PLOT.left + PLOT.width / 2} y={SVG_HEIGHT - 8} textAnchor="middle" fontSize="9" fill="var(--muted-foreground)">
          {contract.xAxis.label} ({contract.xAxis.unit})
        </text>
        <text transform={`translate(12 ${PLOT.top + PLOT.height / 2}) rotate(-90)`} textAnchor="middle" fontSize="9" fill="var(--muted-foreground)">
          {contract.yAxis.label} ({contract.yAxis.unit})
        </text>
      </svg>

      <div className="flex justify-center gap-4 text-[10px]" aria-label="Learning curve legend">
        {contract.series.map((series, i) => (
          <span key={series.id} className="flex items-center gap-1">
            <span className="inline-block h-0.5 w-3" style={{ backgroundColor: COLORS[i % COLORS.length] }} />
            {series.label}
          </span>
        ))}
      </div>

      <details className="text-xs">
        <summary className="cursor-pointer text-muted-foreground">Inspect exact learning-curve values</summary>
        <div className="mt-2 max-h-48 overflow-auto">
          <table className="w-full border-collapse text-left">
            <caption className="sr-only">Exact training and validation scores for each training size</caption>
            <thead>
              <tr>
                <th scope="col" className="p-1">Series</th>
                <th scope="col" className="p-1">Training size (examples)</th>
                <th scope="col" className="p-1">Metric score (unitless)</th>
              </tr>
            </thead>
            <tbody>
              {contract.series.flatMap((series) => series.points.map((point, i) => (
                <tr key={`${series.id}-${i}`} className="border-t border-border">
                  <th scope="row" className="p-1 font-normal">{series.label}</th>
                  <td className="p-1">{formatValue(point.x)}</td>
                  <td className="p-1">{formatValue(point.y)}</td>
                </tr>
              )))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}
