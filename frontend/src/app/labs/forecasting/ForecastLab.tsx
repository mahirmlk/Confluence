"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import type { FormEvent } from "react";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import type { AnomalyResult, ForecastConfig, ForecastResult } from "@confluence/forecast-core/baselines";
import { runWalkForwardEvaluation } from "@confluence/forecast-core/walkforward";

const NAIVE_TEX = "\\hat{y}(T+h)=y_{T-1}";
const SEASONAL_TEX = "\\hat{y}(T+h)=y_{T-m+(h\\bmod m)}";
const TREND_TEX = "\\hat{y}(t)=a+bt,\\qquad b=\\frac{\\sum_t(t-\\bar{t})(y_t-\\bar{y})}{\\sum_t(t-\\bar{t})^2}";
const MAE_TEX = "\\mathrm{MAE}=\\frac{1}{n}\\sum_{h}|y_{T+h}-\\hat{y}_{T+h}|,\\qquad \\mathrm{RMSE}=\\sqrt{\\frac{1}{n}\\sum_{h}(y_{T+h}-\\hat{y}_{T+h})^2}";
const INTERVAL_TEX = "\\hat{y}_t\\pm Q_{0.9}\\left(\\left|e_{<t}\\right|\\right)";
const MAD_TEX = "\\mathrm{score}=\\frac{|r-\\mathrm{median}(r_{\\mathrm{train}})|}{1.4826\\cdot\\mathrm{MAD}}";
const SMAPE_TEX = "\\mathrm{sMAPE}=\\frac{100}{n}\\sum_h\\frac{2|y-\\hat{y}|}{|y|+|\\hat{y}|}";

const DEFAULT_CONFIG: ForecastConfig = {
  length: 96,
  period: 12,
  trainingFraction: 0.75,
  seed: 42,
  level: 18,
  trendPerStep: 0.11,
  seasonalAmplitude: 3.5,
  noiseStd: 0.75,
};

const CONTRAST_CONFIG: ForecastConfig = {
  ...DEFAULT_CONFIG,
  seed: 7,
  trendPerStep: 0.04,
  seasonalAmplitude: 1.25,
  noiseStd: 3.5,
};

const SERIES_COLORS = {
  train: "var(--muted-foreground)",
  actual: "var(--data-cyan)",
  naive: "var(--data-red)",
  seasonalNaive: "var(--data-purple)",
  linearTrend: "var(--data-blue)",
};

const FORECAST_PROVENANCE = "Deterministic local synthetic series; no external dataset or remote model.";
const FORECAST_SOURCE = "seeded synthetic trend + sinusoid + Gaussian noise";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sameConfig(value: unknown, expected: ForecastConfig): boolean {
  if (!isRecord(value)) return false;
  return ["length", "period", "trainingFraction", "seed", "level", "trendPerStep", "seasonalAmplitude", "noiseStd"]
    .every((key) => value[key] === expected[key as keyof ForecastConfig]) && Object.keys(value).length === 8;
}

function finiteArray(value: unknown, length: number): value is number[] {
  return Array.isArray(value) && value.length === length && Object.keys(value).length === length
    && Object.keys(value).every((key, index) => key === String(index))
    && value.every((entry) => typeof entry === "number" && Number.isFinite(entry));
}

function close(actual: unknown, expected: number): boolean {
  return typeof actual === "number" && Number.isFinite(actual) && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
}

function median(values: number[]): number {
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

function validMetrics(value: unknown, actual: number[], predictions: number[]): boolean {
  const count = actual.length;
  if (!isRecord(value) || Object.keys(value).length !== 5 || value.count !== count
    || typeof value.mae !== "number" || !Number.isFinite(value.mae) || value.mae < 0
    || typeof value.rmse !== "number" || !Number.isFinite(value.rmse) || value.rmse < 0
    || typeof value.smapePercent !== "number" || !Number.isFinite(value.smapePercent) || value.smapePercent < 0 || value.smapePercent > 200
    || value.smapeZeroZeroContribution !== "0% when actual and prediction are both zero") return false;
  let absolute = 0;
  let squared = 0;
  let smape = 0;
  for (let index = 0; index < count; index += 1) {
    const error = actual[index] - predictions[index];
    absolute += Math.abs(error);
    squared += error * error;
    const denominator = Math.abs(actual[index]) + Math.abs(predictions[index]);
    smape += denominator === 0 ? 0 : 200 * Math.abs(error) / denominator;
  }
  return close(value.mae, absolute / count) && close(value.rmse, Math.sqrt(squared / count))
    && close(value.smapePercent, smape / count);
}

function isForecastResult(value: unknown, config: ForecastConfig): value is ForecastResult {
  if (!isRecord(value) || Object.keys(value).length !== 11
    || !["config", "series", "source", "provenance", "splitIndex", "training", "actual", "predictions", "trendFit", "evaluation", "metrics"].every((key) => Object.hasOwn(value, key))
    || !sameConfig(value.config, config) || value.source !== FORECAST_SOURCE || value.provenance !== FORECAST_PROVENANCE) return false;
  const splitIndex = Math.floor(config.length * config.trainingFraction);
  const horizon = config.length - splitIndex;
  if (value.splitIndex !== splitIndex || !finiteArray(value.series, config.length)
    || !finiteArray(value.training, splitIndex) || !finiteArray(value.actual, horizon)
    || !isRecord(value.predictions) || Object.keys(value.predictions).length !== 3
    || !finiteArray(value.predictions.naive, horizon) || !finiteArray(value.predictions.seasonalNaive, horizon)
    || !finiteArray(value.predictions.linearTrend, horizon)
    || !isRecord(value.trendFit) || !Number.isFinite(value.trendFit.slope) || !Number.isFinite(value.trendFit.intercept)
    || value.evaluation !== "single chronological fixed-origin holdout; every baseline is fitted from training values only"
    || !isRecord(value.metrics) || Object.keys(value.metrics).length !== 3
    || !validMetrics(value.metrics.naive, value.actual as number[], value.predictions.naive as number[])
    || !validMetrics(value.metrics.seasonalNaive, value.actual as number[], value.predictions.seasonalNaive as number[])
    || !validMetrics(value.metrics.linearTrend, value.actual as number[], value.predictions.linearTrend as number[])) return false;
  const series = value.series as number[];
  const training = value.training as number[];
  const actual = value.actual as number[];
  const predictions = value.predictions as Record<string, number[]>;
  if (!training.every((point, index) => point === series[index]) || !actual.every((point, offset) => point === series[splitIndex + offset])) return false;
  const meanTime = (splitIndex - 1) / 2;
  const meanValue = training.reduce((sum, point) => sum + point, 0) / splitIndex;
  let covariance = 0;
  let timeVariance = 0;
  for (let index = 0; index < splitIndex; index += 1) {
    covariance += (index - meanTime) * (training[index] - meanValue);
    timeVariance += (index - meanTime) ** 2;
  }
  const slope = covariance / timeVariance;
  const intercept = meanValue - slope * meanTime;
  return training.every((point) => Number.isFinite(point))
    && predictions.naive.every((point) => close(point, training[splitIndex - 1]))
    && predictions.seasonalNaive.every((point, offset) => close(point, training[splitIndex - config.period + (offset % config.period)]))
    && close(value.trendFit.slope, slope) && close(value.trendFit.intercept, intercept)
    && predictions.linearTrend.every((point, offset) => close(point, intercept + slope * (splitIndex + offset)));
}

function decodeAnomalyResult(value: unknown, sourceSeries: number[], config: ForecastConfig, threshold: number, impulseMagnitude: number): AnomalyResult | null {
  if (!isRecord(value) || Object.keys(value).length !== 12
    || !["config", "series", "splitIndex", "period", "injectedIndex", "impulseMagnitude", "threshold", "training", "scores", "metrics", "evaluation", "scoreDefinition"].every((key) => Object.hasOwn(value, key))
    || !sameConfig(value.config, config) || value.period !== config.period || value.impulseMagnitude !== impulseMagnitude || value.threshold !== threshold) return null;
  const splitIndex = Math.floor(config.length * config.trainingFraction);
  const injectedIndex = splitIndex + Math.floor((config.length - splitIndex) / 2);
  const horizon = config.length - splitIndex;
  const anomalyMetrics = value.metrics as Record<string, unknown>;
  if (value.splitIndex !== splitIndex || value.injectedIndex !== injectedIndex || !finiteArray(value.series, config.length)
    || !Array.isArray(value.scores) || value.scores.length !== horizon || !isRecord(value.training)
    || !Array.isArray(value.training.residuals) || value.training.residuals.length !== splitIndex - config.period
    || !value.training.residuals.every((entry) => typeof entry === "number" && Number.isFinite(entry))
    || !Number.isFinite(value.training.median) || !Number.isFinite(value.training.mad) || (value.training.mad as number) < 0
    || !Number.isFinite(value.training.robustScale) || (value.training.robustScale as number) < 0
    || value.training.count !== splitIndex - config.period
    || value.evaluation !== "single chronological holdout; robust residual center/scale and seasonal-naive baseline use training data only; holdout baseline is fixed-origin"
    || value.scoreDefinition !== "absolute deviation from the training residual median divided by 1.4826 × training residual MAD; infinite when MAD is zero and residual differs from the median"
    || !isRecord(anomalyMetrics) || Object.keys(anomalyMetrics).length !== 5
    || !["truePositive", "falsePositive", "falseNegative"].every((key) => Number.isInteger(anomalyMetrics[key]) && (anomalyMetrics[key] as number) >= 0)
    || !(anomalyMetrics.precision === null || (typeof anomalyMetrics.precision === "number" && Number.isFinite(anomalyMetrics.precision) && anomalyMetrics.precision >= 0 && anomalyMetrics.precision <= 1))
    || !(anomalyMetrics.recall === null || (typeof anomalyMetrics.recall === "number" && Number.isFinite(anomalyMetrics.recall) && anomalyMetrics.recall >= 0 && anomalyMetrics.recall <= 1))) return null;
  const returnedSeries = value.series as number[];
  if (!returnedSeries.every((point, index) => point === sourceSeries[index] + (index === injectedIndex ? impulseMagnitude : 0))) return null;
  const expectedResiduals = Array.from({ length: splitIndex - config.period }, (_, offset) => {
    const index = config.period + offset;
    return sourceSeries[index] - sourceSeries[index - config.period];
  });
  const training = value.training as Record<string, unknown>;
  const expectedMedian = median(expectedResiduals);
  const expectedMad = median(expectedResiduals.map((residual) => Math.abs(residual - expectedMedian)));
  const zeroScaleTolerance = Number.EPSILON * Math.max(1, ...expectedResiduals.map(Math.abs)) * 8;
  const expectedScale = 1.4826 * expectedMad <= zeroScaleTolerance ? 0 : 1.4826 * expectedMad;
  if (!expectedResiduals.every((entry, index) => close((training.residuals as number[])[index], entry))
    || !close(training.median, expectedMedian) || !close(training.mad, expectedMad)
    || !close(training.robustScale, expectedScale)) return null;
  const scores: AnomalyResult["scores"] = [];
  for (let offset = 0; offset < horizon; offset += 1) {
    const raw = value.scores[offset];
    const index = splitIndex + offset;
    const baselineIndex = splitIndex - config.period + (offset % config.period);
    if (!isRecord(raw) || Object.keys(raw).length !== 7
      || !["index", "observed", "baseline", "residual", "score", "detected", "injected"].every((key) => Object.hasOwn(raw, key))
      || raw.index !== index || raw.observed !== returnedSeries[index] || raw.baseline !== sourceSeries[baselineIndex]
      || raw.residual !== (raw.observed as number) - (raw.baseline as number)
      || typeof raw.detected !== "boolean" || raw.injected !== (index === injectedIndex)) return null;
    const infinite = raw.score === "positive-infinity";
    if (!(infinite || (typeof raw.score === "number" && Number.isFinite(raw.score) && raw.score >= 0))
      || raw.detected !== (infinite || (raw.score as number) >= threshold)) return null;
    const deviation = Math.abs((raw.residual as number) - expectedMedian);
    const expectedScore = expectedScale === 0 ? (deviation <= zeroScaleTolerance ? 0 : Number.POSITIVE_INFINITY) : deviation / expectedScale;
    if (expectedScore === Number.POSITIVE_INFINITY ? !infinite : !close(raw.score, expectedScore)) return null;
    scores.push({
      index,
      observed: raw.observed as number,
      baseline: raw.baseline as number,
      residual: raw.residual as number,
      score: infinite ? Number.POSITIVE_INFINITY : raw.score as number,
      detected: raw.detected,
      injected: raw.injected,
    });
  }
  const truePositive = scores.filter((point) => point.injected && point.detected).length;
  const falsePositive = scores.filter((point) => !point.injected && point.detected).length;
  const falseNegative = scores.filter((point) => point.injected && !point.detected).length;
  const detectedCount = truePositive + falsePositive;
  if (anomalyMetrics.truePositive !== truePositive || anomalyMetrics.falsePositive !== falsePositive || anomalyMetrics.falseNegative !== falseNegative
    || anomalyMetrics.precision !== (detectedCount ? truePositive / detectedCount : null)
    || anomalyMetrics.recall !== (truePositive + falseNegative ? truePositive / (truePositive + falseNegative) : null)) return null;
  return { ...(value as unknown as Omit<AnomalyResult, "scores">), scores };
}

function pathFor(values: number[], xIndices: number[], x: (index: number) => number, y: (value: number) => number): string {
  return values.map((value, index) => `${index === 0 ? "M" : "L"}${x(xIndices[index]).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
}

function ForecastChart({ result }: { result: ForecastResult }) {
  const [activeSeries, setActiveSeries] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "760");
    clone.setAttribute("height", "312");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "forecast-chart.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const seriesOpacity = (key: string) => (activeSeries === null || activeSeries === key ? 1 : 0.12);
  const width = 760;
  const height = 312;
  const left = 72;
  const right = 18;
  const top = 18;
  const bottom = 60;
  const all = [
    ...result.series,
    ...result.predictions.naive,
    ...result.predictions.seasonalNaive,
    ...result.predictions.linearTrend,
  ];
  const low = Math.min(...all);
  const high = Math.max(...all);
  const span = high - low || 1;
  const x = (index: number) => left + (index / (result.series.length - 1)) * (width - left - right);
  const y = (value: number) => top + ((high - value) / span) * (height - top - bottom);
  const trainIndices = Array.from({ length: result.splitIndex }, (_, index) => index);
  const testIndices = Array.from({ length: result.actual.length }, (_, offset) => result.splitIndex + offset);
  const splitX = x(result.splitIndex - 0.5);

  return (
    <figure className="space-y-3" aria-labelledby="forecast-chart-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background p-2">
        <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="min-w-[620px] w-full" role="img" aria-labelledby="forecast-chart-title forecast-chart-desc">
          <title id="forecast-chart-title">Training series and chronological holdout forecasts</title>
          <desc id="forecast-chart-desc">The solid teal line shows observed holdout values. Red, purple, and blue lines show naive, seasonal naive, and least-squares linear trend predictions. The dashed vertical line marks the first holdout time step.</desc>
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const yy = top + fraction * (height - top - bottom);
            const value = high - fraction * span;
            return <g key={fraction}>
              <line x1={left} x2={width - right} y1={yy} y2={yy} stroke="currentColor" opacity="0.12" />
              <text x={left - 7} y={yy + 4} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{value.toFixed(1)}</text>
            </g>;
          })}
          <text x={14} y={(top + height - bottom) / 2} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.8" transform={`rotate(-90 14 ${(top + height - bottom) / 2})`}>Series value (synthetic units)</text>
          <line x1={splitX} x2={splitX} y1={top} y2={height - bottom} stroke="var(--border-strong)" strokeDasharray="5 5" />
          <text x={splitX + 5} y={top + 12} fontSize="10" fill="currentColor">train → holdout</text>
          <path d={pathFor(result.training, trainIndices, x, y)} fill="none" stroke={SERIES_COLORS.train} strokeWidth="1.8" opacity={seriesOpacity("train")} />
          <path d={pathFor(result.actual, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.actual} strokeWidth="2.7" opacity={seriesOpacity("actual")} />
          <path d={pathFor(result.predictions.naive, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.naive} strokeWidth="1.8" strokeDasharray="5 3" opacity={seriesOpacity("naive")} />
          <path d={pathFor(result.predictions.seasonalNaive, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.seasonalNaive} strokeWidth="1.8" strokeDasharray="5 3" opacity={seriesOpacity("seasonalNaive")} />
          <path d={pathFor(result.predictions.linearTrend, testIndices, x, y)} fill="none" stroke={SERIES_COLORS.linearTrend} strokeWidth="1.8" strokeDasharray="5 3" opacity={seriesOpacity("linearTrend")} />
          <text x={left} y={height - 24} fontSize="10" fill="currentColor" opacity="0.7">time step 0</text>
          <text x={width - right} y={height - 24} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{result.series.length - 1}</text>
          <text x={(left + width - right) / 2} y={height - 5} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.8">Time step (observation index)</text>
        </svg>
      </div>
      <figcaption id="forecast-chart-caption" className="text-xs leading-5 text-muted-foreground">
        Solid gray: training observations. Solid teal: held-out observations. Dashed lines: forecasts generated from training data only. The boundary is chronological.
      </figcaption>
      <ul className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs" aria-label="Chart legend">
        {([
          ["train", "Training observations", SERIES_COLORS.train],
          ["actual", "Holdout observations", SERIES_COLORS.actual],
          ["naive", "Naive", SERIES_COLORS.naive],
          ["seasonalNaive", "Seasonal naive", SERIES_COLORS.seasonalNaive],
          ["linearTrend", "Linear trend", SERIES_COLORS.linearTrend],
        ] as const).map(([key, label, color]) => <li key={key}><button type="button" aria-pressed={activeSeries === key} onClick={() => setActiveSeries((current) => (current === key ? null : key))} className={`flex items-center gap-2 rounded px-1 ${activeSeries === key ? "bg-muted font-medium text-foreground" : ""}`}><span className="inline-block h-0.5 w-5" style={{ backgroundColor: color }} />{label}</button></li>)}
        <li><button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-muted">Export figure SVG</button></li>
      </ul>
      <details className="rounded-lg border border-border px-3 py-2">
        <summary className="cursor-pointer text-sm font-medium">Inspect plotted values in a table</summary>
        <div className="mt-3 max-h-80 overflow-auto rounded-md border border-border">
          <table className="w-full min-w-[760px] border-collapse text-left text-xs">
            <caption className="sr-only">Forecast chart data by observation index. Values are in synthetic series units; forecast columns are empty during training.</caption>
            <thead className="sticky top-0 bg-muted">
              <tr>
                <th scope="col" className="p-2">Time step</th>
                <th scope="col" className="p-2">Observed series (synthetic units)</th>
                <th scope="col" className="p-2">Period</th>
                <th scope="col" className="p-2">Naive forecast</th>
                <th scope="col" className="p-2">Seasonal naive forecast</th>
                <th scope="col" className="p-2">Linear trend forecast</th>
              </tr>
            </thead>
            <tbody>
              {result.series.map((value, index) => {
                const offset = index - result.splitIndex;
                const heldOut = offset >= 0;
                const format = (number: number | undefined) => number === undefined ? "—" : number.toString();
                return <tr key={index} className="border-t border-border">
                  <th scope="row" className="p-2 font-normal tabular-nums">{index}</th>
                  <td className="p-2 tabular-nums">{format(value)}</td>
                  <td className="p-2">{heldOut ? "Holdout" : "Training"}</td>
                  <td className="p-2 tabular-nums">{format(heldOut ? result.predictions.naive[offset] : undefined)}</td>
                  <td className="p-2 tabular-nums">{format(heldOut ? result.predictions.seasonalNaive[offset] : undefined)}</td>
                  <td className="p-2 tabular-nums">{format(heldOut ? result.predictions.linearTrend[offset] : undefined)}</td>
                </tr>;
              })}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

function AnomalyTimeline({ result, activeKind }: { result: AnomalyResult; activeKind?: "detected" | "injected" | null }) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "760");
    clone.setAttribute("height", "250");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "anomaly-timeline.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const width = 760;
  const height = 250;
  const left = 72;
  const right = 18;
  const top = 18;
  const bottom = 61;
  const low = Math.min(...result.series);
  const high = Math.max(...result.series);
  const span = high - low || 1;
  const x = (index: number) => left + (index / (result.series.length - 1)) * (width - left - right);
  const y = (value: number) => top + ((high - value) / span) * (height - top - bottom);
  const line = pathFor(result.series, result.series.map((_, index) => index), x, y);
  const splitX = x(result.splitIndex - 0.5);
  const detections = result.scores.filter((point) => point.detected);
  const injected = result.scores.find((point) => point.injected);
  return (
    <figure className="space-y-2" aria-labelledby="anomaly-timeline-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background p-2">
        <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="min-w-[620px] w-full" role="img" aria-labelledby="anomaly-timeline-title anomaly-timeline-desc">
          <title id="anomaly-timeline-title">Observed series with injected and detected anomaly points</title>
          <desc id="anomaly-timeline-desc">A seeded synthetic time series with a known positive impulse at holdout index {result.injectedIndex}. Red circles mark every point that the selected threshold detects. The dashed line separates training and holdout.</desc>
          <line x1={left} x2={width - right} y1={height / 2} y2={height / 2} stroke="currentColor" opacity="0.12" />
          <line x1={splitX} x2={splitX} y1={top} y2={height - bottom} stroke="var(--border-strong)" strokeDasharray="5 5" />
          <path d={line} fill="none" stroke="var(--data-cyan)" strokeWidth="2" />
          {injected && <line x1={x(injected.index)} x2={x(injected.index)} y1={top} y2={height - bottom} stroke="var(--data-amber)" strokeDasharray="3 3" opacity={activeKind === null || activeKind === "injected" ? 0.65 : 0.12} />}
          {detections.map((point) => <circle key={point.index} cx={x(point.index)} cy={y(point.observed)} r={point.injected ? 6 : 4.5} fill={point.injected ? "var(--data-amber)" : "var(--data-red)"} stroke="var(--background)" strokeWidth="1.5" opacity={activeKind === null ? 1 : (activeKind === "injected" ? (point.injected ? 1 : 0.15) : (point.injected ? 1 : 1))}><title>{`Index ${point.index}: ${point.injected ? "injected anomaly" : "detected point"}, score ${Number.isFinite(point.score) ? point.score.toFixed(2) : "infinite (zero MAD)"}`}</title></circle>)}
          {injected && !injected.detected && <circle cx={x(injected.index)} cy={y(injected.observed)} r="6" fill="none" stroke="var(--data-amber)" strokeWidth="2" opacity={activeKind === null || activeKind === "injected" ? 1 : 0.15}><title>{`Injected anomaly at index ${injected.index} was not detected`}</title></circle>}
          <text x={left} y={height - 20} fontSize="10" fill="currentColor" opacity="0.7">index 0</text>
          <text x={width - right} y={height - 20} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">index {result.series.length - 1}</text>
          <text x={splitX + 4} y={top + 11} fontSize="10" fill="currentColor">train → holdout</text>
          <text x={14} y={(top + height - bottom) / 2} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.8" transform={`rotate(-90 14 ${(top + height - bottom) / 2})`}>Observed series (synthetic units)</text>
          <text x={(left + width - right) / 2} y={height - 5} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.8">Time step (observation index)</text>
        </svg>
      </div>
      <figcaption id="anomaly-timeline-caption" className="text-xs leading-5 text-muted-foreground">The amber marker is the injected positive impulse. Red markers are detector outputs; other holdout flags are false positives against this single synthetic truth label.{" "}
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-muted">Export figure SVG</button>
      </figcaption>
      <details className="rounded-lg border border-border px-3 py-2">
        <summary className="cursor-pointer text-sm font-medium">Inspect anomaly timeline values in a table</summary>
        <div className="mt-3 max-h-80 overflow-auto rounded-md border border-border">
          <table className="w-full min-w-[620px] border-collapse text-left text-xs">
            <caption className="sr-only">Observed time series values in synthetic units with detector status and robust anomaly scores for holdout observations.</caption>
            <thead className="sticky top-0 bg-muted"><tr>
              <th scope="col" className="p-2">Time step</th>
              <th scope="col" className="p-2">Period</th>
              <th scope="col" className="p-2">Observed series (synthetic units)</th>
              <th scope="col" className="p-2">Robust score (1.4826 × MAD units)</th>
              <th scope="col" className="p-2">Threshold result</th>
              <th scope="col" className="p-2">Known impulse</th>
            </tr></thead>
            <tbody>{result.series.map((value, index) => {
              const score = result.scores.find((point) => point.index === index);
              return <tr key={index} className="border-t border-border">
                <th scope="row" className="p-2 font-normal tabular-nums">{index}</th>
                <td className="p-2">{score ? "Holdout" : "Training"}</td>
                <td className="p-2 tabular-nums">{value.toString()}</td>
                <td className="p-2 tabular-nums">{score ? (Number.isFinite(score.score) ? score.score.toString() : "Infinity (zero MAD)") : "—"}</td>
                <td className="p-2">{score ? (score.detected ? "Detected" : "Not detected") : "Not scored"}</td>
                <td className="p-2">{score?.injected ? "Injected" : "—"}</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

function AnomalyScoreHistogram({ result }: { result: AnomalyResult }) {
  const bins = 10;
  const finiteScores = result.scores.map((point) => point.score).filter(Number.isFinite);
  const largestFinite = finiteScores.length ? Math.max(...finiteScores) : result.threshold;
  const axisMax = Math.max(result.threshold * 1.25, Math.min(20, largestFinite));
  const counts = Array.from({ length: bins }, () => 0);
  let overflow = 0;
  for (const point of result.scores) {
    if (!Number.isFinite(point.score) || point.score >= axisMax) overflow += 1;
    else counts[Math.min(bins - 1, Math.floor((point.score / axisMax) * bins))] += 1;
  }
  counts[bins - 1] += overflow;
  const maxCount = Math.max(1, ...counts);
  const width = 500;
  const height = 232;
  const left = 54;
  const top = 16;
  const chartWidth = 414;
  const chartHeight = 128;
  const barWidth = chartWidth / bins;
  const thresholdX = left + (result.threshold / axisMax) * chartWidth;
  return (
    <figure className="space-y-2" aria-labelledby="anomaly-histogram-caption">
      <div className="overflow-x-auto rounded-lg border border-border bg-background p-2">
        <svg viewBox={`0 0 ${width} ${height}`} className="min-w-[430px] w-full" role="img" aria-labelledby="anomaly-histogram-title anomaly-histogram-desc">
          <title id="anomaly-histogram-title">Holdout robust anomaly score distribution</title>
          <desc id="anomaly-histogram-desc">Histogram of {result.scores.length} holdout scores. The vertical red line is threshold {result.threshold}; the final bin also includes scores beyond the displayed axis and infinite scores from a zero-MAD training residual distribution.</desc>
          {[0, 0.5, 1].map((fraction) => {
            const yy = top + (1 - fraction) * chartHeight;
            return <g key={fraction}><line x1={left} x2={left + chartWidth} y1={yy} y2={yy} stroke="currentColor" opacity="0.12" /><text x={left - 6} y={yy + 3} textAnchor="end" fontSize="9" fill="currentColor">{Math.round(maxCount * fraction)}</text></g>;
          })}
          {counts.map((count, index) => {
            const barHeight = (count / maxCount) * chartHeight;
            return <rect key={index} x={left + index * barWidth + 1} y={top + chartHeight - barHeight} width={Math.max(1, barWidth - 2)} height={barHeight} fill={index === bins - 1 ? "var(--data-amber)" : "var(--data-cyan)"} opacity="0.82"><title>{`${count} holdout score(s) in bin ${index + 1}${index === bins - 1 ? " including overflow" : ""}`}</title></rect>;
          })}
          <line x1={thresholdX} x2={thresholdX} y1={top} y2={top + chartHeight} stroke="var(--data-red)" strokeWidth="2" />
          <text x={Math.min(left + chartWidth - 45, thresholdX + 4)} y={top + 10} fontSize="9" fill="var(--data-red)">threshold</text>
          <text x={left} y={height - 22} fontSize="9" fill="currentColor">score 0</text>
          <text x={left + chartWidth} y={height - 22} textAnchor="end" fontSize="9" fill="currentColor">score ≥ {axisMax.toFixed(1)} (overflow)</text>
          <text x={16} y={top + chartHeight / 2} textAnchor="middle" fontSize="9" fill="currentColor" opacity="0.8" transform={`rotate(-90 16 ${top + chartHeight / 2})`}>Holdout observations (count)</text>
          <text x={left + chartWidth / 2} y={height - 5} textAnchor="middle" fontSize="9" fill="currentColor" opacity="0.8">Absolute robust residual score (1.4826 × MAD units)</text>
        </svg>
      </div>
      <figcaption id="anomaly-histogram-caption" className="text-xs leading-5 text-muted-foreground">Histogram of the measured absolute robust residual scores. The final bin includes overflow so infinite scores remain visible when the training MAD is zero.</figcaption>
      <details className="rounded-lg border border-border px-3 py-2">
        <summary className="cursor-pointer text-sm font-medium">Inspect histogram bin values in a table</summary>
        <div className="mt-3 max-h-80 overflow-auto rounded-md border border-border">
          <table className="w-full border-collapse text-left text-xs">
            <caption className="sr-only">Count of holdout observations per absolute robust residual score interval. The final interval includes scores at or above the chart limit and infinite zero-MAD scores.</caption>
            <thead className="sticky top-0 bg-muted"><tr>
              <th scope="col" className="p-2">Bin</th>
              <th scope="col" className="p-2">Score interval (1.4826 × MAD units)</th>
              <th scope="col" className="p-2">Holdout observations (count)</th>
            </tr></thead>
            <tbody>{counts.map((count, index) => {
              const start = (index / bins) * axisMax;
              const end = ((index + 1) / bins) * axisMax;
              const interval = index === bins - 1
                ? `[${start.toFixed(2)}, ${axisMax.toFixed(2)}) plus ≥${axisMax.toFixed(2)} and infinite scores`
                : `[${start.toFixed(2)}, ${end.toFixed(2)})`;
              return <tr key={index} className="border-t border-border">
                <th scope="row" className="p-2 font-normal">{index + 1}</th>
                <td className="p-2 tabular-nums">{interval}</td>
                <td className="p-2 tabular-nums">{count}</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

export default function ForecastLab() {
  const [draft, setDraft] = useState<ForecastConfig>(DEFAULT_CONFIG);
  const [result, setResult] = useState<ForecastResult | null>(null);
  const [error, setError] = useState("");
  const [isForecastRunning, setIsForecastRunning] = useState(false);
  const [forecastEstimate, setForecastEstimate] = useState<ComputeEstimate | null>(null);
  const [forecastRunMeta, setForecastRunMeta] = useState<{ runId: string; completedAt: string } | null>(null);
  const [anomalyThreshold, setAnomalyThreshold] = useState(4);
  const [anomalyPrediction, setAnomalyPrediction] = useState<"flagged" | "missed" | null>(null);
  const [anomalyPredictionChecked, setAnomalyPredictionChecked] = useState(false);
  const [anomalyActiveKind, setAnomalyActiveKind] = useState<"detected" | "injected" | null>(null);
  const [impulseMagnitude, setImpulseMagnitude] = useState(12);
  useEffect(() => { setAnomalyPredictionChecked(false); }, [anomalyThreshold, impulseMagnitude]);
  const [anomalyResult, setAnomalyResult] = useState<AnomalyResult | null>(null);
  const [anomalyError, setAnomalyError] = useState("");
  const [isAnomalyRunning, setIsAnomalyRunning] = useState(false);
  const [anomalyRunMeta, setAnomalyRunMeta] = useState<{ runId: string; completedAt: string } | null>(null);
  const [challengeGuess, setChallengeGuess] = useState("");
  const [challengeChecked, setChallengeChecked] = useState(false);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    forecasting: () => new Worker(new URL("./forecasting.worker.ts", import.meta.url), { type: "module", name: "confluence-forecasting" }),
  });
  const forecastRequestRef = useRef(0);
  const anomalyRequestRef = useRef(0);
  const activeForecastRunRef = useRef<string | null>(null);
  const activeAnomalyRunRef = useRef<string | null>(null);
  const isStale = result !== null && JSON.stringify(draft) !== JSON.stringify(result.config);
  const anomalyIsStale = anomalyResult !== null && (result === null ||
    JSON.stringify(result.config) !== JSON.stringify(anomalyResult.config)
    || anomalyResult.threshold !== anomalyThreshold
    || anomalyResult.impulseMagnitude !== impulseMagnitude
  );
  const anomalyHasNonFiniteScores = anomalyResult !== null && anomalyResult.scores.some((point) => !Number.isFinite(point.score));
  const actualFlagged: "flagged" | "missed" | null = !anomalyResult ? null : anomalyResult.metrics.truePositive > 0 ? "flagged" : "missed";
  const exportPythonAnomaly = () => {
    if (!anomalyResult) return;
    const fmtScore = (value: number) => (Number.isFinite(value) ? value.toFixed(4) : "float('inf')");
    const lines = [
      "# Recompute TP/FP/FN and precision/recall from the displayed scores in plain Python.",
      `threshold = ${anomalyResult.threshold}`,
      `scores = [${anomalyResult.scores.map((point) => fmtScore(point.score)).join(", ")}]`,
      `injected_flags = [${anomalyResult.scores.map((point) => (point.injected ? "True" : "False")).join(", ")}]`,
      "detected = [s >= threshold for s in scores]",
      "tp = sum(1 for d, inj in zip(detected, injected_flags) if d and inj)",
      "fp = sum(1 for d, inj in zip(detected, injected_flags) if d and not inj)",
      "fn = sum(1 for d, inj in zip(detected, injected_flags) if inj and not d)",
      "precision = tp / (tp + fp) if (tp + fp) > 0 else None",
      "recall = tp / (tp + fn) if (tp + fn) > 0 else None",
      `print(f"TP={tp} FP={fp} FN={fn} (lesson computed: TP={anomalyResult.metrics.truePositive} FP={anomalyResult.metrics.falsePositive} FN={anomalyResult.metrics.falseNegative})")`,
      `print(f"precision={precision} recall={recall} (lesson: {anomalyResult.metrics.precision === null ? "undefined" : anomalyResult.metrics.precision.toFixed(2)} / {anomalyResult.metrics.recall === null ? "undefined" : anomalyResult.metrics.recall.toFixed(2)})")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "anomaly-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const cancelForecast = useCallback(() => {
    forecastRequestRef.current += 1;
    if (activeForecastRunRef.current) void coordinatorRef.current?.cancel(activeForecastRunRef.current);
    activeForecastRunRef.current = null;
    setIsForecastRunning(false);
  }, []);

  const cancelAnomaly = useCallback(() => {
    anomalyRequestRef.current += 1;
    if (activeAnomalyRunRef.current) void coordinatorRef.current?.cancel(activeAnomalyRunRef.current);
    activeAnomalyRunRef.current = null;
    setIsAnomalyRunning(false);
  }, []);

  const startForecast = useCallback((config: ForecastConfig) => {
    if (activeForecastRunRef.current) void coordinatorRef.current?.cancel(activeForecastRunRef.current);
    const requestId = ++forecastRequestRef.current;
    setIsForecastRunning(true);
    setError("");
    setForecastEstimate(null);
    if (activeAnomalyRunRef.current) void coordinatorRef.current?.cancel(activeAnomalyRunRef.current);
    activeAnomalyRunRef.current = null;
    anomalyRequestRef.current += 1;
    setIsAnomalyRunning(false);
    setAnomalyResult(null);
    setAnomalyRunMeta(null);
    setAnomalyError("");
    setChallengeGuess("");
    setChallengeChecked(false);
    const started = coordinatorRef.current!.start<ForecastResult>("forecasting", { operation: "forecast", config: { ...config } }, () => undefined, (estimate) => {
      if (requestId === forecastRequestRef.current) setForecastEstimate(estimate);
    });
    activeForecastRunRef.current = started.runId;
    void started.promise.then(({ result: returned, provenance, completedAt }) => {
      if (requestId !== forecastRequestRef.current) return;
      if (provenance.algorithm !== "forecasting" || provenance.seed !== config.seed || !isForecastResult(returned, config)) {
        throw new Error("The forecasting worker returned output that does not match this configuration or its numerical result contract.");
      }
      setResult(returned);
      setForecastRunMeta({ runId: started.runId, completedAt });
      setIsForecastRunning(false);
      activeForecastRunRef.current = null;
    }).catch((runError: unknown) => {
      if (requestId !== forecastRequestRef.current || (runError instanceof DOMException && runError.name === "AbortError")) return;
      setError(runError instanceof Error ? runError.message : "Could not run this configuration.");
      setIsForecastRunning(false);
      activeForecastRunRef.current = null;
    });
  }, []);

  const startAnomaly = useCallback((series: number[], config: ForecastConfig, threshold: number, magnitude: number) => {
    if (activeAnomalyRunRef.current) void coordinatorRef.current?.cancel(activeAnomalyRunRef.current);
    const requestId = ++anomalyRequestRef.current;
    setIsAnomalyRunning(true);
    setAnomalyError("");
    const started = coordinatorRef.current!.start<unknown>("forecasting", {
      operation: "anomaly",
      series: [...series],
      config: { ...config },
      threshold,
      impulseMagnitude: magnitude,
    }, () => undefined, (estimate) => {
      if (requestId === anomalyRequestRef.current) setForecastEstimate(estimate);
    });
    activeAnomalyRunRef.current = started.runId;
    void started.promise.then(({ result: returned, provenance, completedAt }) => {
      if (requestId !== anomalyRequestRef.current) return;
      const decoded = decodeAnomalyResult(returned, series, config, threshold, magnitude);
      if (provenance.algorithm !== "forecasting" || provenance.seed !== config.seed || !decoded) {
        throw new Error("The anomaly worker returned output that does not match its series, configuration, or score contract.");
      }
      setAnomalyResult(decoded);
      setAnomalyRunMeta({ runId: started.runId, completedAt });
      setIsAnomalyRunning(false);
      activeAnomalyRunRef.current = null;
    }).catch((runError: unknown) => {
      if (requestId !== anomalyRequestRef.current || (runError instanceof DOMException && runError.name === "AbortError")) return;
      setAnomalyError(runError instanceof Error ? runError.message : "Could not score this anomaly experiment.");
      setIsAnomalyRunning(false);
      activeAnomalyRunRef.current = null;
    });
  }, []);

  useEffect(() => {
    startForecast(DEFAULT_CONFIG);
    return () => {
      forecastRequestRef.current += 1;
      anomalyRequestRef.current += 1;
      if (activeForecastRunRef.current) void coordinatorRef.current?.cancel(activeForecastRunRef.current);
      if (activeAnomalyRunRef.current) void coordinatorRef.current?.cancel(activeAnomalyRunRef.current);
    };
  }, [startForecast]);

  const update = (key: keyof ForecastConfig, value: number) => {
    setDraft((current) => ({ ...current, [key]: value }));
  };

  const resetForecast = () => {
    const config = { ...DEFAULT_CONFIG };
    setDraft(config);
    setAnomalyThreshold(4);
    setImpulseMagnitude(12);
    cancelAnomaly();
    startForecast(config);
  };

  const run = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    startForecast(draft);
  };

  const runAnomalyDetection = () => {
    if (!result || isStale) return;
    startAnomaly(result.series, result.config, anomalyThreshold, impulseMagnitude);
  };

  const resetAnomalyDetection = () => {
    const threshold = 4;
    const magnitude = 12;
    setAnomalyThreshold(threshold);
    setImpulseMagnitude(magnitude);
    if (!result || isStale) return;
    startAnomaly(result.series, result.config, threshold, magnitude);
  };

  const methods = result ? [
    { key: "naive" as const, name: "Naive", description: "Repeat the final training observation across the holdout." },
    { key: "seasonalNaive" as const, name: "Seasonal naive", description: "Repeat the final observed seasonal cycle; no holdout values are used." },
    { key: "linearTrend" as const, name: "Linear trend", description: `Ordinary least-squares line fitted on ${result.splitIndex} training observations.` },
  ] : [];
  const bestMaeMethod = result ? methods.reduce((best, method) => (
    result.metrics[method.key].mae < result.metrics[best.key].mae ? method : best
  ), methods[0]) : null;
  const equationHtml = useMemo(() => ({
    naive: katex.renderToString(NAIVE_TEX, { throwOnError: false }),
    seasonal: katex.renderToString(SEASONAL_TEX, { throwOnError: false }),
    trend: katex.renderToString(TREND_TEX, { throwOnError: false }),
    mae: katex.renderToString(MAE_TEX, { throwOnError: false }),
    smape: katex.renderToString(SMAPE_TEX, { throwOnError: false }),
    interval: katex.renderToString(INTERVAL_TEX, { throwOnError: false }),
    mad: katex.renderToString(MAD_TEX, { throwOnError: false }),
  }), []);
  const walkForward = useMemo(() => {
    if (!result) return null;
    try {
      return runWalkForwardEvaluation(result.series, { period: result.config.period });
    } catch {
      return null;
    }
  }, [result]);
  const [wfPrediction, setWfPrediction] = useState<string | null>(null);
  const [wfPredictionChecked, setWfPredictionChecked] = useState(false);
  const [wfActiveMethod, setWfActiveMethod] = useState<string | null>(null);
  useEffect(() => { setWfPredictionChecked(false); }, [result]);
  const actualWfBest: string | null = !walkForward ? null
    : walkForward.methods.reduce((best, method) => (walkForward.metrics[method].mae < walkForward.metrics[best].mae ? method : best), walkForward.methods[0]);
  const exportPythonWf = () => {
    if (!walkForward) return;
    const foldRows = walkForward.folds.map((fold) => `[${fold.actual.toFixed(4)}, ${fold.predictions.naive.toFixed(4)}, ${fold.predictions.seasonalNaive.toFixed(4)}, ${fold.predictions.linearTrend.toFixed(4)}]`);
    const lines = [
      "# Recompute walk-forward MAE/RMSE from the displayed folds in plain Python.",
      "import math",
      "# folds: [actual, naive, seasonalNaive, linearTrend] one-step predictions",
      `folds = [${foldRows.join(", ")}]`,
      "methods = ['naive', 'seasonalNaive', 'linearTrend']",
      "maes = {}",
      "for j, name in enumerate(methods, start=1):",
      "    errors = [row[0] - row[j] for row in folds]",
      "    maes[name] = sum(abs(e) for e in errors) / len(errors)",
      "    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))",
      "    print(f\"{name}: MAE recomputed={maes[name]:.3f} RMSE recomputed={rmse:.3f}\")",
      `print(f"lesson computed: naive MAE={walkForward.metrics.naive.mae.toFixed(3)} seasonal MAE={walkForward.metrics.seasonalNaive.mae.toFixed(3)} trend MAE={walkForward.metrics.linearTrend.mae.toFixed(3)}")`,
      `print(f"best by MAE recomputed: {min(maes, key=maes.get)} (lesson: ${actualWfBest})")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "walkforward-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const exportPython = () => {
    if (!result) return;
    const fmtList = (values: number[]) => `[${values.map((value) => value.toFixed(4)).join(", ")}]`;
    const lines = [
      "# Recompute the three baselines and their MAE on the holdout in plain Python.",
      `training = ${fmtList(result.training)}`,
      `actual = ${fmtList(result.actual)}`,
      `period = ${result.config.period}`,
      "n = len(training)",
      "horizon = len(actual)",
      "naive = [training[-1]] * horizon",
      "seasonal = [training[n - period + (h % period)] for h in range(horizon)]",
      "mean_t = (n - 1) / 2",
      "mean_y = sum(training) / n",
      "slope = sum((t - mean_t) * (training[t] - mean_y) for t in range(n)) / sum((t - mean_t) ** 2 for t in range(n))",
      "intercept = mean_y - slope * mean_t",
      "trend = [intercept + slope * (n + h) for h in range(horizon)]",
      "def mae(pred):",
      "    return sum(abs(a - p) for a, p in zip(actual, pred)) / horizon",
      `print(f"MAE naive recomputed={mae(naive):.3f} lesson computed: {result.metrics.naive.mae.toFixed(3)}")`,
      `print(f"MAE seasonal recomputed={mae(seasonal):.3f} lesson computed: {result.metrics.seasonalNaive.mae.toFixed(3)}")`,
      `print(f"MAE trend recomputed={mae(trend):.3f} lesson computed: {result.metrics.linearTrend.mae.toFixed(3)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "forecast-baselines-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <main className="min-h-screen bg-background text-foreground">
      <div className="mx-auto max-w-6xl space-y-7 px-4 py-8 md:px-8 md:py-12">
        <header className="space-y-3">
          <Link href="/app" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">← Back to the ML workspace</Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-semibold tracking-tight">Forecasting baselines</h1>
            <span className="rounded-full border border-border bg-muted/50 px-2.5 py-1 text-xs font-medium">Local · synthetic data</span>
          </div>
          <p className="max-w-3xl text-sm leading-6 text-muted-foreground">Start with simple forecasts and test them on later time steps. This experiment uses a seeded synthetic trend, sinusoid, and Gaussian noise; it does not use a public dataset or a remote model.</p>
        </header>

        <section className="rounded-xl border border-border bg-card p-5" aria-labelledby="steps-title">
          <h2 id="steps-title" className="text-sm font-semibold">How to run this lesson</h2>
          <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
            <li><strong className="text-foreground">1. Split chronologically</strong> — the first trainingFraction of points trains; the later holdout is never shuffled into training.</li>
            <li><strong className="text-foreground">2. Forecast three baselines</strong> — naive, seasonal naive, and least-squares trend from training values only.</li>
            <li><strong className="text-foreground">3. Score the holdout</strong> — MAE/RMSE/sMAPE on the same window; predict the winner before checking.</li>
          </ol>
        </section>

        <section className="grid gap-5 lg:grid-cols-[minmax(260px,0.72fr)_minmax(0,1.6fr)]">
          <form onSubmit={run} className="h-fit space-y-4 rounded-xl border border-border bg-card p-5" aria-labelledby="controls-title">
            <div>
              <h2 id="controls-title" className="text-lg font-semibold">Series and split</h2>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">Changing controls marks the displayed run stale. Run again to compute in a local browser worker.</p>
            </div>
            <fieldset className="space-y-2">
              <legend className="text-sm font-medium">Starting point</legend>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => setDraft({ ...DEFAULT_CONFIG })} className="rounded-md border border-border px-3 py-2 text-xs hover:bg-muted">Seasonal default</button>
                <button type="button" onClick={() => setDraft({ ...CONTRAST_CONFIG })} className="rounded-md border border-border px-3 py-2 text-xs hover:bg-muted">Noisy, weak seasonality</button>
                <button type="button" onClick={resetForecast} className="rounded-md border border-border px-3 py-2 text-xs hover:bg-muted">Reset and rerun default</button>
              </div>
              <p className="text-xs leading-5 text-muted-foreground">Presets update the draft; run the experiment to compute forecasts for the selected values.</p>
            </fieldset>
            <label className="block text-sm" htmlFor="forecast-length">Number of time steps</label>
            <input id="forecast-length" type="number" min={48} max={240} step={12} value={draft.length} onChange={(event) => update("length", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" />

            <label className="block text-sm" htmlFor="forecast-period">Seasonal period</label>
            <input id="forecast-period" type="number" min={2} max={24} value={draft.period} onChange={(event) => update("period", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" aria-describedby="forecast-period-help" />
            <p id="forecast-period-help" className="-mt-3 text-xs text-muted-foreground">Training needs at least two complete cycles.</p>

            <label className="block text-sm" htmlFor="forecast-training">Training fraction: {(draft.trainingFraction * 100).toFixed(0)}%</label>
            <input id="forecast-training" type="range" min={60} max={85} step={5} value={draft.trainingFraction * 100} onChange={(event) => update("trainingFraction", Number(event.target.value) / 100)} className="w-full accent-primary" />

            <label className="block text-sm" htmlFor="forecast-seed">Seed</label>
            <input id="forecast-seed" type="number" min={0} max={2147483647} value={draft.seed} onChange={(event) => update("seed", Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2" />

            <div className="grid grid-cols-2 gap-3">
              <label className="text-sm">Level
                <input type="number" step="0.5" min={-1000} max={1000} value={draft.level} onChange={(event) => update("level", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Trend / step
                <input type="number" step="0.05" min={-20} max={20} value={draft.trendPerStep} onChange={(event) => update("trendPerStep", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Seasonal amplitude
                <input type="number" step="0.5" min={0} max={100} value={draft.seasonalAmplitude} onChange={(event) => update("seasonalAmplitude", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
              <label className="text-sm">Noise standard deviation
                <input type="number" step="0.1" min={0} max={50} value={draft.noiseStd} onChange={(event) => update("noiseStd", Number(event.target.value))} className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2" />
              </label>
            </div>
            {error && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{error}</p>}
            {forecastEstimate && <ComputeEstimateNote estimate={forecastEstimate} />}
            <div className="flex gap-2">
              <button type="submit" disabled={isForecastRunning} className="flex-1 rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground disabled:opacity-50">{isForecastRunning ? "Computing locally…" : "Run local forecast"}</button>
              {isForecastRunning && <button type="button" onClick={cancelForecast} className="rounded-md border border-border px-4 py-2.5 text-sm">Cancel</button>}
            </div>
          </form>

          {result && bestMaeMethod ? <div className="space-y-5 rounded-xl border border-border bg-card p-5 md:p-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-lg font-semibold">Observed series and holdout</h2>
                <p className="text-xs text-muted-foreground">{result.config.length} points · {result.splitIndex} train · {result.actual.length} test · seed {result.config.seed}</p>
                {forecastRunMeta && <p className="mt-1 break-all text-xs text-muted-foreground">JavaScript Web Worker · run {forecastRunMeta.runId} · completed {forecastRunMeta.completedAt}</p>}
              </div>
              {(isStale || isForecastRunning) && <span role="status" className="rounded-full border border-amber-700/30 bg-amber-500/10 px-2.5 py-1 text-xs text-amber-900 dark:text-amber-200">{isForecastRunning ? "New run in progress · showing the last completed result" : "Displayed result is stale"}</span>}
            </div>
            <ForecastChart result={result} />
            <div className="overflow-x-auto">
              <table className="w-full min-w-[540px] border-collapse text-left text-sm">
                <caption className="mb-2 text-left text-sm font-semibold">Held-out errors, computed on the same chronological test window</caption>
                <thead><tr className="border-b border-border text-xs text-muted-foreground"><th scope="col" className="py-2 pr-3">Baseline</th><th scope="col" className="px-3 py-2">MAE ↓</th><th scope="col" className="px-3 py-2">RMSE ↓</th><th scope="col" className="px-3 py-2">sMAPE (%) ↓</th></tr></thead>
                <tbody>{methods.map((method) => {
                  const metric = result.metrics[method.key];
                  return <tr key={method.key} className="border-b border-border/70">
                    <th scope="row" className="py-3 pr-3 align-top font-medium"><span className="block">{method.name}</span><span className="mt-1 block max-w-xs text-xs font-normal leading-5 text-muted-foreground">{method.description}</span></th>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.mae.toFixed(3)}</td>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.rmse.toFixed(3)}</td>
                    <td className="px-3 py-3 font-mono tabular-nums">{metric.smapePercent.toFixed(2)}</td>
                  </tr>;
                })}</tbody>
              </table>
            </div>
            <p className="text-xs leading-5 text-muted-foreground">The seasonal-naive forecast repeats the final training cycle for the full holdout horizon. The linear trend fit uses training observations only. Lower error on this one synthetic split does not establish that a method is generally better.</p>
            <button type="button" onClick={exportPython} disabled={isStale} className="rounded-md border border-border px-4 py-2 text-sm font-medium hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50">Export Python</button>
            {forecastRunMeta && !isStale && !isForecastRunning && <SaveGuestLabArtifactButton title="ForecastLab" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: forecastRunMeta.runId,
              module_id: "forecasting",
              execution_mode: "live-local",
              created_at: forecastRunMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: "JavaScript Web Worker", algorithm: "forecasting", seed: result.config.seed },
              config_field: "config",
              payload: { config: { ...result.config }, result: result as unknown as Record<string, unknown> },
            })} />}
            <aside className="rounded-lg border border-border bg-background p-4" aria-live="polite">
              <h3 className="text-sm font-semibold">What to notice in this run</h3>
              <p className="mt-1 text-sm leading-6 text-muted-foreground">{bestMaeMethod.name} has the lowest measured MAE ({result.metrics[bestMaeMethod.key].mae.toFixed(3)}) on this specific holdout. The ranking can change when the trend, seasonal strength, noise, seed, or split changes.</p>
            </aside>
            <fieldset className="rounded-lg border border-border p-4">
              <legend className="px-1 text-sm font-semibold">Try it · predict the current result</legend>
              <label htmlFor="forecast-challenge" className="block text-sm text-muted-foreground">Which baseline has the lowest MAE on the displayed run?</label>
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <select id="forecast-challenge" value={challengeGuess} onChange={(event) => { setChallengeGuess(event.target.value); setChallengeChecked(false); }} className="min-w-48 rounded-md border border-border bg-background px-3 py-2 text-sm">
                  <option value="">Choose a baseline</option>
                  {methods.map((method) => <option key={method.key} value={method.key}>{method.name}</option>)}
                </select>
                <button type="button" onClick={() => setChallengeChecked(true)} disabled={!challengeGuess || isStale || isForecastRunning} className="rounded-md border border-border px-3 py-2 text-sm disabled:opacity-50">Check prediction</button>
                {challengeChecked && <span role="status" className="text-sm text-muted-foreground">{challengeGuess === bestMaeMethod.key ? `Correct: ${bestMaeMethod.name} has the lowest MAE in this run.` : `Not this run. ${bestMaeMethod.name} has the lowest measured MAE.`}</span>}
              </div>
              {isStale && <p className="mt-2 text-xs text-amber-800 dark:text-amber-200">Rerun the changed experiment before answering against its metrics.</p>}
            </fieldset>
          </div> : <div role={error ? "alert" : "status"} className="rounded-xl border border-border bg-card p-5 text-sm text-muted-foreground md:p-6">
            {error || (isForecastRunning ? "The local worker is generating the seeded series and computing the chronological holdout…" : "Run a forecast to inspect measured results.")}
          </div>}
        </section>

        {walkForward && (
            <section className="space-y-4 rounded-xl border border-border bg-card p-5 md:p-6" aria-labelledby="walkforward-title">
              <div>
                <h2 id="walkforward-title" className="text-lg font-semibold">Walk-forward validation with prediction intervals</h2>
                <p className="mt-1 max-w-3xl text-sm leading-6 text-muted-foreground">
                  Expanding-window one-step-ahead evaluation over the same series: every origin refits from past values only, and every 90% interval is the empirical quantile of that method&apos;s one-step residuals <em>before</em> the origin — <span role="math" aria-label="empirical residual interval" dangerouslySetInnerHTML={{ __html: equationHtml.interval }} /> — no leakage from the future. Coverage is measured, not assumed. Initial window {walkForward.initialTrain} points, {walkForward.folds.length} folds.
                </p>
              </div>

              <div className="rounded-lg border border-border bg-background p-4" aria-labelledby="wf-predict-title">
                <h3 id="wf-predict-title" className="text-sm font-semibold">Predict before you expand</h3>
                <p className="mt-1 text-sm leading-6 text-muted-foreground">
                  Under expanding-window one-step evaluation (a different protocol from the fixed-origin holdout above), which baseline achieves the lowest walk-forward MAE on this series? Rankings can differ between the two protocols. The check grades against the measured walk-forward metrics; a new forecast run resets your prediction.
                </p>
                <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Walk-forward best method prediction">
                  {methods.map((method) => (
                    <button key={method.key} type="button" aria-pressed={wfPrediction === method.key} onClick={() => { setWfPrediction(method.key); setWfPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted ${wfPrediction === method.key ? "bg-muted" : ""}`}>{method.name} wins</button>
                  ))}
                  <button type="button" onClick={() => setWfPredictionChecked(true)} disabled={!wfPrediction || !actualWfBest} className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
                </div>
                {wfPredictionChecked && actualWfBest && (
                  <p role="status" className="mt-2 text-sm">{wfPrediction === actualWfBest
                    ? `Correct: walk-forward MAE is lowest for ${methods.find((m) => m.key === actualWfBest)?.name} (${walkForward.metrics[actualWfBest].mae.toFixed(3)}).`
                    : `Not this time: walk-forward MAE is lowest for ${methods.find((m) => m.key === actualWfBest)?.name} (${walkForward.metrics[actualWfBest].mae.toFixed(3)}). Refitting every origin rewards methods that adapt as the window grows — compare with the fixed-origin winner above.`}</p>
                )}
                <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
                  <li><strong className="text-foreground">1. Expand the window</strong> — each origin refits on all past values only.</li>
                  <li><strong className="text-foreground">2. Forecast one step</strong> — interval from prior absolute residuals (≥8) at the 90% quantile.</li>
                  <li><strong className="text-foreground">3. Score coverage honestly</strong> — measured hits, not assumed nominal rates.</li>
                </ol>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Walk-forward method highlighting and export">
                <span className="font-medium">Highlight method:</span>
                {methods.map((method) => (
                  <button key={method.key} type="button" aria-pressed={wfActiveMethod === method.key} onClick={() => setWfActiveMethod((current) => (current === method.key ? null : method.key))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-muted ${wfActiveMethod === method.key ? "bg-muted text-foreground" : ""}`}>{method.name}</button>
                ))}
                <button type="button" onClick={exportPythonWf} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-muted">Export Python</button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[560px] border-collapse text-left text-sm">
                  <caption className="mb-2 text-left text-sm font-semibold">Walk-forward one-step errors and interval coverage (nominal 90%)</caption>
                  <thead><tr className="border-b border-border text-xs text-muted-foreground"><th scope="col" className="py-2 pr-3">Method</th><th scope="col" className="px-3 py-2">MAE ↓</th><th scope="col" className="px-3 py-2">RMSE ↓</th><th scope="col" className="px-3 py-2">Interval coverage</th><th scope="col" className="px-3 py-2">Mean width</th></tr></thead>
                  <tbody>{walkForward.methods.map((method) => {
                    const metric = walkForward.metrics[method];
                    return <tr key={method} style={wfActiveMethod !== null && wfActiveMethod !== method ? { opacity: 0.35 } : undefined} className="border-b border-border/70">
                      <th scope="row" className="py-3 pr-3 font-medium">{method}</th>
                      <td className="px-3 py-3 font-mono tabular-nums">{metric.mae.toFixed(3)}</td>
                      <td className="px-3 py-3 font-mono tabular-nums">{metric.rmse.toFixed(3)}</td>
                      <td className="px-3 py-3 font-mono tabular-nums">{metric.coverage === null ? "unavailable" : `${(metric.coverage * 100).toFixed(1)}% (${metric.coverageCount} folds)`}</td>
                      <td className="px-3 py-3 font-mono tabular-nums">{metric.meanIntervalWidth === null ? "—" : metric.meanIntervalWidth.toFixed(2)}</td>
                    </tr>;
                  })}</tbody>
                </table>
              </div>
              <p className="text-xs leading-5 text-muted-foreground">Unlike the single fixed-origin holdout above, walk-forward refits at every step — rankings here can differ, and interval coverage near (not exactly at) 90% is the honest expectation for empirical-residual intervals on noisy data.</p>
              <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
                <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): empirical-residual intervals and why coverage is only near 90%</summary>
                <p className="mt-2">
                  At each origin the interval is ŷ ± Q₀.₉(|e|) over that method&apos;s absolute one-step residuals from strictly earlier origins (at least 8 required, else no interval). This is distribution-free: no Gaussian assumption enters, only the observed residual magnitudes — but it buys honesty at a price. The interval is symmetric around the point forecast regardless of residual skew, its half-width is estimated from a growing but finite sample, and early folds have few residuals, so measured coverage over ~24 folds fluctuates binomially around the nominal 90% rather than hitting it exactly. Leaking even the current residual into its own interval would flatter coverage artificially; the strictly-before-origin rule is what makes the measured coverage a real out-of-sample statement. Expanding-window refits also change the estimand versus the fixed-origin holdout: each fold&apos;s forecast uses more data than the last, so walk-forward MAE averages over learning-curve positions the single split never visits.
                </p>
              </details>
              <p className="text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the walk-forward subsection: KaTeX empirical-interval formula, best-method prediction, step strip, expandable coverage derivation, method highlighting, Python fold recompute) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#anomaly-title">seasonal-residual anomaly detection below</a> (follow-up audit).</p>
            </section>
        )}

        <section className="space-y-5 rounded-xl border border-border bg-card p-5 md:p-6" aria-labelledby="anomaly-title">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="anomaly-title" className="text-lg font-semibold">Seasonal residual anomaly detection</h2>
              <p className="mt-1 max-w-3xl text-sm leading-6 text-muted-foreground">A fixed-origin seasonal-naive forecast repeats the final training cycle. The detector calibrates a robust center and scale from training residuals only, then scores later residuals using median absolute deviation (MAD). It never refits from holdout values.</p>
            </div>
            {anomalyIsStale && <span role="status" className="rounded-full border border-amber-700/30 bg-amber-500/10 px-2.5 py-1 text-xs text-amber-900 dark:text-amber-200">Anomaly result is stale</span>}
          </div>
          <div className="grid gap-4 md:grid-cols-[1fr_1fr_auto] md:items-end">
            <label className="block text-sm" htmlFor="anomaly-threshold">Threshold: {anomalyThreshold.toFixed(1)} robust standard deviations
              <input id="anomaly-threshold" type="range" min={1} max={10} step={0.5} value={anomalyThreshold} onChange={(event) => setAnomalyThreshold(Number(event.target.value))} className="mt-2 w-full accent-primary" aria-describedby="anomaly-threshold-help" />
              <span id="anomaly-threshold-help" className="block text-xs leading-5 text-muted-foreground">A point is flagged when its absolute robust residual score meets or exceeds this value.</span>
            </label>
            <label className="block text-sm" htmlFor="anomaly-injection">Injected holdout impulse (series units)
              <input id="anomaly-injection" type="number" min={1} max={1000} step={1} value={impulseMagnitude} onChange={(event) => setImpulseMagnitude(Number(event.target.value))} className="mt-2 w-full rounded-md border border-border bg-background px-3 py-2" />
              <span className="block text-xs leading-5 text-muted-foreground">One known positive anomaly is added at the midpoint of the holdout for measured detection/error counts.</span>
            </label>
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={runAnomalyDetection} disabled={!result || isStale || isForecastRunning || isAnomalyRunning} className="rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground disabled:opacity-50">{isAnomalyRunning ? "Scoring locally…" : "Run anomaly detector"}</button>
              <button type="button" onClick={resetAnomalyDetection} disabled={!result || isStale || isForecastRunning || isAnomalyRunning} className="rounded-md border border-border px-4 py-2.5 text-sm font-medium hover:bg-muted disabled:opacity-50">Reset</button>
              {isAnomalyRunning && <button type="button" onClick={cancelAnomaly} className="rounded-md border border-border px-4 py-2.5 text-sm">Cancel scoring</button>}
            </div>
          </div>
          <div className="rounded-lg border border-border bg-background p-4" aria-labelledby="anomaly-predict-title">
            <h3 id="anomaly-predict-title" className="text-sm font-semibold">Predict before you score</h3>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">
              At the current threshold and impulse size, predict whether the detector flags the one injected holdout point. The check grades against the measured true-positive count. Changing threshold or impulse resets your prediction.
            </p>
            <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Injected point prediction">
              <button type="button" aria-pressed={anomalyPrediction === "flagged"} onClick={() => { setAnomalyPrediction("flagged"); setAnomalyPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted ${anomalyPrediction === "flagged" ? "bg-muted" : ""}`}>injected point flagged</button>
              <button type="button" aria-pressed={anomalyPrediction === "missed"} onClick={() => { setAnomalyPrediction("missed"); setAnomalyPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-muted ${anomalyPrediction === "missed" ? "bg-muted" : ""}`}>injected point missed</button>
              <button type="button" onClick={() => setAnomalyPredictionChecked(true)} disabled={!anomalyPrediction || !anomalyResult || anomalyIsStale} className="rounded-md bg-primary px-3 py-1.5 text-xs font-semibold text-primary-foreground disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
            </div>
            {anomalyPredictionChecked && anomalyResult && actualFlagged && (
              <p role="status" className="mt-2 text-sm">{anomalyPrediction === actualFlagged
                ? `Correct: the injected point at holdout index ${anomalyResult.injectedIndex} was ${actualFlagged === "flagged" ? "flagged" : "missed"} (TP ${anomalyResult.metrics.truePositive} · FP ${anomalyResult.metrics.falsePositive}).`
                : `Not this time: the injected point was ${actualFlagged}. Compare its robust score in the timeline table with the threshold ${anomalyResult.threshold.toFixed(1)} — impulse size vs MAD scale decides detection.`}</p>
            )}
            <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
              <li><strong className="text-foreground">1. Calibrate on training</strong> — seasonal-naive residual median and MAD, holdout untouched.</li>
              <li><strong className="text-foreground">2. Score the holdout</strong> — robust scores against the fixed baseline and scale.</li>
              <li><strong className="text-foreground">3. Count honestly</strong> — one injected label: TP/FP/FN, precision/recall as measured.</li>
            </ol>
          </div>

          {anomalyRunMeta && <p className="break-all text-xs text-muted-foreground">JavaScript Web Worker · run {anomalyRunMeta.runId} · completed {anomalyRunMeta.completedAt}</p>}
          {isStale && <p role="status" className="text-xs text-amber-800 dark:text-amber-200">Run the forecast again before scoring changes to the underlying series configuration.</p>}
          {anomalyError && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{anomalyError}</p>}
          {isAnomalyRunning && <p role="status" className="text-sm text-muted-foreground">The local worker is calibrating on training residuals and scoring the fixed holdout…</p>}
          {anomalyResult ? <>
            <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Anomaly timeline highlighting and export">
              <span className="font-medium">Highlight:</span>
              <button type="button" aria-pressed={anomalyActiveKind === "detected"} onClick={() => setAnomalyActiveKind((current) => (current === "detected" ? null : "detected"))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-muted ${anomalyActiveKind === "detected" ? "bg-muted text-foreground" : ""}`}>detected set</button>
              <button type="button" aria-pressed={anomalyActiveKind === "injected"} onClick={() => setAnomalyActiveKind((current) => (current === "injected" ? null : "injected"))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-muted ${anomalyActiveKind === "injected" ? "bg-muted text-foreground" : ""}`}>injected point</button>
              <button type="button" onClick={exportPythonAnomaly} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-muted">Export Python</button>
            </div>
            <div className="grid gap-5 xl:grid-cols-[1.2fr_0.8fr]">
              <AnomalyTimeline result={anomalyResult} activeKind={anomalyActiveKind} />
              <AnomalyScoreHistogram result={anomalyResult} />
            </div>
            <div className="grid gap-4 md:grid-cols-2">
              <div className="rounded-lg border border-border p-4">
                <h3 className="text-sm font-semibold">Measured holdout detection</h3>
                <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
                  <dt className="text-muted-foreground">True positives</dt><dd className="font-mono tabular-nums">{anomalyResult.metrics.truePositive}</dd>
                  <dt className="text-muted-foreground">False positives</dt><dd className="font-mono tabular-nums">{anomalyResult.metrics.falsePositive}</dd>
                  <dt className="text-muted-foreground">False negatives</dt><dd className="font-mono tabular-nums">{anomalyResult.metrics.falseNegative}</dd>
                  <dt className="text-muted-foreground">Precision / recall</dt><dd className="font-mono tabular-nums">{anomalyResult.metrics.precision === null ? "undefined" : anomalyResult.metrics.precision.toFixed(2)} / {anomalyResult.metrics.recall === null ? "undefined" : anomalyResult.metrics.recall.toFixed(2)}</dd>
                  <dt className="text-muted-foreground">Injected holdout index</dt><dd className="font-mono tabular-nums">{anomalyResult.injectedIndex}</dd>
                  <dt className="text-muted-foreground">Training residual count</dt><dd className="font-mono tabular-nums">{anomalyResult.training.count}</dd>
                </dl>
                <p className="mt-3 text-xs leading-5 text-muted-foreground">Precision and recall are measured only against the one synthetic impulse label in this run. They are not estimates of real-world anomaly performance.</p>
              </div>
              <div className="rounded-lg border border-border p-4">
                <h3 className="text-sm font-semibold">What the score means</h3>
                <p className="mt-2 text-xs leading-5 text-muted-foreground"><span role="math" aria-label="robust MAD score" dangerouslySetInnerHTML={{ __html: equationHtml.mad }} /> — {anomalyResult.scoreDefinition}. The seasonal-naive baseline, residual median, and MAD are computed from the {anomalyResult.splitIndex} training points; all {anomalyResult.scores.length} later scores use the same fixed baseline and scale. The injected observation is excluded from fitting.</p>
                <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5">
                  <summary className="cursor-pointer font-semibold">Derivation (expandable): why 1.4826, and why MAD can be zero</summary>
                  <p className="mt-2">
                    For a Gaussian, the median absolute deviation satisfies MAD = Φ⁻¹(0.75)·σ ≈ 0.6745σ, so 1.4826·MAD is a consistent estimator of σ — the score is then in robust standard-deviation units, which is why the threshold slider reads directly in sigmas. Median/MAD have a 50% breakdown point: up to half the training residuals can be arbitrarily contaminated before the center/scale explode, unlike mean/SD whose breakdown point is 0%. The edge case is the same robustness turned against us: if more than half the training residuals are exactly equal (e.g., a perfectly repeating seasonal cycle), MAD = 0 and every nonzero deviation scores as infinite — visible in the histogram overflow bin and the reason such runs cannot be saved as finite JSON artifacts.
                  </p>
                </details>
                <p className="mt-2 text-xs leading-5 text-muted-foreground">This teaching detector may flag genuine but previously unseen changes in level or seasonality. A high score signals an unusual residual under this baseline; it does not explain cause or establish that an event is erroneous.</p>
                <p className="mt-2 text-xs leading-5 text-muted-foreground">Training residual median: {anomalyResult.training.median.toFixed(3)} · MAD: {anomalyResult.training.mad.toFixed(3)} · robust scale: {anomalyResult.training.robustScale.toFixed(3)}</p>
              </div>
            </div>
            {anomalyHasNonFiniteScores
              ? <p role="status" className="text-xs text-muted-foreground">This run contains infinite robust scores because the training MAD is zero. The local artifact format accepts finite JSON numbers only, so this run cannot be saved.</p>
              : anomalyRunMeta && !anomalyIsStale && !isAnomalyRunning && !isForecastRunning && <SaveGuestLabArtifactButton title="ForecastLab anomaly" buildEnvelope={() => createRunArtifactEnvelope({
                run_id: anomalyRunMeta.runId,
                module_id: "forecast-anomaly",
                execution_mode: "live-local",
                created_at: anomalyRunMeta.completedAt,
                engine_id: "JavaScriptEngine",
                provenance: { engine: "JavaScript Web Worker", algorithm: "forecasting", operation: "anomaly", seed: anomalyResult.config.seed },
                config_field: "config",
                payload: {
                  config: { forecast: { ...anomalyResult.config }, threshold: anomalyResult.threshold, impulseMagnitude: anomalyResult.impulseMagnitude },
                  result: anomalyResult as unknown as Record<string, unknown>,
                },
              })} />}
            {anomalyIsStale && <p className="text-xs text-amber-800 dark:text-amber-200">Controls changed after this run. Run the detector again to refresh its score distribution and counts.</p>}
          </> : <p className="rounded-md border border-dashed border-border p-4 text-sm text-muted-foreground">Run the detector to generate a holdout anomaly, score the fixed chronological series, and inspect the measured score distribution.</p>}
          <p className="text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the anomaly subsection: KaTeX robust-score formula, injected-point prediction, step strip, expandable 1.4826/breakdown derivation, timeline highlighting, SVG + Python exports) · live computation uses only the current browser page. <strong className="text-foreground">Forecasting page complete with this subsection (main baselines + walk-forward + anomaly).</strong></p>
        </section>

        <section className="grid gap-4 md:grid-cols-3" aria-label="Forecasting concepts">
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Chronology matters</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">{result ? `The first ${result.splitIndex} points train the baselines. Later points form the holdout.` : "The configured training window comes before every holdout time step."} Training is never shuffled across time.</p></article>
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Simple baselines first</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">A seasonal naive forecast repeats a cycle already observed before the holdout. A least-squares line estimates slope and intercept from training values only.</p></article>
          <article className="rounded-xl border border-border bg-card p-5"><h2 className="font-semibold">Error scale matters</h2><p className="mt-2 text-sm leading-6 text-muted-foreground">MAE and RMSE use the series units. sMAPE averages symmetric percentage error; an actual/prediction pair of zero contributes zero, with no denominator epsilon.</p></article>
        </section>

        <section className="rounded-xl border border-border bg-card p-5" aria-labelledby="forecast-math-title">
          <h2 id="forecast-math-title" className="font-semibold">Forecast equations and units</h2>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">For zero-based horizon offset <code>h</code>, naive uses <span role="math" aria-label="naive forecast" dangerouslySetInnerHTML={{ __html: equationHtml.naive }} />; seasonal naive uses <span role="math" aria-label="seasonal naive forecast" dangerouslySetInnerHTML={{ __html: equationHtml.seasonal }} />. Linear trend fits <span role="math" aria-label="least squares trend" dangerouslySetInnerHTML={{ __html: equationHtml.trend }} /> over training indices only. <span role="math" aria-label="MAE and RMSE" dangerouslySetInnerHTML={{ __html: equationHtml.mae }} /> (series units). <span role="math" aria-label="symmetric MAPE" dangerouslySetInnerHTML={{ __html: equationHtml.smape }} /> percent, with a zero contribution for the zero/zero case.</p>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">Here, T is the first holdout index, m is the configured seasonal period, and a/b are intercept/slope estimated from the training window. This is one fixed-origin synthetic holdout, not a walk-forward estimate of future performance.</p>
          <details className="mt-3 rounded-lg border border-border px-3 py-2">
            <summary className="cursor-pointer text-sm font-medium">Derivation (expandable): least-squares slope, seasonal wrap, and why the split must stay chronological</summary>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              The trend slope above is the least-squares solution: minimizing Σ(yₜ−a−bt)² over the training window, setting the partial derivatives to zero gives b = Σ(t−t̄)(yₜ−ȳ)/Σ(t−t̄)² and a = ȳ−b·t̄ — the line through the centroid (t̄,ȳ) whose tilt matches the covariance of time and value. Extrapolation then evaluates that same line at holdout indices, which is exactly why a strong training trend can overshoot when the holdout flattens. Seasonal naive wraps the last observed cycle: offset h reads position T−m+(h mod m), so h=0..m−1 replays the final cycle verbatim and later offsets repeat it — no holdout value ever enters, and a cycle that was atypical costs every horizon. The chronological split is not cosmetic: shuffling would let future observations (including the seasonal phase at each holdout time) leak into training, flattering every method and destroying the forecast semantics — each ŷ(T+h) may only use indices &lt; T. sMAPE&apos;s denominator |y|+|ŷ| makes it symmetric and bounded by 200%, but it is undefined at y=ŷ=0; this lab defines that single term as 0% contribution rather than inventing an epsilon, so a flat zero series scores 0% instead of NaN.
            </p>
          </details>
        </section>

        <footer className="space-y-2 border-t border-border pt-4 text-xs leading-5 text-muted-foreground">
          <p>{result ? result.provenance : "The seeded synthetic series is computed locally."} The forecasting comparison itself uses the unmodified series. The separate detector adds one explicitly labeled positive holdout impulse; no claim is made about real-world anomaly performance. Walk-forward folds, prediction intervals, and imported datasets remain out of scope.</p>
          <p>Reference: <a className="underline underline-offset-4 hover:text-foreground" href="https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html" target="_blank" rel="noreferrer">scikit-learn 1.6.1 TimeSeriesSplit documentation</a>.</p>
          <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the main baseline lesson: KaTeX forecast/error formulas, step strip, expandable OLS/seasonal/leakage derivation, chart legend highlighting, SVG + Python recompute exports) · live computation uses only the current browser page. Walk-forward and anomaly sections above are follow-up audits.</p>
          <nav aria-label="Next concept">
            <p><span className="font-semibold text-foreground">Next concept:</span> <Link href="/labs/reinforcement" className="font-medium underline underline-offset-2 hover:text-foreground">reinforcement learning</Link> — forecasting predicts the next values; RL chooses actions whose consequences unfold over time.</p>
          </nav>
        </footer>
      </div>
    </main>
  );
}
