export interface ForecastConfig {
  length: number;
  period: number;
  trainingFraction: number;
  seed: number;
  level: number;
  trendPerStep: number;
  seasonalAmplitude: number;
  noiseStd: number;
}
export interface ForecastMetrics {
  count: number;
  mae: number;
  rmse: number;
  smapePercent: number;
  smapeZeroZeroContribution: string;
}
export interface ForecastResult {
  config: ForecastConfig;
  series: number[];
  source: string;
  provenance: string;
  splitIndex: number;
  training: number[];
  actual: number[];
  predictions: { naive: number[]; seasonalNaive: number[]; linearTrend: number[] };
  trendFit: { slope: number; intercept: number };
  evaluation: string;
  metrics: { naive: ForecastMetrics; seasonalNaive: ForecastMetrics; linearTrend: ForecastMetrics };
}
export interface AnomalyScore {
  index: number;
  observed: number;
  baseline: number;
  residual: number;
  score: number;
  detected: boolean;
  injected: boolean;
}
export interface AnomalyResult {
  config: ForecastConfig;
  series: number[];
  splitIndex: number;
  period: number;
  injectedIndex: number;
  impulseMagnitude: number;
  threshold: number;
  training: { residuals: number[]; median: number; mad: number; robustScale: number; count: number };
  scores: AnomalyScore[];
  metrics: { truePositive: number; falsePositive: number; falseNegative: number; precision: number | null; recall: number | null };
  evaluation: string;
  scoreDefinition: string;
}
export const FORECAST_LIMITS: Readonly<Record<string, number>>;
export const FORECAST_PROVENANCE: string;
export function createRandom(seed: number): () => number;
export function generateSyntheticSeries(config: ForecastConfig): { values: number[]; seed: number; source: string };
export function fitLinearTrend(trainingValues: number[]): { slope: number; intercept: number };
export function forecastBaselines(series: number[] | { values: number[] }, config: ForecastConfig): Omit<ForecastResult, "config" | "series" | "source" | "provenance">;
export function forecastMetrics(actual: number[], predicted: number[]): ForecastMetrics;
export function runForecastExperiment(config: ForecastConfig): ForecastResult;
export function runAnomalyExperiment(series: number[], config: ForecastConfig, options?: { threshold?: number; impulseMagnitude?: number }): AnomalyResult;
