import { runAnomalyExperiment, runForecastExperiment, type ForecastConfig } from "../../../lib/forecast/baselines.mjs";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../../lib/compute/worker-contract";

type RunIdentity = { request_id: number; run_id: string; attempt_id: string };
type ForecastRequest = RunIdentity & {
  type: "run";
  operation: "forecast";
  config: ForecastConfig;
};
type AnomalyRequest = RunIdentity & {
  type: "run";
  operation: "anomaly";
  config: ForecastConfig;
  series: number[];
  threshold: number;
  impulseMagnitude: number;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;
const CONFIG_KEYS = ["length", "period", "trainingFraction", "seed", "level", "trendPerStep", "seasonalAmplitude", "noiseStd"];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function hasValidConfig(value: unknown): value is ForecastConfig {
  if (!isPlainRecord(value) || Object.keys(value).length !== CONFIG_KEYS.length || CONFIG_KEYS.some((key) => !Object.hasOwn(value, key))) return false;
  const config = value as unknown as ForecastConfig;
  if (!Number.isInteger(config.length) || config.length < 48 || config.length > 240
    || !Number.isInteger(config.period) || config.period < 2 || config.period > 24
    || typeof config.trainingFraction !== "number" || !Number.isFinite(config.trainingFraction) || config.trainingFraction < 0.6 || config.trainingFraction > 0.85
    || !Number.isInteger(config.seed) || config.seed < 0 || config.seed > 2_147_483_647
    || typeof config.level !== "number" || !Number.isFinite(config.level) || Math.abs(config.level) > 1_000
    || typeof config.trendPerStep !== "number" || !Number.isFinite(config.trendPerStep) || Math.abs(config.trendPerStep) > 20
    || typeof config.seasonalAmplitude !== "number" || !Number.isFinite(config.seasonalAmplitude) || config.seasonalAmplitude < 0 || config.seasonalAmplitude > 100
    || typeof config.noiseStd !== "number" || !Number.isFinite(config.noiseStd) || config.noiseStd < 0 || config.noiseStd > 50) return false;
  const trainSize = Math.floor(config.length * config.trainingFraction);
  return trainSize >= 2 * config.period && trainSize < config.length;
}

function safeIdentity(value: unknown): RunIdentity | null {
  if (!isPlainRecord(value)) return null;
  if (!Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)) return null;
  return { request_id: value.request_id as number, run_id: value.run_id, attempt_id: value.attempt_id };
}

function parseRequest(value: unknown): ForecastRequest | AnomalyRequest | null {
  if (!isPlainRecord(value) || value.type !== "run" || !hasValidConfig(value.config)
    || !Number.isInteger(value.request_id) || typeof value.run_id !== "string" || typeof value.attempt_id !== "string") return null;
  if (value.operation === "forecast") {
    if (Object.keys(value).length !== 6 || Object.keys(value).some((key) => !["type", "request_id", "run_id", "attempt_id", "operation", "config"].includes(key))) return null;
    return value as unknown as ForecastRequest;
  }
  if (value.operation !== "anomaly" || Object.keys(value).length !== 9
    || Object.keys(value).some((key) => !["type", "request_id", "run_id", "attempt_id", "operation", "config", "series", "threshold", "impulseMagnitude"].includes(key))) return null;
  if (!Array.isArray(value.series) || Object.getPrototypeOf(value.series) !== Array.prototype
    || Object.keys(value.series).length !== value.config.length || !Object.keys(value.series).every((key, index) => key === String(index)) || value.series.length !== value.config.length
    || !value.series.every((point) => typeof point === "number" && Number.isFinite(point) && Math.abs(point) <= 10_000)
    || typeof value.threshold !== "number" || !Number.isFinite(value.threshold) || value.threshold < 1 || value.threshold > 10
    || typeof value.impulseMagnitude !== "number" || !Number.isFinite(value.impulseMagnitude) || value.impulseMagnitude < 1 || value.impulseMagnitude > 1_000) return null;
  return value as unknown as AnomalyRequest;
}

function eventBase(identity: RunIdentity, sequence: number) {
  return {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: identity.run_id,
    attempt_id: identity.attempt_id,
    request_id: identity.request_id,
    sequence,
    timestamp: new Date().toISOString(),
    source: "JavaScript Web Worker" as const,
  } as const;
}

workerScope.addEventListener("message", (event) => {
  const identity = safeIdentity(event.data);
  if (!identity) return;
  const request = parseRequest(event.data);
  if (!request) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The forecast request is outside the exact bounded worker schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "Forecasting request accepted by the local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    let transportResult: Record<string, unknown>;
    if (request.operation === "forecast") {
      transportResult = runForecastExperiment(request.config) as unknown as Record<string, unknown>;
    } else {
      const result = runAnomalyExperiment(request.series, request.config, { threshold: request.threshold, impulseMagnitude: request.impulseMagnitude });
      transportResult = {
        ...result,
        scores: result.scores.map((score) => ({ ...score, score: score.score === Number.POSITIVE_INFINITY ? "positive-infinity" : score.score })),
      } as unknown as Record<string, unknown>;
    }
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result: transportResult,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "forecasting",
        seed: request.config.seed,
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local forecast calculation failed safely.").slice(0, 4_096),
    });
  }
});
