import { estimateEfficiency, validateEfficiencyConfig, type EfficiencyConfig } from "../../../lib/llm/inference-efficiency.mjs";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../../lib/compute/worker-contract";

type RunIdentity = { request_id: number; run_id: string; attempt_id: string };
type EfficiencyRequest = RunIdentity & { type: "run"; config: EfficiencyConfig };
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;
const REQUEST_KEYS = ["type", "request_id", "run_id", "attempt_id", "config"];
const CONFIG_KEYS = ["hiddenSize", "layers", "queryHeads", "kvHeads", "batchSize", "promptTokens", "generatedTokens", "vocabularySize", "ffnMultiplier", "tileSize"];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function safeIdentity(value: unknown): RunIdentity | null {
  if (!isPlainRecord(value)
    || !Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)) return null;
  return { request_id: value.request_id as number, run_id: value.run_id, attempt_id: value.attempt_id };
}

function parseRequest(value: unknown): EfficiencyRequest | null {
  if (!isPlainRecord(value) || Object.keys(value).length !== REQUEST_KEYS.length
    || REQUEST_KEYS.some((key) => !Object.hasOwn(value, key))
    || Object.keys(value).some((key) => !REQUEST_KEYS.includes(key)) || value.type !== "run"
    || !Number.isInteger(value.request_id) || typeof value.run_id !== "string" || typeof value.attempt_id !== "string"
    || !isPlainRecord(value.config) || Object.keys(value.config).length !== CONFIG_KEYS.length
    || CONFIG_KEYS.some((key) => !Object.hasOwn(value.config as Record<string, unknown>, key))) return null;
  try {
    validateEfficiencyConfig(value.config as unknown as EfficiencyConfig);
  } catch {
    return null;
  }
  return value as unknown as EfficiencyRequest;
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
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The inference efficiency request is outside the exact bounded worker schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "Analytic inference estimates accepted by the local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result = estimateEfficiency(request.config);
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "inference-efficiency",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local efficiency estimate failed safely.").slice(0, 4_096),
    });
  }
});
