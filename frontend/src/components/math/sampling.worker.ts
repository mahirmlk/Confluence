import { inspectSampling, SAMPLING_LIMITS, type SamplingInspection } from "@confluence/math-core/sampling-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  request_id: number;
  run_id: string;
  attempt_id: string;
};
type ValidRunRequest = RunRequest & {
  type: "run";
  mean: number;
  stdDev: number;
  sampleSize: number;
  seed: number;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

function parseIdentity(value: unknown): RunRequest | null {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return null;
  const message = value as Record<string, unknown>;
  if (Object.keys(message).length !== 8
    || !["type", "request_id", "run_id", "attempt_id", "mean", "stdDev", "sampleSize", "seed"].every((key) => Object.hasOwn(message, key))
    || message.type !== "run"
    || !Number.isInteger(message.request_id) || (message.request_id as number) < 1 || (message.request_id as number) > 2_147_483_647
    || typeof message.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.run_id)
    || typeof message.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.attempt_id)) return null;
  return message as unknown as RunRequest;
}

function eventBase(request: RunRequest, sequence: number) {
  return {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: request.run_id,
    attempt_id: request.attempt_id,
    request_id: request.request_id,
    sequence,
    timestamp: new Date().toISOString(),
    source: "JavaScript Web Worker" as const,
  } as const;
}

workerScope.addEventListener("message", (event) => {
  const identity = parseIdentity(event.data);
  if (!identity) return;
  const message = event.data as Record<string, unknown>;
  const valid = typeof message.mean === "number" && Number.isFinite(message.mean) && Math.abs(message.mean) <= 5
    && typeof message.stdDev === "number" && Number.isFinite(message.stdDev)
    && (message.stdDev as number) >= 0.1 && (message.stdDev as number) <= 5
    && Number.isInteger(message.sampleSize) && (message.sampleSize as number) >= 2
    && (message.sampleSize as number) <= SAMPLING_LIMITS.maxSampleSize
    && Number.isInteger(message.seed) && (message.seed as number) >= 0 && (message.seed as number) <= 9_999;
  if (!valid) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The sampling request must contain mean in [-5, 5], stdDev in [0.1, 5], integer sampleSize in [2, 200], and integer seed in [0, 9999]." });
    return;
  }
  const request = message as unknown as ValidRunRequest;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "Sampling request accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: SamplingInspection = inspectSampling({
      mean: request.mean, stdDev: request.stdDev, sampleSize: request.sampleSize, seed: request.seed,
    });
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "sampling-statistics",
        seed: result.seed,
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local sampling calculation failed safely.").slice(0, 4096),
    });
  }
});
