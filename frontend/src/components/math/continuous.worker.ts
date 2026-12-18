import { inspectContinuous, CONTINUOUS_LIMITS, type ContinuousInspection, type ContinuousRequest } from "@confluence/math-core/continuous-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  request_id: number;
  run_id: string;
  attempt_id: string;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

function parseIdentity(value: unknown): RunRequest | null {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return null;
  const message = value as Record<string, unknown>;
  if (message.type !== "run"
    || !Number.isInteger(message.request_id) || (message.request_id as number) < 1 || (message.request_id as number) > 2_147_483_647
    || typeof message.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.run_id)
    || typeof message.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.attempt_id)) return null;
  return message as unknown as RunRequest;
}

function parseRequest(message: Record<string, unknown>): ContinuousRequest | null {
  const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value);
  if (message.distribution === "normal") {
    if (Object.keys(message).length !== 9 || !["mean", "stdDev", "a", "b"].every((key) => Object.hasOwn(message, key))) return null;
    const { mean, stdDev, a, b } = message as { mean: unknown; stdDev: unknown; a: unknown; b: unknown };
    if (!finite(mean) || Math.abs(mean as number) > CONTINUOUS_LIMITS.maxMeanAbs) return null;
    if (!finite(stdDev) || (stdDev as number) < CONTINUOUS_LIMITS.minStdDev || (stdDev as number) > CONTINUOUS_LIMITS.maxStdDev) return null;
    if (!finite(a) || !finite(b) || Math.abs(a as number) > 30 || Math.abs(b as number) > 30 || (a as number) > (b as number)) return null;
    return { distribution: "normal", mean: mean as number, stdDev: stdDev as number, a: a as number, b: b as number };
  }
  if (message.distribution === "exponential") {
    if (Object.keys(message).length !== 8 || !["rate", "a", "b"].every((key) => Object.hasOwn(message, key))) return null;
    const { rate, a, b } = message as { rate: unknown; a: unknown; b: unknown };
    if (!finite(rate) || (rate as number) < CONTINUOUS_LIMITS.minRate || (rate as number) > CONTINUOUS_LIMITS.maxRate) return null;
    if (!finite(a) || !finite(b) || (a as number) < 0 || Math.abs(b as number) > 30 || (a as number) > (b as number)) return null;
    return { distribution: "exponential", rate: rate as number, a: a as number, b: b as number };
  }
  return null;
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
  const parsed = parseRequest(event.data as Record<string, unknown>);
  if (!parsed) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The continuous-distribution request is outside the supported local bounds." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "Continuous-distribution request accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: ContinuousInspection = inspectContinuous(parsed);
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "continuous-distributions",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local continuous-distribution calculation failed safely.").slice(0, 4096),
    });
  }
});
