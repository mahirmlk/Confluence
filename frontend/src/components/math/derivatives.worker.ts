import { inspectDerivatives, DERIVATIVES_LIMITS, type DerivativesInspection } from "@confluence/math-core/derivatives-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  request_id: number;
  run_id: string;
  attempt_id: string;
};
type ValidRunRequest = RunRequest & {
  type: "run";
  a: number;
  b: number;
  c: number;
  d: number;
  x: number;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

function isBounded(value: unknown, bound: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= bound;
}

function parseIdentity(value: unknown): RunRequest | null {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return null;
  const message = value as Record<string, unknown>;
  if (Object.keys(message).length !== 9
    || !["type", "request_id", "run_id", "attempt_id", "a", "b", "c", "d", "x"].every((key) => Object.hasOwn(message, key))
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
  const bound = DERIVATIVES_LIMITS.coefficientBound;
  if (!isBounded(message.a, bound) || !isBounded(message.b, bound) || !isBounded(message.c, bound)
    || !isBounded(message.d, bound) || !isBounded(message.x, DERIVATIVES_LIMITS.xBound)) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The derivatives request must contain coefficients a, b, c, d and point x, all finite and within [-3, 3]." });
    return;
  }
  const request = message as unknown as ValidRunRequest;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "Derivatives request accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: DerivativesInspection = inspectDerivatives({
      a: request.a, b: request.b, c: request.c, d: request.d, x: request.x,
    });
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "derivatives",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local derivatives calculation failed safely.").slice(0, 4096),
    });
  }
});
