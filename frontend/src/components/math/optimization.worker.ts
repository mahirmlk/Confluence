import { inspectOptimization, OPTIMIZATION_METHODS, OPTIMIZATION_LIMITS, type OptimizationInspection } from "@confluence/math-core/optimization-core";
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
  startX: number;
  startY: number;
  method: string;
  lr: number;
  steps: number;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

function inRange(value: unknown, min: number, max: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= min && value <= max;
}

function parseIdentity(value: unknown): RunRequest | null {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return null;
  const message = value as Record<string, unknown>;
  if (Object.keys(message).length !== 11
    || !["type", "request_id", "run_id", "attempt_id", "a", "b", "startX", "startY", "method", "lr", "steps"].every((key) => Object.hasOwn(message, key))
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
  const valid = inRange(message.a, OPTIMIZATION_LIMITS.curvatureMin, OPTIMIZATION_LIMITS.curvatureMax)
    && inRange(message.b, OPTIMIZATION_LIMITS.curvatureMin, OPTIMIZATION_LIMITS.curvatureMax)
    && inRange(message.startX, -OPTIMIZATION_LIMITS.startBound, OPTIMIZATION_LIMITS.startBound)
    && inRange(message.startY, -OPTIMIZATION_LIMITS.startBound, OPTIMIZATION_LIMITS.startBound)
    && inRange(message.lr, OPTIMIZATION_LIMITS.lrMin, OPTIMIZATION_LIMITS.lrMax)
    && typeof message.method === "string" && OPTIMIZATION_METHODS.includes(message.method)
    && Number.isInteger(message.steps) && (message.steps as number) >= 1 && (message.steps as number) <= OPTIMIZATION_LIMITS.maxSteps;
  if (!valid) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The optimization request is outside its bounded configuration schema." });
    return;
  }
  const request = message as unknown as ValidRunRequest;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "Optimization request accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: OptimizationInspection = inspectOptimization({
      a: request.a, b: request.b, startX: request.startX, startY: request.startY,
      method: request.method, lr: request.lr, steps: request.steps,
    });
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "optimization",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local optimization calculation failed safely.").slice(0, 4096),
    });
  }
});
