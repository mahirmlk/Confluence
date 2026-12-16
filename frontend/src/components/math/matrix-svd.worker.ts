import { inspectMatrixSvd, MATRIX_SVD_LIMITS, type MatrixSvdInspection } from "@confluence/math-core/matrix-svd-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  request_id: number;
  run_id: string;
  attempt_id: string;
};
type ValidRunRequest = RunRequest & {
  type: "run";
  matrix: number[][];
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isMatrix(value: unknown): value is [[number, number], [number, number]] {
  return Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
    && Object.keys(value).length === MATRIX_SVD_LIMITS.dimension
    && Object.keys(value).every((key, index) => key === String(index))
    && value.length === MATRIX_SVD_LIMITS.dimension
    && value.every((row) => Array.isArray(row) && Object.getPrototypeOf(row) === Array.prototype
      && Object.keys(row).length === MATRIX_SVD_LIMITS.dimension
      && Object.keys(row).every((key, index) => key === String(index))
      && row.length === MATRIX_SVD_LIMITS.dimension
      && row.every((entry) => isFiniteNumber(entry) && Math.abs(entry) <= MATRIX_SVD_LIMITS.entryMagnitude));
}

function parseIdentity(value: unknown): RunRequest | null {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return null;
  const message = value as Record<string, unknown>;
  if (Object.keys(message).length !== 5
    || !["type", "request_id", "run_id", "attempt_id", "matrix"].every((key) => Object.hasOwn(message, key))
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
  if (!isMatrix(message.matrix)) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The SVD request must contain a finite 2×2 matrix with entries from -3 through 3." });
    return;
  }
  const request = message as unknown as ValidRunRequest;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "Matrix SVD accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: MatrixSvdInspection = inspectMatrixSvd(request.matrix);
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "matrix-svd",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local SVD calculation failed safely.").slice(0, 4096),
    });
  }
});
