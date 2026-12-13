import { runFlowMatchingExperiment, validateFlowOptions, type FlowMatchingOptions } from "@confluence/generative-core/flow-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../../lib/compute/worker-contract";

type RunRequest = { type: "run"; request_id: number; run_id: string; attempt_id: string; options: FlowMatchingOptions };
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<RunRequest>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;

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

function hasExactOptions(value: unknown): value is FlowMatchingOptions {
  if (typeof value !== "object" || value === null || Array.isArray(value) || Object.getPrototypeOf(value) !== Object.prototype) return false;
  const options = value as Record<string, unknown>;
  if (Object.keys(options).length !== 5
    || !["targetId", "particleCount", "steps", "method", "seed"].every((key) => Object.hasOwn(options, key))) return false;
  try {
    validateFlowOptions(options);
    return true;
  } catch {
    return false;
  }
}

workerScope.addEventListener("message", (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || Object.keys(message).length !== 5
    || !["type", "request_id", "run_id", "attempt_id", "options"].every((key) => Object.hasOwn(message, key))
    || !Number.isInteger(message.request_id) || message.request_id < 1 || message.request_id > 2_147_483_647
    || typeof message.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.run_id)
    || typeof message.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.attempt_id)) return;
  if (!hasExactOptions(message.options)) {
    workerScope.postMessage({ ...eventBase(message, 1), type: "error", message: "The flow-matching request does not match its bounded configuration schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(message, 1), type: "queued", message: "Flow-matching run accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(message, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result = runFlowMatchingExperiment(message.options);
    workerScope.postMessage({
      ...eventBase(message, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "flow-matching",
        seed: result.config.seed,
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(message, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local flow-matching run failed safely.").slice(0, 4096) || "The local flow-matching run failed safely.",
    });
  }
});
