import { inspectChainRule, CHAIN_RULE_ACTIVATIONS, CHAIN_RULE_LIMITS, type ChainRuleInspection } from "@confluence/math-core/chain-rule-core";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  request_id: number;
  run_id: string;
  attempt_id: string;
};
type ValidRunRequest = RunRequest & {
  type: "run";
  x: number;
  w: number;
  b: number;
  target: number;
  lr: number;
  activation: string;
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
  if (Object.keys(message).length !== 10
    || !["type", "request_id", "run_id", "attempt_id", "x", "w", "b", "target", "lr", "activation"].every((key) => Object.hasOwn(message, key))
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
  const bound = CHAIN_RULE_LIMITS.bound;
  if (!isBounded(message.x, bound) || !isBounded(message.w, bound) || !isBounded(message.b, bound)
    || !isBounded(message.target, bound)
    || !isBounded(message.lr, CHAIN_RULE_LIMITS.maxLearningRate) || (message.lr as number) < 0
    || typeof message.activation !== "string" || !CHAIN_RULE_ACTIVATIONS.includes(message.activation)) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The chain-rule request must contain x, w, b, target in [-5, 5], lr in [0, 1], and a supported activation." });
    return;
  }
  const request = message as unknown as ValidRunRequest;
  workerScope.postMessage({ ...eventBase(request, 1), type: "queued", message: "Chain-rule request accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(request, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result: ChainRuleInspection = inspectChainRule({
      x: request.x, w: request.w, b: request.b, target: request.target, lr: request.lr, activation: request.activation,
    });
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "chain-rule",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local chain-rule calculation failed safely.").slice(0, 4096),
    });
  }
});
