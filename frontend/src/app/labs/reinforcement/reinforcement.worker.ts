import { compareAlgorithms, trainTd, validateGrid, type Algorithm, type GridConfig } from "@confluence/rl-core/gridworld";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunRequest = {
  type: "run";
  request_id: number;
  run_id: string;
  attempt_id: string;
  operation: "train" | "compare";
  config: GridConfig;
  algorithm?: Algorithm;
  options: Record<string, unknown>;
};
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

function exactObject(value: unknown, keys: readonly string[]): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    && Object.getPrototypeOf(value) === Object.prototype
    && Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}
function boundedNumber(value: unknown, min: number, max: number, integer = false): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= min && value <= max && (!integer || Number.isInteger(value));
}
function validateRequest(message: RunRequest): boolean {
  if (!message || !["train", "compare"].includes(message.operation)
    || !exactObject(message.config, ["width", "height", "start", "goal", "obstacles", "slipProbability", "stepReward", "goalReward", "discount"])
    || !exactObject(message.options, message.operation === "train"
      ? ["seed", "interactionBudget", "alpha", "epsilon", "maxEpisodeSteps"]
      : ["seeds", "interactionBudget", "alpha", "epsilon", "evaluationEpisodes", "maxEpisodeSteps"])) return false;
  try { validateGrid(message.config); } catch { return false; }
  const options = message.options;
  if (!boundedNumber(options.interactionBudget, 0, 5_000, true)
    || !boundedNumber(options.alpha, 0.01, 1)
    || !boundedNumber(options.epsilon, 0, 1)
    || !boundedNumber(options.maxEpisodeSteps, 1, 100, true)) return false;
  if (message.operation === "train") {
    return exactObject(options, ["seed", "interactionBudget", "alpha", "epsilon", "maxEpisodeSteps"])
      && (message.algorithm === "q-learning" || message.algorithm === "sarsa")
      && boundedNumber(options.seed, 0, 2_147_483_647, true);
  }
  return message.algorithm === undefined
    && exactObject(options, ["seeds", "interactionBudget", "alpha", "epsilon", "evaluationEpisodes", "maxEpisodeSteps"])
    && Array.isArray(options.seeds) && options.seeds.length === 4
    && options.seeds.every((seed) => boundedNumber(seed, 0, 2_147_483_647, true))
    && new Set(options.seeds).size === options.seeds.length
    && boundedNumber(options.evaluationEpisodes, 1, 100, true);
}

workerScope.addEventListener("message", (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || Object.keys(message).length !== (message.operation === "train" ? 8 : 7)
    || !["type", "request_id", "run_id", "attempt_id", "operation", "config", "options", ...(message.operation === "train" ? ["algorithm"] : [])].every((key) => Object.hasOwn(message, key))
    || !Number.isInteger(message.request_id) || message.request_id < 1 || message.request_id > 2_147_483_647
    || typeof message.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.run_id)
    || typeof message.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.attempt_id)) return;
  if (!validateRequest(message)) {
    workerScope.postMessage({ ...eventBase(message, 1), type: "error", message: "The gridworld request does not match its bounded configuration and work schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(message, 1), type: "queued", message: "The bounded gridworld run was accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(message, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result = message.operation === "train"
      ? { operation: "train", value: trainTd(message.config, message.algorithm!, message.options as { seed: number; interactionBudget: number; alpha: number; epsilon: number; maxEpisodeSteps: number }) }
      : {
        operation: "compare",
        value: compareAlgorithms(message.config, message.options as { seeds: number[]; interactionBudget: number; alpha: number; epsilon: number; evaluationEpisodes: number; maxEpisodeSteps: number })
          .map(({ algorithm, seed, training, evaluation }) => ({ algorithm, seed, training: { interactions: training.interactions }, evaluation })),
      };
    workerScope.postMessage({
      ...eventBase(message, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "reinforcement-learning",
        ...(message.operation === "train" ? { seed: message.options.seed as number } : {}),
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(message, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local gridworld run failed safely.").slice(0, 4096) || "The local gridworld run failed safely.",
    });
  }
});
