import { runSamplingExperiment } from "../../../lib/transformer/sampling.mjs";
import type { SamplingOptions } from "../../../lib/transformer/sampling.mjs";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../../lib/compute/worker-contract";

type RunIdentity = { request_id: number; run_id: string; attempt_id: string };
type SamplingRequest = RunIdentity & { type: "run"; prompt: string; options: SamplingOptions };
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;
const OPTION_KEYS = ["mode", "seed", "temperature", "topK", "topP", "repetitionPenalty", "maxNewTokens"];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function parseRequest(value: unknown): SamplingRequest | null {
  if (!isPlainRecord(value) || Object.keys(value).length !== 6
    || Object.keys(value).some((key) => !["type", "request_id", "run_id", "attempt_id", "prompt", "options"].includes(key))
    || value.type !== "run"
    || !Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)
    || typeof value.prompt !== "string" || !value.prompt.trim() || value.prompt.length > 120
    || !isPlainRecord(value.options) || Object.keys(value.options).length !== OPTION_KEYS.length
    || Object.keys(value.options).some((key) => !OPTION_KEYS.includes(key))) return null;
  const options = value.options;
  if ((options.mode !== "greedy" && options.mode !== "sample")
    || !Number.isInteger(options.seed) || (options.seed as number) < 0 || (options.seed as number) > 2_147_483_647
    || typeof options.temperature !== "number" || !Number.isFinite(options.temperature) || options.temperature < 0.1 || options.temperature > 2
    || (options.topK !== null && (!Number.isInteger(options.topK) || (options.topK as number) < 1 || (options.topK as number) > 6))
    || typeof options.topP !== "number" || !Number.isFinite(options.topP) || options.topP < 0.05 || options.topP > 1
    || typeof options.repetitionPenalty !== "number" || !Number.isFinite(options.repetitionPenalty) || options.repetitionPenalty < 1 || options.repetitionPenalty > 4
    || !Number.isInteger(options.maxNewTokens) || (options.maxNewTokens as number) < 1 || (options.maxNewTokens as number) > 6) return null;
  return value as unknown as SamplingRequest;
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

function safeIdentity(value: unknown): RunIdentity | null {
  if (!isPlainRecord(value) || !Number.isInteger(value.request_id) || (value.request_id as number) < 1
    || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)) return null;
  return { request_id: value.request_id as number, run_id: value.run_id, attempt_id: value.attempt_id };
}

workerScope.addEventListener("message", (event) => {
  const identity = safeIdentity(event.data);
  if (!identity) return;
  const request = parseRequest(event.data);
  if (!request) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The sampling request does not match its bounded prompt, token, and decoding-control schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "The fixed-weight sampling request was accepted by its local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const result = runSamplingExperiment(request.prompt, request.options);
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "text-generation",
        seed: request.options.seed,
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local token-sampling run failed safely.").slice(0, 4096) || "The local token-sampling run failed safely.",
    });
  }
});
