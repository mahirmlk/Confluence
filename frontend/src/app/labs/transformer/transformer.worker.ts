import {
  getTinyTransformerMlpInputWeights,
  MAX_PROMPT_CHARS,
  runTinyTransformer,
  runTinyTransformerWithMlpInputWeights,
  type TinyTransformerResult,
} from "../../../lib/transformer/tiny-transformer";
import {
  compareProbabilities,
  computeLoraUpdate,
  LORA_MAX_FACTOR_ABS_VALUE,
  LORA_MAX_RANK,
  type LoraFactors,
  type LoraUpdate,
} from "../../../lib/transformer/lora-adapter";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../../lib/compute/worker-contract";

type RunIdentity = { request_id: number; run_id: string; attempt_id: string };
type TransformerRequest = RunIdentity & { type: "run"; prompt: string; factors: LoraFactors };
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;
const REQUEST_KEYS = ["type", "request_id", "run_id", "attempt_id", "prompt", "factors"];

function transformerSequenceLength(prompt: string): number {
  const words = prompt.trim().match(/\S+/gu) ?? [];
  return 1 + words.reduce((count, word) => count + (word.length > 1 && word.endsWith(".") ? 2 : 1), 0);
}

function isDenseArray(value: unknown, length: number): value is unknown[] {
  return Array.isArray(value) && value.length === length && Object.getPrototypeOf(value) === Array.prototype
    && Object.keys(value).length === length && Object.keys(value).every((key, index) => key === String(index));
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function safeIdentity(value: unknown): RunIdentity | null {
  if (!isPlainRecord(value) || !Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)) return null;
  return { request_id: value.request_id as number, run_id: value.run_id, attempt_id: value.attempt_id };
}

function parseRequest(value: unknown): TransformerRequest | null {
  if (!isPlainRecord(value) || Object.keys(value).length !== REQUEST_KEYS.length
    || REQUEST_KEYS.some((key) => !Object.hasOwn(value, key)) || Object.keys(value).some((key) => !REQUEST_KEYS.includes(key))
    || value.type !== "run" || !safeIdentity(value) || typeof value.prompt !== "string"
    || value.prompt.trim().length === 0 || value.prompt.length > MAX_PROMPT_CHARS || transformerSequenceLength(value.prompt) > 8
    || !isPlainRecord(value.factors)) return null;
  const factors = value.factors;
  if (Object.keys(factors).length !== 3 || !["A", "B", "alpha"].every((key) => Object.hasOwn(factors, key))
    || !Array.isArray(factors.B) || factors.B.length < 1 || factors.B.length > LORA_MAX_RANK
    || !isDenseArray(factors.A, 4) || !isDenseArray(factors.B, factors.B.length)
    || typeof factors.alpha !== "number" || !Number.isFinite(factors.alpha) || factors.alpha < 0 || factors.alpha > 8) return null;
  const rank = factors.B.length;
  if (!factors.A.every((row) => isDenseArray(row, rank)
      && row.every((item) => typeof item === "number" && Number.isFinite(item) && Math.abs(item) <= LORA_MAX_FACTOR_ABS_VALUE))
    || !factors.B.every((row) => isDenseArray(row, 4)
      && row.every((item) => typeof item === "number" && Number.isFinite(item) && Math.abs(item) <= LORA_MAX_FACTOR_ABS_VALUE))) return null;
  return value as unknown as TransformerRequest;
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
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The transformer request is outside its exact schema; prompts allow at most 7 text tokens plus BOS." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "Bounded transformer forward-pass request accepted by the local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const base = runTinyTransformer(request.prompt);
    const update = computeLoraUpdate(getTinyTransformerMlpInputWeights(), request.factors);
    const adapted = runTinyTransformerWithMlpInputWeights(request.prompt, update.effectiveWeights);
    const comparison = compareProbabilities(base.probabilities, adapted.probabilities);
    const result = { base, adapted, update, comparison } satisfies {
      base: TinyTransformerResult;
      adapted: TinyTransformerResult;
      update: LoraUpdate;
      comparison: ReturnType<typeof compareProbabilities>;
    };
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result: result as unknown as Record<string, unknown>,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "transformer-microscope",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The transformer forward pass failed safely.").slice(0, 4_096),
    });
  }
});
