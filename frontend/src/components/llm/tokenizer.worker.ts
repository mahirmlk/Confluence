import { MAX_INPUT_BYTES, MAX_MERGES } from "@confluence/llm-core/tokenizer-core";
import { runTokenizerExperiment } from "@confluence/llm-core/tokenizer-experiment";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@confluence/schemas/worker-contract";

type RunIdentity = { request_id: number; run_id: string; attempt_id: string };
type TokenizerRequest = RunIdentity & {
  type: "run";
  corpus: string;
  input: string;
  mergeCount: number;
  position: number;
  selectedTokenId: number | null;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};

const workerScope = self as unknown as WorkerScope;
const REQUEST_KEYS = ["type", "request_id", "run_id", "attempt_id", "corpus", "input", "mergeCount", "position", "selectedTokenId"];

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function safeIdentity(value: unknown): RunIdentity | null {
  if (!isPlainRecord(value)) return null;
  if (!Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2_147_483_647
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)) return null;
  return { request_id: value.request_id as number, run_id: value.run_id, attempt_id: value.attempt_id };
}

function parseRequest(value: unknown): TokenizerRequest | null {
  if (!isPlainRecord(value) || Object.keys(value).length !== REQUEST_KEYS.length
    || REQUEST_KEYS.some((key) => !Object.hasOwn(value, key))
    || Object.keys(value).some((key) => !REQUEST_KEYS.includes(key))
    || value.type !== "run" || !safeIdentity(value)) return null;
  if (typeof value.corpus !== "string" || typeof value.input !== "string") return null;
  const corpusBytes = new TextEncoder().encode(value.corpus);
  const inputBytes = new TextEncoder().encode(value.input);
  if (corpusBytes.length > MAX_INPUT_BYTES * 4 || inputBytes.length > MAX_INPUT_BYTES
    || !Number.isInteger(value.mergeCount) || (value.mergeCount as number) < 0 || (value.mergeCount as number) > MAX_MERGES
    || !Number.isInteger(value.position) || (value.position as number) < 0 || (value.position as number) > 24
    || (value.selectedTokenId !== null && (!Number.isInteger(value.selectedTokenId)
      || (value.selectedTokenId as number) < 0 || (value.selectedTokenId as number) > 287))) return null;
  return value as unknown as TokenizerRequest;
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
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The tokenizer request is outside its exact text-byte, merge, position, and trace bounds." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "Bounded tokenizer request accepted by the local worker." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    // Reuse the same bounded deterministic result builder for worker execution and artifact validation.
    const result = runTokenizerExperiment({
      corpus: request.corpus,
      input: request.input,
      mergeCount: request.mergeCount,
      position: request.position,
      selectedTokenId: request.selectedTokenId,
    });
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "result",
      result,
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "tokenizer-position",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    } as ExperimentEvent);
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(identity, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The tokenizer calculation failed safely.").slice(0, 4_096),
    });
  }
});
