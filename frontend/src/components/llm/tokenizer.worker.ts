import {
  buildContextVectors,
  compareContextVectors,
  learnBpe,
  MAX_INPUT_BYTES,
  MAX_MERGES,
  nearestContextTokens,
  rotateWithPosition,
  sinusoidalPosition,
  tokenize,
  type BpeStep,
  type TokenRecord,
} from "../../lib/llm/tokenizer-core.mjs";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "../../lib/compute/worker-contract";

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
const BASE_VECTOR = [0.8, -0.2, 0.1, 0.9, -0.4, 0.6, 0.5, -0.7];
const FRAME_CHUNK_BYTES = 3_072;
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

function compactFrame(tokens: BpeStep["before"]): string[] {
  const bytes = new Uint8Array(tokens.length * 6);
  const view = new DataView(bytes.buffer);
  tokens.forEach((token, index) => {
    const offset = index * 6;
    view.setUint16(offset, token.id);
    view.setUint16(offset + 2, token.start);
    view.setUint16(offset + 4, token.end);
  });
  const chunks: string[] = [];
  for (let offset = 0; offset < bytes.length; offset += FRAME_CHUNK_BYTES) {
    chunks.push(btoa(String.fromCharCode(...bytes.subarray(offset, offset + FRAME_CHUNK_BYTES))));
  }
  return chunks;
}

function serializeToken(token: TokenRecord) {
  return {
    id: token.id,
    bytes: token.bytes,
    byteStart: token.byteStart,
    byteEnd: token.byteEnd,
    start: token.start,
    end: token.end,
    byteText: token.byteText,
    isWholeUtf8: token.isWholeUtf8,
  };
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
    // Reuse the lesson's existing deterministic implementation. Only the
    // transport representation is compacted for the shared worker boundary.
    const model = learnBpe(request.corpus, request.mergeCount);
    const tokens = tokenize(request.input, model);
    const corpusTokens = tokenize(request.corpus, model, MAX_INPUT_BYTES * 4);
    const initialTokens = tokenize(request.corpus, learnBpe(request.corpus, 0), MAX_INPUT_BYTES * 4);
    const selectedTokenId = request.selectedTokenId !== null && tokens.some((token) => token.id === request.selectedTokenId)
      ? request.selectedTokenId : tokens[0]?.id ?? null;
    const vectors = buildContextVectors(corpusTokens, 2);
    const selectedVector = selectedTokenId === null ? null : vectors.get(selectedTokenId) ?? null;
    const contextNeighbors = selectedVector
      ? nearestContextTokens(vectors, selectedTokenId!, 5).map((neighbor) => {
        const metrics = compareContextVectors(selectedVector, vectors.get(neighbor.id)!);
        return { ...neighbor, dot: metrics.dot, euclidean: metrics.euclidean, leftNorm: metrics.leftNorm, rightNorm: metrics.rightNorm };
      })
      : [];
    const result = {
      model: {
        merges: model.merges,
        corpusBytes: model.corpusBytes,
        stepCount: model.steps.length,
      },
      tokens: tokens.map(serializeToken),
      initialTokens: initialTokens.slice(0, 96).map(serializeToken),
      initialTokenCount: initialTokens.length,
      steps: model.steps.map((step) => ({
        rank: step.rank,
        topPairs: step.topPairs,
        beforeCompact: compactFrame(step.before),
        afterCompact: compactFrame(step.after),
      })),
      selectedTokenId,
      hasSelectedContext: selectedVector !== null,
      contextNeighbors,
      position: {
        sinusoidal: sinusoidalPosition(request.position, 8),
        baseVector: BASE_VECTOR,
        rotary: rotateWithPosition(BASE_VECTOR, request.position),
      },
      inputBytes: new TextEncoder().encode(request.input).length,
      inputHasFewerTokensThanBytes: tokens.length < new TextEncoder().encode(request.input).length,
    };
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
