import { buildChunkIndex, evaluateRetrieval, getIndexStats, retrieveMultiQuery, searchBM25, traverseCuratedGraph } from "@/lib/retrieval/core.mjs";
import { corpus, curatedGraphEdges, guidedQueries } from "@/lib/retrieval/corpus.mjs";
import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION, type ExperimentEvent } from "@/lib/compute/worker-contract";

type Identity = { request_id: number; run_id: string; attempt_id: string };
type RetrievalRequest = Identity & {
  type: "run";
  operation: "retrieve";
  queryId: string;
  customQuery: string;
  chunkSize: number;
  overlap: number;
  topK: number;
  topic: string;
  k1: number;
  b: number;
  graphDepth: number;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: ExperimentEvent): void;
};
const workerScope = self as unknown as WorkerScope;
const REQUEST_KEYS = ["type", "request_id", "run_id", "attempt_id", "operation", "queryId", "customQuery", "chunkSize", "overlap", "topK", "topic", "k1", "b", "graphDepth"];
const TOPICS = new Set(["all", ...corpus.map((document) => document.topic)]);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function isRequest(value: unknown): value is RetrievalRequest {
  if (!isPlainRecord(value) || Object.keys(value).length !== REQUEST_KEYS.length || REQUEST_KEYS.some((key) => !Object.hasOwn(value, key))) return false;
  return Object.keys(value).every((key) => REQUEST_KEYS.includes(key))
    && value.type === "run" && value.operation === "retrieve"
    && Number.isInteger(value.request_id) && (value.request_id as number) >= 1 && (value.request_id as number) <= 2_147_483_647
    && typeof value.run_id === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    && typeof value.attempt_id === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)
    && [...guidedQueries.map((item) => item.id), "custom"].includes(String(value.queryId))
    && typeof value.customQuery === "string" && value.customQuery.length <= 240
    && Number.isInteger(value.chunkSize) && (value.chunkSize as number) >= 240 && (value.chunkSize as number) <= 760
    && Number.isInteger(value.overlap) && (value.overlap as number) >= 0 && (value.overlap as number) <= 180 && (value.overlap as number) < (value.chunkSize as number)
    && Number.isInteger(value.topK) && (value.topK as number) >= 1 && (value.topK as number) <= 5
    && typeof value.topic === "string" && TOPICS.has(value.topic)
    && typeof value.k1 === "number" && Number.isFinite(value.k1) && value.k1 >= 0.2 && value.k1 <= 3
    && typeof value.b === "number" && Number.isFinite(value.b) && value.b >= 0 && value.b <= 1
    && Number.isInteger(value.graphDepth) && (value.graphDepth as number) >= 1 && (value.graphDepth as number) <= 3;
}

function eventBase(identity: Identity, sequence: number) {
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

workerScope.addEventListener("message", (message) => {
  if (!isPlainRecord(message.data) || !Number.isInteger(message.data.request_id)
    || (message.data.request_id as number) < 1 || (message.data.request_id as number) > 2_147_483_647
    || typeof message.data.run_id !== "string" || typeof message.data.attempt_id !== "string"
    || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.data.run_id) || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.data.attempt_id)) return;
  const identity: Identity = {
    request_id: message.data.request_id as number,
    run_id: message.data.run_id,
    attempt_id: message.data.attempt_id,
  };
  const request = isRequest(message.data) ? message.data : null;
  if (!request) {
    workerScope.postMessage({ ...eventBase(identity, 1), type: "error", message: "The retrieval request is outside the exact bounded worker schema." });
    return;
  }
  workerScope.postMessage({ ...eventBase(identity, 1), type: "queued", message: "The fixed local corpus and bounded retrieval request passed worker validation." });
  workerScope.postMessage({ ...eventBase(identity, 2), type: "started" });
  const startedAt = performance.now();
  try {
    const queryConfig = guidedQueries.find((item) => item.id === request.queryId) ?? null;
    const query = queryConfig?.query ?? request.customQuery;
    const index = buildChunkIndex(corpus, { size: request.chunkSize, overlap: request.overlap });
    const search = searchBM25(index, query, { topK: request.topK, topic: request.topic, k1: request.k1, b: request.b });
    const multiQuery = retrieveMultiQuery(index, query, { topK: 5, perQueryK: 5, topic: request.topic, k1: request.k1, b: request.b });
    const graph = traverseCuratedGraph(query, curatedGraphEdges, corpus, { maxDepth: request.graphDepth, topic: request.topic });
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "result",
      result: {
        index,
        stats: getIndexStats(index, corpus),
        search,
        evaluation: queryConfig ? evaluateRetrieval(search.results, queryConfig.relevantDocumentIds, request.topK) : null,
        multiQuery,
        graph,
      },
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "retrieval",
        worker_elapsed_ms: Math.max(0, Math.round(performance.now() - startedAt)),
      },
    });
  } catch (error) {
    workerScope.postMessage({
      ...eventBase(request, 3),
      type: "error",
      message: (error instanceof Error ? error.message : "The local retrieval calculation failed safely.").slice(0, 4_096) || "The local retrieval calculation failed safely.",
    });
  }
});
