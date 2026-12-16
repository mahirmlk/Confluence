import { assembleContext, buildChunkIndex, evaluateRetrieval, getIndexStats, retrieveMultiQuery, searchBM25, traverseCuratedGraph } from "./core.mjs";
import { corpus, curatedGraphEdges, guidedQueries } from "./corpus.mjs";

export const RETRIEVAL_EXPERIMENT_VERSION = "p3-rag01-01";

function isRecord(value) {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    && Object.getPrototypeOf(value) === Object.prototype;
}

function validateWorkerConfig(config) {
  return isRecord(config)
    && Object.keys(config).length === 10
    && ["operation", "queryId", "customQuery", "chunkSize", "overlap", "topK", "topic", "k1", "b", "graphDepth"].every((key) => Object.hasOwn(config, key))
    && config.operation === "retrieve"
    && [...guidedQueries.map((item) => item.id), "custom"].includes(config.queryId)
    && typeof config.customQuery === "string" && config.customQuery.length <= 240
    && Number.isInteger(config.chunkSize) && config.chunkSize >= 240 && config.chunkSize <= 760
    && Number.isInteger(config.overlap) && config.overlap >= 0 && config.overlap <= 180 && config.overlap < config.chunkSize
    && Number.isInteger(config.topK) && config.topK >= 1 && config.topK <= 5
    && typeof config.topic === "string" && ["all", ...corpus.map((document) => document.topic)].includes(config.topic)
    && typeof config.k1 === "number" && Number.isFinite(config.k1) && config.k1 >= 0.2 && config.k1 <= 3
    && typeof config.b === "number" && Number.isFinite(config.b) && config.b >= 0 && config.b <= 1
    && Number.isInteger(config.graphDepth) && config.graphDepth >= 1 && config.graphDepth <= 3;
}

/** Compute the exact fixed-corpus worker result used by RetrievalLab. */
export function runRetrievalExperiment(config) {
  if (!validateWorkerConfig(config)) throw new RangeError("Retrieval configuration is outside its bounded local corpus and control limits.");
  const queryConfig = guidedQueries.find((item) => item.id === config.queryId) ?? null;
  const query = queryConfig?.query ?? config.customQuery;
  const index = buildChunkIndex(corpus, { size: config.chunkSize, overlap: config.overlap });
  const search = searchBM25(index, query, { topK: config.topK, topic: config.topic, k1: config.k1, b: config.b });
  const multiQuery = retrieveMultiQuery(index, query, { topK: 5, perQueryK: 5, topic: config.topic, k1: config.k1, b: config.b });
  const graph = traverseCuratedGraph(query, curatedGraphEdges, corpus, { maxDepth: config.graphDepth, topic: config.topic });
  return {
    queryConfig,
    query,
    result: {
      index,
      stats: getIndexStats(index, corpus),
      search,
      evaluation: queryConfig ? evaluateRetrieval(search.results, queryConfig.relevantDocumentIds, config.topK) : null,
      multiQuery,
      graph,
    },
  };
}

function buildContextCandidates(computation) {
  const lexical = computation.multiQuery.results.map((result) => ({
    ...result,
    score: result.fusionScore,
    id: result.chunk.id,
    method: "multi-query BM25 / RRF",
  }));
  const graphResults = computation.graph.edges.map((edge) => {
    const document = corpus.find((item) => item.id === edge.documentId);
    if (!document) throw new Error("Curated graph evidence references an unknown source.");
    const chunk = {
      id: `graph:${edge.id}`,
      documentId: edge.documentId,
      title: document.title,
      topic: document.topic,
      source: document.source,
      contentVersion: document.contentVersion,
      start: edge.start,
      end: edge.end,
      text: edge.quote,
      length: edge.quote.split(/\s+/u).length,
    };
    return { chunk, score: 0, contributions: [], fusionScore: 0, matchedQueries: [], id: chunk.id, method: "curated graph" };
  });
  return [...lexical, ...graphResults];
}

function validateArtifactConfig(config) {
  if (!isRecord(config) || Object.keys(config).length !== 14
    || !["contentVersion", "queryId", "customQuery", "chunkSize", "overlap", "topK", "topic", "k1", "b", "graphDepth", "contextBudget", "manualChoices", "selectedChunkId", "operation"].every((key) => Object.hasOwn(config, key))
    || config.contentVersion !== RETRIEVAL_EXPERIMENT_VERSION || config.operation !== "retrieve") return false;
  const { contentVersion: _version, contextBudget, manualChoices, selectedChunkId, ...workerConfig } = config;
  if (!validateWorkerConfig(workerConfig) || !Number.isInteger(contextBudget) || contextBudget < 128 || contextBudget > 4096 || contextBudget % 128 !== 0
    || !isRecord(manualChoices) || Object.keys(manualChoices).length > 32
    || Object.keys(manualChoices).some((key) => key.length === 0 || key.length > 120 || !["include", "exclude"].includes(manualChoices[key]))
    || (selectedChunkId !== null && (typeof selectedChunkId !== "string" || selectedChunkId.length > 120))) return false;
  return true;
}

/** Recompute the saved search and both context layouts from exact controls. */
export function runRetrievalArtifactExperiment(config) {
  if (!validateArtifactConfig(config)) throw new RangeError("Retrieval artifact configuration is outside its supported content version or bounds.");
  const { contentVersion: _version, contextBudget, manualChoices, selectedChunkId, ...workerConfig } = config;
  const queryConfig = guidedQueries.find((item) => item.id === workerConfig.queryId) ?? null;
  const query = queryConfig?.query ?? workerConfig.customQuery;
  const { result: computation } = runRetrievalExperiment(workerConfig);
  const candidates = buildContextCandidates(computation);
  const allowedIds = new Set(candidates.map((candidate) => candidate.id));
  if (Object.keys(manualChoices).some((id) => !allowedIds.has(id))) throw new RangeError("Retrieval evidence choices must refer to a current candidate.");
  const includedIds = Object.entries(manualChoices).filter(([, choice]) => choice === "include").map(([id]) => id);
  const excludedIds = Object.entries(manualChoices).filter(([, choice]) => choice === "exclude").map(([id]) => id);
  if (selectedChunkId !== null && !computation.search.results.some((result) => result.chunk.id === selectedChunkId)) {
    throw new RangeError("The selected retrieval chunk must be present in the current ranked results.");
  }
  return {
    ...computation,
    contextA: assembleContext(candidates, { budget: contextBudget, includedIds, excludedIds, order: "rank", query, compress: true }),
    contextB: assembleContext(candidates, { budget: contextBudget, includedIds, excludedIds, order: "source", query, compress: true }),
    selectedChunkId,
  };
}

