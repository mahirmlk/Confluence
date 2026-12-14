import {
  PRETRAINED_EMBEDDING_MODEL,
  createEmbeddingSessionWithFallback,
  runEmbeddingComparison,
  validateEmbeddingTexts,
  type EmbeddingEngineSession,
} from "@confluence/transformer-core/pretrained-embeddings";

type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: unknown): void;
};

const workerScope = self as unknown as WorkerScope;

type ProgressInfo = {
  status?: unknown;
  file?: unknown;
  loaded?: unknown;
  total?: unknown;
  progress?: unknown;
};

function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function postProgress(info: ProgressInfo): void {
  workerScope.postMessage({
    type: "progress",
    status: typeof info.status === "string" ? info.status : null,
    file: typeof info.file === "string" ? info.file.slice(0, 120) : null,
    loaded: finiteOrNull(info.loaded),
    total: finiteOrNull(info.total),
    progress: finiteOrNull(info.progress),
  });
}

function postError(message: string): void {
  workerScope.postMessage({ type: "error", message: message.slice(0, 300) });
}

/**
 * Load Transformers.js lazily inside the worker only (dynamic import
 * keeps it out of the home bundle), with remote models pinned to the
 * recorded revision and local-file probing disabled (there is no
 * /models/ tree in this deployment; the Hub is the only source).
 * WebGPU is attempted only when the browser advertises it; the
 * CPU/WASM session is the labeled fallback.
 */
async function createSession(): Promise<EmbeddingEngineSession> {
  const transformers = await import("@huggingface/transformers");
  transformers.env.allowLocalModels = false;
  const makeFactory = (device: "webgpu" | "cpu") => async (): Promise<EmbeddingEngineSession> => {
    const extractor = await transformers.pipeline(
      PRETRAINED_EMBEDDING_MODEL.task,
      PRETRAINED_EMBEDDING_MODEL.id,
      {
        revision: PRETRAINED_EMBEDDING_MODEL.revision,
        dtype: PRETRAINED_EMBEDDING_MODEL.dtype,
        device,
        progress_callback: (info: ProgressInfo) => postProgress(info),
      },
    );
    return {
      engine: device === "webgpu" ? "WebGPU" : "CPU (WASM)",
      extract: async (texts: string[]) => extractor(texts, { pooling: "mean", normalize: true }),
    };
  };
  const factories: Array<() => Promise<EmbeddingEngineSession>> = [];
  if (typeof navigator !== "undefined" && "gpu" in navigator) {
    factories.push(makeFactory("webgpu"));
  }
  factories.push(makeFactory("cpu"));
  return createEmbeddingSessionWithFallback(factories);
}

let sessionPromise: Promise<EmbeddingEngineSession> | null = null;

function getSession(): Promise<EmbeddingEngineSession> {
  if (!sessionPromise) {
    sessionPromise = createSession().catch((error: unknown) => {
      sessionPromise = null;
      throw error;
    });
  }
  return sessionPromise;
}

workerScope.addEventListener("message", (event) => {
  void (async () => {
    try {
      const data = event.data as { texts?: unknown } | null;
      const texts = validateEmbeddingTexts(data?.texts);
      const session = await getSession();
      const result = await runEmbeddingComparison({ texts, session });
      workerScope.postMessage({
        type: "result",
        engine: result.engine,
        model: result.model,
        vectors: result.vectors.map((row) => row.map((value) => Math.round(value * 1e6) / 1e6)),
        scores: result.scores,
        nearestCandidateIndex: result.nearestCandidateIndex,
      });
    } catch (error) {
      postError(error instanceof Error ? error.message : "Pretrained embedding run failed.");
    }
  })();
});
