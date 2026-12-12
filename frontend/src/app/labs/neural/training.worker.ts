import engine from "./neural-engine.cjs";

interface TrainMessage {
  type: "train";
  run_id: string;
  attempt_id: string;
  request_id: number;
  config: {
    hiddenUnits: number;
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: "adam" | "sgd";
    seed: number;
    sampleCount: number;
  };
}

type ProbeMessage = { type: "probe-runtime"; probe_id: string };
type IncomingMessage = TrainMessage | { type: "cancel"; run_id: string; attempt_id: string; request_id: number } | ProbeMessage;

interface ActiveRun {
  run_id: string;
  attempt_id: string;
  request_id: number;
  sequence: number;
  canceled: boolean;
  provenance?: {
    engine: "TensorFlow.js";
    mode: "live-local";
    version: "4.22.0";
    backend: "cpu";
    started_at: string;
    seed: number;
  };
}

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<IncomingMessage>) => void) | null;
}

const worker = self as unknown as WorkerScope;
let activeRun: ActiveRun | null = null;
const EVENT_SCHEMA_VERSION = 1;
const EVENT_PROTOCOL_VERSION = 3;
const EVENT_SOURCE = "TensorFlow.js Web Worker";

function emit(run: ActiveRun, type: string, payload: Record<string, unknown> = {}, transfer: Transferable[] = []) {
  run.sequence += 1;
  worker.postMessage({
    schema_version: EVENT_SCHEMA_VERSION,
    protocol_version: EVENT_PROTOCOL_VERSION,
    run_id: run.run_id,
    attempt_id: run.attempt_id,
    request_id: run.request_id,
    sequence: run.sequence,
    timestamp: new Date().toISOString(),
    source: EVENT_SOURCE,
    type,
    ...payload,
  }, transfer);
}

function createRejectedRun(message: TrainMessage): ActiveRun {
  return { run_id: message.run_id, attempt_id: message.attempt_id, request_id: message.request_id, sequence: 0, canceled: false };
}

function validateConfig(config: TrainMessage["config"]): void {
  const configKeys = ["hiddenUnits", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sampleCount"];
  if (!config || typeof config !== "object" || Array.isArray(config)
    || (Object.getPrototypeOf(config) !== Object.prototype && Object.getPrototypeOf(config) !== null)
    || Object.keys(config).length !== configKeys.length || Object.keys(config).some((key) => !configKeys.includes(key))) {
    throw new Error("A training configuration with only the supported fields is required.");
  }
  if (!Number.isInteger(config.hiddenUnits) || config.hiddenUnits < 2 || config.hiddenUnits > 16) {
    throw new Error("Hidden units must be between 2 and 16.");
  }
  if (!Number.isInteger(config.epochs) || config.epochs < 10 || config.epochs > 200) {
    throw new Error("Epochs must be between 10 and 200.");
  }
  if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) {
    throw new Error("Batch size must be between 4 and 64.");
  }
  if (!Number.isFinite(config.learningRate) || config.learningRate < 0.001 || config.learningRate > 0.3) {
    throw new Error("Learning rate must be between 0.001 and 0.3.");
  }
  if (config.optimizer !== "adam" && config.optimizer !== "sgd") throw new Error("Choose Adam or SGD.");
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffffffff) throw new Error("Seed must be a 32-bit unsigned integer.");
  if (!Number.isInteger(config.sampleCount) || config.sampleCount < 40 || config.sampleCount > 512) {
    throw new Error("Sample count must be between 40 and 512.");
  }
}

async function train(message: TrainMessage, run: ActiveRun) {
  try {
    validateConfig(message.config);
    const startedAt = performance.now();
    run.provenance = {
      mode: "live-local",
      engine: "TensorFlow.js",
      version: "4.22.0",
      backend: "cpu",
      started_at: new Date().toISOString(),
      seed: message.config.seed,
    };
    emit(run, "started");
    const result = await engine.trainXor(
      message.config,
      (event) => {
        if (event.type === "dataset") {
          emit(run, "checkpoint", {
            checkpoint_kind: "dataset",
            payload: {
              samples: event.dataset,
              train_count: event.train_count,
              validation_count: event.validation_count,
              training_ids: event.training_ids,
              validation_ids: event.validation_ids,
            },
          });
        } else {
          const { decision_grid: decisionGrid, ...snapshot } = event;
          const payload: Record<string, unknown> = { snapshot };
          const transfer: Transferable[] = [];
          if (decisionGrid) {
            payload.decision_grid = decisionGrid;
            payload.grid_resolution = 32;
            transfer.push(decisionGrid.buffer);
          }
          emit(run, "checkpoint", { checkpoint_kind: "epoch", payload }, transfer);
        }
      },
      () => run.canceled,
    );
    if (run.canceled) {
      emit(run, "canceled");
    } else {
      const durationMs = Math.round(performance.now() - startedAt);
      emit(run, "result", {
        result: {
          train_count: result.train_count,
          validation_count: result.validation_count,
          weights: result.weights,
          selected_sample: result.selected_sample,
          selected_forward: result.selected_forward,
          selected_gradient_norms: result.selected_gradient_norms,
          runtime: result.runtime,
          duration_ms: durationMs,
        },
        provenance: { ...run.provenance!, worker_elapsed_ms: durationMs },
      });
    }
  } catch (error) {
    if (run.canceled) emit(run, "canceled");
    else {
      const message = (error instanceof Error ? error.message : String(error)).slice(0, 4096) || "TensorFlow.js training failed.";
      emit(run, "error", { message });
    }
  } finally {
    if (activeRun === run) activeRun = null;
  }
}

worker.onmessage = (event: MessageEvent<IncomingMessage>) => {
  const message = event.data;
  if (!message || typeof message !== "object") return;
  if (message.type === "probe-runtime") {
    if (Object.keys(message).some((key) => !["type", "probe_id"].includes(key))
      || typeof message.probe_id !== "string" || message.probe_id.length < 1 || message.probe_id.length > 80) return;
    void engine.probeRuntime().then(
      (runtime) => worker.postMessage({ type: "runtime-probe-result", probe_id: message.probe_id, ...runtime }),
      (error: unknown) => worker.postMessage({ type: "runtime-probe-error", probe_id: message.probe_id, message: error instanceof Error ? error.message : "TensorFlow.js startup failed." }),
    );
    return;
  }
  if (message.type === "cancel") {
    if (Object.keys(message).some((key) => !["type", "run_id", "attempt_id", "request_id"].includes(key))) return;
    if (activeRun?.run_id === message.run_id && activeRun.attempt_id === message.attempt_id
      && activeRun.request_id === message.request_id && !activeRun.canceled) {
      activeRun.canceled = true;
      emit(activeRun, "cancel_requested");
    }
    return;
  }
  if (message.type !== "train" || Object.keys(message).some((key) => !["type", "run_id", "attempt_id", "request_id", "config"].includes(key))
    || typeof message.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.run_id)
    || typeof message.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(message.attempt_id)
    || !Number.isInteger(message.request_id) || message.request_id < 1 || message.request_id > 2147483647) return;
  const run = createRejectedRun(message);
  emit(run, "queued", { message: "Training request accepted by the dedicated TensorFlow.js worker." });
  if (activeRun) {
    emit(run, "error", { message: "This worker is already training a model." });
    return;
  }
  run.sequence = 1;
  activeRun = run;
  void train(message, run);
};
