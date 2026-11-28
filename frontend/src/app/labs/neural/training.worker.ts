import engine from "./neural-engine.cjs";

interface TrainMessage {
  type: "train";
  run_id: string;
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

type IncomingMessage = TrainMessage | { type: "cancel"; run_id: string };

interface ActiveRun {
  run_id: string;
  canceled: boolean;
}

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<IncomingMessage>) => void) | null;
}

const worker = self as unknown as WorkerScope;
let activeRun: ActiveRun | null = null;

function post(type: string, run_id: string, payload: Record<string, unknown> = {}) {
  worker.postMessage({ type, run_id, ...payload });
}

function validateConfig(config: TrainMessage["config"]): void {
  if (!config || typeof config !== "object") throw new Error("A training configuration is required.");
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
    post("started", run.run_id, {
      provenance: {
        mode: "live-local",
        engine: "TensorFlow.js",
        version: "4.22.0",
        backend: "cpu",
        started_at: new Date().toISOString(),
        seed: message.config.seed,
      },
    });
    const result = await engine.trainXor(
      message.config,
      (event) => {
        if (event.type === "dataset") {
          post("dataset", run.run_id, {
            samples: event.dataset,
            train_count: event.train_count,
            validation_count: event.validation_count,
            training_ids: event.training_ids,
            validation_ids: event.validation_ids,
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
          worker.postMessage({ type: "epoch", run_id: run.run_id, ...payload }, transfer);
        }
      },
      () => run.canceled,
    );
    if (run.canceled) {
      post("canceled", run.run_id, { message: "Training stopped at an epoch boundary." });
    } else {
      post("completed", run.run_id, {
        duration_ms: performance.now() - startedAt,
        result: {
          train_count: result.train_count,
          validation_count: result.validation_count,
          weights: result.weights,
          selected_sample: result.selected_sample,
          selected_forward: result.selected_forward,
          selected_gradient_norms: result.selected_gradient_norms,
          runtime: result.runtime,
        },
      });
    }
  } catch (error) {
    if (run.canceled) post("canceled", run.run_id, { message: "Training canceled." });
    else post("error", run.run_id, { message: error instanceof Error ? error.message : String(error) });
  } finally {
    if (activeRun === run) activeRun = null;
  }
}

worker.onmessage = (event: MessageEvent<IncomingMessage>) => {
  const message = event.data;
  if (!message || typeof message !== "object") return;
  if (message.type === "cancel") {
    if (activeRun?.run_id === message.run_id) activeRun.canceled = true;
    return;
  }
  if (message.type !== "train" || typeof message.run_id !== "string" || message.run_id.length > 80) return;
  if (activeRun) {
    post("error", message.run_id, { message: "This worker is already training a model." });
    return;
  }
  const run: ActiveRun = { run_id: message.run_id, canceled: false };
  activeRun = run;
  void train(message, run);
};
