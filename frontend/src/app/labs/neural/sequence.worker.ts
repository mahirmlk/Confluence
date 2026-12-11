import sequenceEngine from "./nn-sequence-engine.cjs";

interface TrainMessage {
  type: "train";
  config: {
    cellType: string;
    units: number;
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: "adam" | "sgd";
    seed: number;
    sequenceLength: number;
    sampleCount: number;
  };
}

type IncomingMessage = TrainMessage | { type: "cancel" };

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<IncomingMessage>) => void) | null;
}

const worker = self as unknown as WorkerScope;
let canceled = false;
let running = false;

function emit(payload: Record<string, unknown>) {
  worker.postMessage(payload);
}

function validateConfig(config: TrainMessage["config"]): void {
  const configKeys = ["cellType", "units", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sequenceLength", "sampleCount"];
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.keys(config).length !== configKeys.length
    || Object.keys(config).some((key) => !configKeys.includes(key))) {
    throw new Error("A sequence configuration with only the supported fields is required.");
  }
  if (!sequenceEngine.CELL_TYPES.includes(config.cellType as never)) {
    throw new Error(`Unknown cell type "${String(config.cellType)}". Expected one of: ${sequenceEngine.CELL_TYPES.join(", ")}.`);
  }
  if (!Number.isInteger(config.units) || config.units < 2 || config.units > 32) throw new Error("Hidden units must be between 2 and 32.");
  if (!Number.isInteger(config.epochs) || config.epochs < 10 || config.epochs > 200) throw new Error("Epochs must be between 10 and 200.");
  if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) throw new Error("Batch size must be between 4 and 64.");
  if (!Number.isFinite(config.learningRate) || config.learningRate < 0.001 || config.learningRate > 0.3) throw new Error("Learning rate must be between 0.001 and 0.3.");
  if (config.optimizer !== "adam" && config.optimizer !== "sgd") throw new Error("Choose Adam or SGD.");
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffffffff) throw new Error("Seed must be a 32-bit unsigned integer.");
  if (!Number.isInteger(config.sequenceLength) || config.sequenceLength < 3 || config.sequenceLength > 16) throw new Error("Sequence length must be between 3 and 16.");
  if (!Number.isInteger(config.sampleCount) || config.sampleCount < 40 || config.sampleCount > 512) throw new Error("Sample count must be between 40 and 512.");
}

async function train(message: TrainMessage) {
  running = true;
  canceled = false;
  try {
    validateConfig(message.config);
    emit({ type: "started" });
    const result = await sequenceEngine.trainSequence(
      message.config,
      (event) => {
        if (event.type === "dataset") {
          emit({
            type: "dataset",
            dataset: event.dataset,
            train_count: event.train_count,
            validation_count: event.validation_count,
          });
        } else if (event.type === "epoch") {
          emit({ type: "epoch", snapshot: event.snapshot });
        }
      },
      () => canceled,
    );
    if (canceled) {
      emit({ type: "canceled" });
    } else {
      emit({
        type: "result",
        result: {
          train_count: result.train_count,
          validation_count: result.validation_count,
          history: result.history,
          selected_sample: result.selected_sample,
          selected_probability: result.selected_probability,
          manual_probability: result.manual_probability,
          hidden_states: result.hidden_states,
          input_gradient_norms: result.input_gradient_norms,
          runtime: result.runtime,
        },
      });
    }
  } catch (error) {
    if (canceled) emit({ type: "canceled" });
    else emit({ type: "error", message: (error instanceof Error ? error.message : String(error)).slice(0, 4096) });
  } finally {
    running = false;
  }
}

worker.onmessage = (event: MessageEvent<IncomingMessage>) => {
  const message = event.data;
  if (!message || typeof message !== "object") return;
  if (message.type === "cancel") {
    if (Object.keys(message).length === 1) canceled = true;
    return;
  }
  if (message.type !== "train" || Object.keys(message).some((key) => !["type", "config"].includes(key))) return;
  if (running) {
    emit({ type: "error", message: "This sequence worker is already training a model." });
    return;
  }
  void train(message);
};
