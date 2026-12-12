import cnnEngine from "./cnn-engine.cjs";

interface TrainMessage {
  type: "train";
  config: {
    sampleCount: number;
    epochs: number;
    batchSize: number;
    learningRate: number;
    filters1: number;
    filters2: number;
    seed: number;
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
  const configKeys = ["sampleCount", "epochs", "batchSize", "learningRate", "filters1", "filters2", "seed"];
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.keys(config).length !== configKeys.length
    || Object.keys(config).some((key) => !configKeys.includes(key))) {
    throw new Error("A CNN configuration with only the supported fields is required.");
  }
  if (!Number.isInteger(config.sampleCount) || config.sampleCount < 120 || config.sampleCount > 900) throw new Error("Sample count must be between 120 and 900.");
  if (!Number.isInteger(config.epochs) || config.epochs < 5 || config.epochs > 80) throw new Error("Epochs must be between 5 and 80.");
  if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) throw new Error("Batch size must be between 4 and 64.");
  if (!Number.isFinite(config.learningRate) || config.learningRate < 0.001 || config.learningRate > 0.1) throw new Error("Learning rate must be between 0.001 and 0.1.");
  if (!Number.isInteger(config.filters1) || config.filters1 < 2 || config.filters1 > 16) throw new Error("Conv1 filters must be between 2 and 16.");
  if (!Number.isInteger(config.filters2) || config.filters2 < 2 || config.filters2 > 32) throw new Error("Conv2 filters must be between 2 and 32.");
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffffffff) throw new Error("Seed must be a 32-bit unsigned integer.");
}

async function train(message: TrainMessage) {
  running = true;
  canceled = false;
  try {
    validateConfig(message.config);
    emit({ type: "started" });
    const result = await cnnEngine.trainCnn(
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
          confusion: result.confusion,
          final_accuracy: result.final_accuracy,
          parameterCount: result.parameterCount,
          architecture: result.architecture,
          selected_sample: result.selected_sample,
          feature_maps: result.feature_maps,
          occlusion: result.occlusion,
          gradcam: result.gradcam,
          class_names: result.class_names,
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
    emit({ type: "error", message: "This CNN worker is already training." });
    return;
  }
  void train(message);
};
