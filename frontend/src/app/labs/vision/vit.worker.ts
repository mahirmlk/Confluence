import vitEngine from "./vit-engine.cjs";
import type { VitTrainConfig } from "./vit-engine.cjs";

interface TrainMessage {
  type: "train";
  config: VitTrainConfig;
}

type IncomingMessage = TrainMessage | { type: "cancel" };

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<IncomingMessage>) => void) | null;
}

const worker = self as unknown as WorkerScope;
const CONFIG_KEYS = ["sampleCount", "epochs", "batchSize", "learningRate", "heads", "blocks", "dModel", "mlpDim", "seed"];
let canceled = false;
let running = false;

function emit(payload: Record<string, unknown>) {
  worker.postMessage(payload);
}

function validateConfig(config: unknown): asserts config is VitTrainConfig {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new Error("A ViT configuration object is required.");
  }
  const keys = Object.keys(config);
  if (keys.some((key) => !CONFIG_KEYS.includes(key))) {
    throw new Error("ViT configuration contains unsupported fields.");
  }
  vitEngine.validateVitConfig(config as VitTrainConfig);
}

async function train(message: TrainMessage) {
  running = true;
  canceled = false;
  try {
    validateConfig(message.config);
    emit({ type: "started" });
    const result = await vitEngine.trainVit(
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
      emit({ type: "result", result });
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
  if (message.type !== "train") return;
  if (Object.keys(message).some((key) => !["type", "config"].includes(key))) return;
  if (running) {
    emit({ type: "error", message: "This ViT worker is already training." });
    return;
  }
  void train(message);
};
