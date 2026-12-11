import builderEngine from "./nn-builder-engine.cjs";
import builderSpec from "./nn-builder-spec.cjs";

interface BuilderLayer {
  units: number;
  activation: string;
  dropout: number;
}

interface TrainMessage {
  type: "train";
  config: {
    layers: BuilderLayer[];
    epochs: number;
    batchSize: number;
    learningRate: number;
    optimizer: "adam" | "sgd";
    seed: number;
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

function emit(payload: Record<string, unknown>, transfer: Transferable[] = []) {
  worker.postMessage({ type: payload.type, ...payload }, transfer);
}

function validateConfig(config: TrainMessage["config"]): void {
  const configKeys = ["layers", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sampleCount"];
  if (!config || typeof config !== "object" || Array.isArray(config)
    || Object.keys(config).length !== configKeys.length
    || Object.keys(config).some((key) => !configKeys.includes(key))) {
    throw new Error("A builder configuration with only the supported fields is required.");
  }
  const validation = builderSpec.validateArchitecture(config.layers);
  if (!validation.ok) throw new Error(validation.errors.join(" "));
  if (!config.layers.every((layer) => layer && Object.keys(layer).every((key) => ["units", "activation", "dropout"].includes(key)))) {
    throw new Error("Builder layers may only carry units, activation and dropout.");
  }
  if (!Number.isInteger(config.epochs) || config.epochs < 10 || config.epochs > 200) throw new Error("Epochs must be between 10 and 200.");
  if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) throw new Error("Batch size must be between 4 and 64.");
  if (!Number.isFinite(config.learningRate) || config.learningRate < 0.001 || config.learningRate > 0.3) throw new Error("Learning rate must be between 0.001 and 0.3.");
  if (config.optimizer !== "adam" && config.optimizer !== "sgd") throw new Error("Choose Adam or SGD.");
  if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffffffff) throw new Error("Seed must be a 32-bit unsigned integer.");
  if (!Number.isInteger(config.sampleCount) || config.sampleCount < 40 || config.sampleCount > 512) throw new Error("Sample count must be between 40 and 512.");
}

async function train(message: TrainMessage) {
  running = true;
  canceled = false;
  try {
    validateConfig(message.config);
    emit({ type: "started" });
    const result = await builderEngine.trainBuiltArchitecture(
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
          const snapshot = event.snapshot as {
            epoch: number; train_loss: number; validation_loss: number;
            train_accuracy: number; validation_accuracy: number;
          };
          const decisionGrid = event.decision_grid as Float32Array | undefined;
          emit({
            type: "epoch",
            snapshot: {
              epoch: snapshot.epoch,
              train_loss: snapshot.train_loss,
              validation_loss: snapshot.validation_loss,
              train_accuracy: snapshot.train_accuracy,
              validation_accuracy: snapshot.validation_accuracy,
            },
            ...(decisionGrid ? { decision_grid: decisionGrid } : {}),
          }, decisionGrid ? [decisionGrid.buffer] : []);
        }
      },
      () => canceled,
    );
    if (canceled) {
      emit({ type: "canceled" });
    } else {
      const last = result.history.at(-1);
      emit({
        type: "result",
        result: {
          train_count: result.train_count,
          validation_count: result.validation_count,
          architecture: result.architecture,
          layers: result.layers,
          selected_forward: result.selected_forward,
          selected_gradient_norms: result.selected_gradient_norms,
          runtime: result.runtime,
          final: last
            ? {
              epoch: last.epoch,
              train_loss: last.train_loss,
              validation_loss: last.validation_loss,
              train_accuracy: last.train_accuracy,
              validation_accuracy: last.validation_accuracy,
            }
            : null,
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
    emit({ type: "error", message: "This builder worker is already training a model." });
    return;
  }
  void train(message);
};
