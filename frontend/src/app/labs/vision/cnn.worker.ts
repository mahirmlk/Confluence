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

interface GradCamTrainMessage {
  type: "gradcam-train";
  config: TrainMessage["config"];
}

interface GradCamExplainMessage {
  type: "gradcam-explain";
  sampleIndex: number;
  targetClass: number | null;
}

type IncomingMessage = TrainMessage | GradCamTrainMessage | GradCamExplainMessage | { type: "cancel" };

interface WorkerScope {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<IncomingMessage>) => void) | null;
}

const worker = self as unknown as WorkerScope;
let canceled = false;
let running = false;
let gapModel: { dispose: () => void } | null = null;
let gapSamples: Array<{ id: number; label: number; pixels: number[] }> = [];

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

async function trainGap(message: GradCamTrainMessage) {
  running = true;
  canceled = false;
  try {
    validateConfig(message.config);
    emit({ type: "gradcam-started" });
    const result = await cnnEngine.trainGapCnn(
      message.config,
      (event) => {
        if (event.type === "epoch") emit({ type: "gradcam-epoch", snapshot: event.snapshot });
      },
      () => canceled,
    );
    if (canceled) {
      (result.model as { dispose: () => void }).dispose();
      emit({ type: "canceled" });
      return;
    }
    gapModel?.dispose();
    gapModel = result.model as { dispose: () => void };
    gapSamples = result.validationSamples;
    emit({
      type: "gradcam-trained",
      final_accuracy: result.final_accuracy,
      parameterCount: result.parameterCount,
      architecture: result.architecture,
      samples: result.validationSamples,
      class_names: result.class_names,
      runtime: result.runtime,
    });
  } catch (error) {
    if (canceled) emit({ type: "canceled" });
    else emit({ type: "error", message: (error instanceof Error ? error.message : String(error)).slice(0, 4096) });
  } finally {
    running = false;
  }
}

function explain(message: GradCamExplainMessage) {
  if (!gapModel) {
    emit({ type: "error", message: "Train the GAP-head model before requesting Grad-CAM." });
    return;
  }
  const sample = gapSamples[message.sampleIndex];
  if (!sample) {
    emit({ type: "error", message: "Validation sample index is out of range." });
    return;
  }
  if (message.targetClass !== null
    && !(Number.isInteger(message.targetClass) && message.targetClass >= 0 && message.targetClass < 3)) {
    emit({ type: "error", message: "Target class must be null (predicted) or 0, 1, or 2." });
    return;
  }
  try {
    const result = cnnEngine.computeTextbookGradCam(gapModel, sample, message.targetClass ?? undefined);
    emit({ type: "gradcam-result", result });
  } catch (error) {
    emit({ type: "error", message: (error instanceof Error ? error.message : String(error)).slice(0, 4096) });
  }
}

worker.onmessage = (event: MessageEvent<IncomingMessage>) => {
  const message = event.data;
  if (!message || typeof message !== "object") return;
  if (message.type === "cancel") {
    if (Object.keys(message).length === 1) canceled = true;
    return;
  }
  if (message.type === "gradcam-explain") {
    if (Object.keys(message).some((key) => !["type", "sampleIndex", "targetClass"].includes(key))) return;
    if (running) {
      emit({ type: "error", message: "This CNN worker is already training." });
      return;
    }
    explain(message);
    return;
  }
  if (message.type !== "train" && message.type !== "gradcam-train") return;
  if (Object.keys(message).some((key) => !["type", "config"].includes(key))) return;
  if (running) {
    emit({ type: "error", message: "This CNN worker is already training." });
    return;
  }
  if (message.type === "gradcam-train") void trainGap(message);
  else void train(message);
};
