import builderEngine from "./nn-builder-engine.cjs";
import builderSpec from "./nn-builder-spec.cjs";
import type { BuilderGradientClip, BuilderInitializer, BuilderLrSchedule, BuilderNormalization } from "./nn-builder-engine.d.cts";

interface BuilderLayer {
  units: number;
  activation: string;
  dropout: number;
}

interface ScheduleFields {
  lrSchedule?: BuilderLrSchedule;
  lrDecay?: number;
  lrStepEpochs?: number;
  gradientClip?: BuilderGradientClip | null;
  normalization?: BuilderNormalization;
  initializer?: BuilderInitializer;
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
  } & ScheduleFields;
}

interface RaceMessage {
  type: "race";
  config: {
    layers: BuilderLayer[];
    epochs: number;
    batchSize: number;
    learningRate: number;
    seed: number;
    sampleCount: number;
    optimizers: string[];
  } & ScheduleFields;
}

function validateScheduleFields(config: ScheduleFields & { learningRate: number; epochs: number }): void {
  // Engine helpers own the bounds; probe them at the worker boundary too.
  builderEngine.learningRateAtEpoch(config.lrSchedule ?? "constant", config.learningRate, 0, config.epochs, {
    decay: config.lrDecay,
    stepEpochs: config.lrStepEpochs,
  });
  builderEngine.validateGradientClip(config.gradientClip as never);
  if (config.normalization !== undefined && !builderEngine.NORMALIZATIONS.includes(config.normalization)) {
    throw new Error(`Unknown normalization "${String(config.normalization)}". Expected one of: ${builderEngine.NORMALIZATIONS.join(", ")}.`);
  }
  if (config.initializer !== undefined && !builderEngine.INITIALIZERS.includes(config.initializer)) {
    throw new Error(`Unknown initializer "${String(config.initializer)}". Expected one of: ${builderEngine.INITIALIZERS.join(", ")}.`);
  }
}

type IncomingMessage = TrainMessage | RaceMessage | { type: "cancel" };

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
  const requiredKeys = ["layers", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sampleCount"];
  const allowedKeys = [...requiredKeys, "lrSchedule", "lrDecay", "lrStepEpochs", "gradientClip", "normalization", "initializer"];
  if (!config || typeof config !== "object" || Array.isArray(config)
    || requiredKeys.some((key) => !(key in config))
    || Object.keys(config).some((key) => !allowedKeys.includes(key))) {
    throw new Error("A builder configuration with only the supported fields is required.");
  }
  validateScheduleFields(config);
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
            learning_rate: number; gradient_clip_enabled: boolean; gradient_clip_fraction: number;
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
              learning_rate: snapshot.learning_rate,
              gradient_clip_enabled: snapshot.gradient_clip_enabled,
              gradient_clip_fraction: snapshot.gradient_clip_fraction,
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
              learning_rate: last.learning_rate,
              gradient_clip_enabled: last.gradient_clip_enabled,
              gradient_clip_fraction: last.gradient_clip_fraction,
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

async function race(message: RaceMessage) {
  running = true;
  canceled = false;
  try {
    const config = message.config;
    const requiredKeys = ["layers", "epochs", "batchSize", "learningRate", "seed", "sampleCount", "optimizers"];
    const allowedKeys = [...requiredKeys, "lrSchedule", "lrDecay", "lrStepEpochs", "gradientClip", "normalization", "initializer"];
    if (!config || typeof config !== "object" || Array.isArray(config)
      || requiredKeys.some((key) => !(key in config))
      || Object.keys(config).some((key) => !allowedKeys.includes(key))) {
      throw new Error("A race configuration with only the supported fields is required.");
    }
    validateScheduleFields(config);
    const validation = builderSpec.validateArchitecture(config.layers);
    if (!validation.ok) throw new Error(validation.errors.join(" "));
    if (!Number.isInteger(config.epochs) || config.epochs < 10 || config.epochs > 200) throw new Error("Epochs must be between 10 and 200.");
    if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) throw new Error("Batch size must be between 4 and 64.");
    if (!Number.isFinite(config.learningRate) || config.learningRate < 0.001 || config.learningRate > 0.3) throw new Error("Learning rate must be between 0.001 and 0.3.");
    if (!Number.isInteger(config.seed) || config.seed < 0 || config.seed > 0xffffffff) throw new Error("Seed must be a 32-bit unsigned integer.");
    if (!Number.isInteger(config.sampleCount) || config.sampleCount < 40 || config.sampleCount > 512) throw new Error("Sample count must be between 40 and 512.");
    if (!Array.isArray(config.optimizers) || config.optimizers.length < 2 || config.optimizers.length > 5
      || config.optimizers.some((name) => !builderEngine.OPTIMIZERS.includes(name as never))
      || new Set(config.optimizers).size !== config.optimizers.length) {
      throw new Error(`Race needs 2 to 5 distinct optimizers from: ${builderEngine.OPTIMIZERS.join(", ")}.`);
    }
    emit({ type: "race-started" });
    const result = await builderEngine.trainOptimizerRace(
      {
        ...config,
        optimizers: config.optimizers as Parameters<typeof builderEngine.trainOptimizerRace>[0]["optimizers"],
      },
      (event) => {
        if (event.type === "optimizer-epoch") {
          emit({
            type: "optimizer-epoch",
            optimizer: event.optimizer,
            snapshot: event.snapshot,
            diverged: event.diverged,
          });
        } else if (event.type === "optimizer-done") {
          emit({ type: "optimizer-done", optimizer: event.optimizer, entry: event.entry });
        }
      },
      () => canceled,
    );
    if (canceled) {
      emit({ type: "canceled" });
    } else {
      emit({ type: "race-result", result });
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
  if (message.type !== "train" && message.type !== "race") return;
  if (Object.keys(message).some((key) => !["type", "config"].includes(key))) return;
  if (running) {
    emit({ type: "error", message: "This builder worker is already training a model." });
    return;
  }
  if (message.type === "race") void race(message);
  else void train(message);
};
