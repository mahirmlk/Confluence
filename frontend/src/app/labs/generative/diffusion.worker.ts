import { runDiffusionExperiment, type ExperimentOptions } from "./diffusion-core.mjs";

type RunRequest = { type: "run"; requestId: number; options: ExperimentOptions };
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<RunRequest>) => void): void;
  postMessage(message: unknown): void;
};

const workerScope = self as unknown as WorkerScope;

workerScope.addEventListener("message", (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || !Number.isInteger(message.requestId)) return;
  try {
    const result = runDiffusionExperiment(message.options);
    workerScope.postMessage({ type: "result", requestId: message.requestId, result });
  } catch (error) {
    workerScope.postMessage({
      type: "error",
      requestId: message.requestId,
      message: error instanceof Error ? error.message : "The local diffusion run failed safely.",
    });
  }
});
