import { runAgentWorkflow } from "./workflow";

type RunMessage = { type: "run"; query: string; requestId: number };
const workerGlobal = self as unknown as {
  addEventListener(type: "message", listener: (event: MessageEvent<RunMessage>) => void): void;
  postMessage(message: unknown): void;
};

workerGlobal.addEventListener("message", async (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || !Number.isInteger(message.requestId)) return;
  try {
    const result = await runAgentWorkflow(message.query);
    workerGlobal.postMessage({ type: "result", requestId: message.requestId, result });
  } catch (error) {
    workerGlobal.postMessage({ type: "error", requestId: message.requestId, message: error instanceof Error ? error.message : "Workflow failed safely." });
  }
});
