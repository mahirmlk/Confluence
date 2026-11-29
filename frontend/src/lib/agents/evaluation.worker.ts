import { runAgentEvaluationSuite, type AgentEvaluationResult } from "./evaluation";
import { runAgentWorkflow } from "./workflow";

type RunMessage = { type: "run"; requestId: number };
const workerGlobal = self as unknown as {
  addEventListener(type: "message", listener: (event: MessageEvent<RunMessage>) => void): void;
  postMessage(message: unknown): void;
};

workerGlobal.addEventListener("message", async (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || !Number.isInteger(message.requestId)) return;
  try {
    const result: AgentEvaluationResult = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
    workerGlobal.postMessage({ type: "result", requestId: message.requestId, result });
  } catch (error) {
    workerGlobal.postMessage({
      type: "error",
      requestId: message.requestId,
      message: error instanceof Error ? error.message : "Evaluation suite failed safely.",
    });
  }
});
