import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION } from "@confluence/schemas/worker-contract";
import { runAgentEvaluationSuite, type AgentEvaluationResult } from "./evaluation.ts";
import { runAgentWorkflow } from "./workflow.ts";

type RunMessage = { type: "run"; requestId: number; runId: string; attemptId: string };
const workerGlobal = self as unknown as {
  addEventListener(type: "message", listener: (event: MessageEvent<RunMessage>) => void): void;
  postMessage(message: unknown): void;
};
const validId = (value: unknown): value is string =>
  typeof value === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(value);

workerGlobal.addEventListener("message", async (event) => {
  const message = event.data;
  if (!message || message.type !== "run" || !Number.isInteger(message.requestId)
    || message.requestId < 1 || message.requestId > 2147483647
    || !validId(message.runId) || !validId(message.attemptId)) return;

  let sequence = 0;
  const emit = (fields: Record<string, unknown>) => workerGlobal.postMessage({
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: message.runId,
    attempt_id: message.attemptId,
    request_id: message.requestId,
    sequence: ++sequence,
    timestamp: new Date().toISOString(),
    source: "JavaScript Web Worker",
    ...fields,
  });

  emit({ type: "queued", message: "The fixed local evaluation suite was accepted." });
  emit({ type: "started" });
  try {
    const result: AgentEvaluationResult = await runAgentEvaluationSuite({ runWorkflow: runAgentWorkflow });
    emit({
      type: "result",
      result: { evaluation: result },
      provenance: {
        engine: "JavaScript Web Worker",
        algorithm: "agent-evaluation",
        worker_elapsed_ms: Math.ceil(result.elapsedMs),
      },
    });
  } catch (error) {
    const messageText = error instanceof Error ? error.message : "Evaluation suite failed safely.";
    emit({ type: "error", message: messageText.slice(0, 4096) || "Evaluation suite failed safely." });
  }
});
