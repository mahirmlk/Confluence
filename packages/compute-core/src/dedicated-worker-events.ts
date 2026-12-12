import {
  isValidExperimentEventTransition,
  parseExperimentEvent,
  type ExperimentEvent,
  type ExperimentEventSource,
} from "../../schemas/src/worker-contract.ts";

export interface DedicatedWorkerRunIdentity {
  source: ExperimentEventSource;
  runId: string;
  attemptId: string;
  requestId: number;
}

export type DedicatedWorkerFailure = "invalid-event" | "worker-error" | "message-error" | "event-handler-error";

/** Bind one dedicated Worker to one run attempt and enforce the shared event boundary. */
export function bindDedicatedWorkerEvents(
  worker: Worker,
  identity: DedicatedWorkerRunIdentity,
  onEvent: (event: ExperimentEvent) => void,
  onFailure: (failure: DedicatedWorkerFailure) => void,
  options: { terminateOnTerminal?: boolean } = {},
): () => void {
  let closed = false;
  let sequence = 0;
  let previousType: ExperimentEvent["type"] | null = null;
  const detach = () => {
    if (closed) return;
    closed = true;
    worker.onmessage = null;
    worker.onerror = null;
    worker.onmessageerror = null;
  };
  const dispose = () => {
    if (closed) return;
    detach();
    if (options.terminateOnTerminal !== false) worker.terminate();
  };
  const fail = (failure: DedicatedWorkerFailure) => {
    if (closed) return;
    detach();
    worker.terminate();
    onFailure(failure);
  };

  worker.onmessage = (message: MessageEvent<unknown>) => {
    if (closed) return;
    const event = parseExperimentEvent(message.data);
    if (!event || event.source !== identity.source || event.run_id !== identity.runId
      || event.attempt_id !== identity.attemptId || event.request_id !== identity.requestId
      || event.sequence !== sequence + 1 || !isValidExperimentEventTransition(previousType, event.type)) {
      fail("invalid-event");
      return;
    }
    sequence = event.sequence;
    previousType = event.type;
    try {
      onEvent(event);
    } catch {
      fail("event-handler-error");
      return;
    }
    if (event.type === "result" || event.type === "error" || event.type === "canceled") dispose();
  };
  worker.onerror = () => fail("worker-error");
  worker.onmessageerror = () => fail("message-error");
  return dispose;
}
