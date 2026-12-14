import { EXPERIMENT_EVENT_SCHEMA_VERSION, LOCAL_COMPUTE_PROTOCOL_VERSION } from "@confluence/schemas/worker-contract";
import { isGuardrailsSessionCommand } from "./guardrails-contract.ts";
import { MCP_DEMO_LIMITS, McpGuardrailSandbox, type GuardrailsSessionCommand, type GuardrailsSessionSnapshot } from "./guardrails.ts";

type WorkerCommandMessage = {
  type: "command";
  request_id: number;
  run_id: string;
  attempt_id: string;
  command: unknown;
};
type WorkerScope = {
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  postMessage(message: unknown): void;
};
const workerGlobal = self as unknown as WorkerScope;
const validId = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9._:-]{1,96}$/u.test(value);
const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
function isWorkerCommandMessage(value: unknown): value is WorkerCommandMessage {
  if (!isRecord(value) || Object.keys(value).length !== 5
    || !["type", "request_id", "run_id", "attempt_id", "command"].every((key) => Object.hasOwn(value, key))) return false;
  return value.type === "command" && Number.isInteger(value.request_id)
    && (value.request_id as number) >= 1 && (value.request_id as number) <= 2_147_483_647
    && validId(value.run_id) && validId(value.attempt_id);
}
const sandbox = new McpGuardrailSandbox();
const replay = new Map<number, { fingerprint: string; snapshot: GuardrailsSessionSnapshot }>();
let stateVersion = 0;
let highestRequestId = 0;
let active = false;
let sessionId: string | null = null;

workerGlobal.addEventListener("message", (event) => {
  if (!isWorkerCommandMessage(event.data)) return;
  const message = event.data;
  if (active) return;
  active = true;
  let sequence = 0;
  const emit = (fields: Record<string, unknown>) => {
    const envelope = {
      schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
      protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
      run_id: message.run_id,
      attempt_id: message.attempt_id,
      request_id: message.request_id,
      sequence: sequence + 1,
      timestamp: new Date().toISOString(),
      source: "JavaScript Web Worker",
      ...fields,
    };
    if (new TextEncoder().encode(JSON.stringify(envelope)).byteLength > MCP_DEMO_LIMITS.maxResponseBytes) {
      throw new Error("The Guardrails worker response exceeded its declared payload limit.");
    }
    sequence += 1;
    workerGlobal.postMessage(envelope);
  };

  emit({ type: "queued", message: "The bounded Guardrails session command was accepted." });
  emit({ type: "started" });
  try {
    const command = message.command;
    if (!isGuardrailsSessionCommand(command)) {
      sandbox.recordRejectedCommand();
      throw new TypeError("The Guardrails command failed its strict catalog schema or payload limit.");
    }
    const typedCommand = command as GuardrailsSessionCommand;
    if (typedCommand.requestId !== message.request_id) throw new TypeError("The command and worker envelope request IDs differ.");
    const fingerprint = JSON.stringify(typedCommand);
    const cached = replay.get(typedCommand.requestId);
    if (cached) {
      if (cached.fingerprint !== fingerprint) throw new TypeError("A request ID cannot be reused for a different Guardrails command.");
      emit({ type: "result", result: { session: cached.snapshot }, provenance: { engine: "JavaScript Web Worker", algorithm: "agent-guardrails" } });
      return;
    }
    if (sessionId !== null && typedCommand.sessionId !== sessionId) throw new TypeError("A worker session cannot change its session identity.");
    if (sessionId === null && typedCommand.expectedStateVersion !== 0) throw new TypeError("A new Guardrails worker session must begin at state version 0.");
    if (typedCommand.expectedStateVersion !== stateVersion) {
      const snapshot = sandbox.snapshot(typedCommand, "conflict", "The local session changed. Refresh the lesson state before sending another command.");
      emit({ type: "result", result: { session: snapshot }, provenance: { engine: "JavaScript Web Worker", algorithm: "agent-guardrails" } });
      return;
    }
    if (typedCommand.requestId <= highestRequestId) throw new TypeError("The Guardrails command is stale or outside the idempotency window.");
    sessionId ??= typedCommand.sessionId;
    const snapshot = sandbox.apply(typedCommand);
    stateVersion = snapshot.stateVersion;
    highestRequestId = typedCommand.requestId;
    replay.set(typedCommand.requestId, { fingerprint, snapshot });
    while (replay.size > MCP_DEMO_LIMITS.maxIdempotencyEntries) replay.delete(replay.keys().next().value as number);
    emit({ type: "result", result: { session: snapshot }, provenance: { engine: "JavaScript Web Worker", algorithm: "agent-guardrails" } });
  } catch (error) {
    const messageText = error instanceof Error ? error.message : "The Guardrails worker rejected the command safely.";
    emit({ type: "error", message: messageText.slice(0, 256) || "The Guardrails worker rejected the command safely." });
  } finally {
    active = false;
  }
});

