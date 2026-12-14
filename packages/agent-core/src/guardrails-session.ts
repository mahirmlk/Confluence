import { LAB_MODULES, validateLabConfig } from "../../module-registry/index.cjs";
import { bindDedicatedWorkerEvents } from "../../compute-core/src/dedicated-worker-events.ts";
import {
  ComputeEngineRegistry,
  createLocalExperimentIdentity,
  type ComputeEngine,
  type ComputeEstimate,
  type ComputeExperiment,
  type DeviceCapabilities,
  type SupportResult,
} from "../../compute-core/src/experiment-engine.ts";
import { resolveLabRouteReadiness } from "../../compute-core/src/lab-route-capability.ts";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { isGuardrailsSessionCommand, isGuardrailsSessionSnapshot } from "./guardrails-contract.ts";
import { MCP_DEMO_LIMITS, type GuardrailsAction, type GuardrailsSessionCommand, type GuardrailsSessionSnapshot } from "./guardrails.ts";

export type GuardrailsWorkerFactory = () => Worker;

function newGuardrailsSessionId(): string {
  if (typeof globalThis.crypto?.randomUUID === "function") return globalThis.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto?.getRandomValues === "function") globalThis.crypto.getRandomValues(bytes);
  else for (let index = 0; index < bytes.length; index += 1) bytes[index] = (Date.now() + index * 31) & 0xff;
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

class GuardrailsSessionEngine implements ComputeEngine {
  readonly id = "GuardrailsSessionEngine";
  private readonly workerFactory: GuardrailsWorkerFactory;
  private readonly workers = new Map<string, Worker>();
  private readonly activeRuns = new Map<string, () => void>();
  private readonly activeSessions = new Set<string>();

  constructor(workerFactory: GuardrailsWorkerFactory) { this.workerFactory = workerFactory; }

  async supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult> {
    const labModule = LAB_MODULES.find((item) => item.id === experiment.moduleId);
    const capabilities = labModule?.capabilities;
    if (!labModule || !capabilities || capabilities.engineId !== this.id || labModule.compute !== "sandbox") {
      return { supported: false, status: "unsupported", reason: "This adapter supports only the catalogued Guardrails session module.", engineId: this.id, commandValidation: "not-applicable" };
    }
    if (experiment.preference !== "local-only" || !isGuardrailsSessionCommand(experiment.request)
      || !validateLabConfig(labModule.id, capabilities.configSchemaVersion, experiment.request).valid) {
      return { supported: false, status: "unsupported", reason: "The Guardrails command must match its strict, versioned local session schema.", engineId: this.id, commandValidation: "worker-boundary" };
    }
    const readiness = resolveLabRouteReadiness(labModule.compute, caps);
    if (readiness.status !== "ready") return { supported: false, ...readiness, engineId: this.id, commandValidation: "not-applicable" };
    if (!caps.worker) return { supported: false, status: "unavailable", reason: "This browser cannot start the same-origin worker required for the page-session lesson.", engineId: this.id, commandValidation: "not-applicable" };
    return { supported: true, status: "ready", reason: "The fixed local Guardrails session worker is available; arbitrary tools and network access remain disabled.", engineId: this.id, commandValidation: "worker-boundary" };
  }

  async estimate(experiment: ComputeExperiment): Promise<ComputeEstimate> {
    const labModule = LAB_MODULES.find((item) => item.id === experiment.moduleId);
    if (!labModule?.capabilities || labModule.capabilities.engineId !== this.id) throw new Error("A catalogued Guardrails session is required for a local estimate.");
    return {
      kind: "bounded-local", basis: "resourceLimits", status: "not-measured", wallClockMs: null, peakMemoryBytes: null,
      resourceLimits: labModule.capabilities.resourceLimits,
      explanation: "The lesson uses fixed command, response, draft, audit, and replay-cache bounds; device time and memory are not measured.",
    };
  }

  async *execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent> {
    const command = experiment.request as unknown as GuardrailsSessionCommand;
    if (!isGuardrailsSessionCommand(command)) throw new TypeError("The Guardrails session command is invalid.");
    if (signal.aborted) throw new DOMException("Guardrails local session canceled", "AbortError");
    if (this.activeSessions.has(command.sessionId)) throw new Error("A Guardrails worker session accepts one command at a time.");
    let worker = this.workers.get(command.sessionId);
    if (!worker) {
      worker = this.workerFactory();
      this.workers.set(command.sessionId, worker);
    }
    this.activeSessions.add(command.sessionId);
    const requestId = command.requestId;
    const events: ExperimentEvent[] = [];
    let settled = false;
    let failure: unknown;
    let wake: (() => void) | undefined;
    let dispose: () => void = () => {};
    const notify = () => { const current = wake; wake = undefined; current?.(); };
    const terminateSession = () => {
      dispose();
      this.workers.get(command.sessionId)?.terminate();
      this.workers.delete(command.sessionId);
    };
    dispose = bindDedicatedWorkerEvents(worker, {
      source: "JavaScript Web Worker", runId: experiment.runId, attemptId: experiment.attemptId, requestId,
    }, (event) => {
      if (event.type === "result") {
        const session = event.result.session;
        if (event.source !== "JavaScript Web Worker" || event.provenance.engine !== "JavaScript Web Worker"
          || event.provenance.algorithm !== "agent-guardrails" || !isGuardrailsSessionSnapshot(session)
          || session.sessionId !== command.sessionId || session.requestId !== command.requestId
          || session.expectedStateVersion !== command.expectedStateVersion) throw new Error("The Guardrails worker returned an uncorrelated or malformed session result.");
      }
      events.push(event);
      if (event.type === "result" || event.type === "error" || event.type === "canceled") settled = true;
      notify();
    }, (reason) => {
      failure = new Error(`The Guardrails worker ended without a valid correlated event (${reason}).`);
      settled = true;
      this.workers.delete(command.sessionId);
      notify();
    }, { terminateOnTerminal: false });
    const abort = () => {
      if (settled) return;
      failure = new DOMException("Guardrails local session canceled", "AbortError");
      settled = true;
      terminateSession();
      notify();
    };
    this.activeRuns.set(experiment.runId, abort);
    signal.addEventListener("abort", abort, { once: true });
    try {
      worker.postMessage({ type: "command", request_id: requestId, run_id: experiment.runId, attempt_id: experiment.attemptId, command });
    } catch (error) {
      failure = error;
      settled = true;
      terminateSession();
      notify();
    }

    try {
      while (true) {
        const event = events.shift();
        if (event) {
          yield event;
          if (event.type === "result" || event.type === "error" || event.type === "canceled") return;
          continue;
        }
        if (settled) {
          if (failure) throw failure;
          return;
        }
        await new Promise<void>((resolve) => { wake = resolve; });
      }
    } finally {
      signal.removeEventListener("abort", abort);
      this.activeRuns.delete(experiment.runId);
      this.activeSessions.delete(command.sessionId);
      dispose();
    }
  }

  async cancel(runId: string): Promise<void> { this.activeRuns.get(runId)?.(); }

  disposeSession(sessionId: string): void {
    this.workers.get(sessionId)?.terminate();
    this.workers.delete(sessionId);
  }
}

/** A serialized command client over one page-lifetime worker selected from the shared catalog. */
export class GuardrailsSessionCoordinator {
  private readonly engine: GuardrailsSessionEngine;
  private readonly registry = new ComputeEngineRegistry();
  private sessionId = newGuardrailsSessionId();
  private nextRequestId = 0;
  private stateVersion = 0;
  private queue: Promise<unknown> = Promise.resolve();
  private generation = 0;
  private activeController: AbortController | null = null;

  constructor(workerFactory: GuardrailsWorkerFactory) {
    this.engine = new GuardrailsSessionEngine(workerFactory);
    this.registry.register(this.engine);
  }

  dispatch(action: GuardrailsAction): Promise<GuardrailsSessionSnapshot> {
    const generation = this.generation;
    const request = this.queue.then(() => {
      if (generation !== this.generation) throw new DOMException("Guardrails local session canceled", "AbortError");
      const command = this.makeCommand(action);
      return this.dispatchCommand(command);
    });
    this.queue = request.then(() => undefined, () => undefined);
    return request;
  }

  private makeCommand(action: GuardrailsAction): GuardrailsSessionCommand {
    if (this.nextRequestId >= 2_147_483_647 || this.stateVersion >= 2_147_483_647) {
      throw new RangeError("This local lesson session reached its bounded command limit. Reset the session to continue.");
    }
    this.nextRequestId += 1;
    return { sessionId: this.sessionId, requestId: this.nextRequestId, expectedStateVersion: this.stateVersion, action };
  }

  private async dispatchCommand(command: GuardrailsSessionCommand): Promise<GuardrailsSessionSnapshot> {
    const runId = createLocalExperimentIdentity("run");
    const attemptId = createLocalExperimentIdentity("attempt");
    const controller = new AbortController();
    this.activeController = controller;
    const experiment = { moduleId: "agent-guardrails", runId, attemptId, request: command as unknown as Record<string, unknown>, preference: "local-only" as const };
    try {
    const route = await this.registry.route(experiment, {
      javascript: typeof window !== "undefined", worker: typeof Worker !== "undefined" && typeof window !== "undefined",
      webAssembly: typeof WebAssembly !== "undefined", pyodideProbePassed: false,
    });
    if (route.engine !== this.engine) throw new Error(route.support.reason);
    await route.engine.estimate(experiment);
    let snapshot: GuardrailsSessionSnapshot | null = null;
    for await (const event of route.engine.execute(experiment, controller.signal)) {
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "canceled") throw new DOMException("The Guardrails session was canceled.", "AbortError");
      if (event.type === "result") snapshot = event.result.session as unknown as GuardrailsSessionSnapshot;
    }
    if (!snapshot || snapshot.sessionId !== command.sessionId || snapshot.requestId !== command.requestId
      || snapshot.expectedStateVersion !== command.expectedStateVersion) throw new Error("The Guardrails session result did not match this command.");
    this.stateVersion = snapshot.stateVersion;
    return snapshot;
    } finally {
      if (this.activeController === controller) this.activeController = null;
    }
  }

  reset(): void {
    this.generation += 1;
    this.activeController?.abort();
    this.activeController = null;
    this.engine.disposeSession(this.sessionId);
    this.sessionId = newGuardrailsSessionId();
    this.nextRequestId = 0;
    this.stateVersion = 0;
  }

  dispose(): void {
    this.generation += 1;
    this.activeController?.abort();
    this.activeController = null;
    this.engine.disposeSession(this.sessionId);
  }
}

export function createGuardrailsWorker(): Worker {
  if (typeof Worker === "undefined") throw new Error("Web Workers are unavailable in this browser.");
  return new Worker(new URL("./guardrails.worker.ts", import.meta.url), { type: "module", name: "confluence-guardrails-session" });
}

export { MCP_DEMO_LIMITS };
