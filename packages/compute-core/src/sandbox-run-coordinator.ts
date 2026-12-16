import { ComputeEngineRegistry, createLocalExperimentIdentity, SandboxAgentEngine } from "./experiment-engine.ts";
import type { ComputeEstimate } from "./experiment-engine.ts";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";

export type SandboxModuleId = "agent-workflow" | "agent-evaluation";
type SandboxRunProvenance = Extract<ExperimentEvent, { type: "result"; source: "JavaScript Web Worker" }>['provenance'];

export interface CoordinatedSandboxRun<T> {
  runId: string;
  promise: Promise<{ result: T; provenance: SandboxRunProvenance }>;
}

/** Routes the fixed agent workers through catalog selection and shared run events. */
export class SandboxRunCoordinator {
  private readonly registry = new ComputeEngineRegistry();
  private readonly engine: SandboxAgentEngine;
  private readonly activeRuns = new Map<string, AbortController>();

  constructor(workers: ConstructorParameters<typeof SandboxAgentEngine>[0]) {
    this.engine = new SandboxAgentEngine(workers);
    this.registry.register(this.engine);
  }

  start<T>(
    moduleId: SandboxModuleId,
    request: Record<string, unknown>,
    onEvent: (event: ExperimentEvent) => void,
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): CoordinatedSandboxRun<T> {
    const runId = createLocalExperimentIdentity("run");
    const attemptId = createLocalExperimentIdentity("attempt");
    const controller = new AbortController();
    this.activeRuns.set(runId, controller);
    const promise = this.execute<T>(moduleId, request, runId, attemptId, controller, onEvent, onEstimate)
      .finally(() => this.activeRuns.delete(runId));
    return { runId, promise };
  }

  async cancel(runId: string): Promise<void> {
    const controller = this.activeRuns.get(runId);
    if (controller) controller.abort();
    else await this.engine.cancel(runId);
  }

  private async execute<T>(
    moduleId: SandboxModuleId,
    request: Record<string, unknown>,
    runId: string,
    attemptId: string,
    controller: AbortController,
    onEvent: (event: ExperimentEvent) => void,
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): Promise<{ result: T; provenance: SandboxRunProvenance }> {
    const experiment = { moduleId, runId, attemptId, request, preference: "local-only" as const };
    const route = await this.registry.route(experiment, {
      javascript: typeof window !== "undefined",
      worker: typeof Worker !== "undefined" && typeof window !== "undefined",
      webAssembly: typeof WebAssembly !== "undefined",
      pyodideProbePassed: false,
    });
    if (controller.signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (route.engine !== this.engine) throw new Error(route.support.reason);
    const estimate = await route.engine.estimate(experiment);
    onEstimate?.(estimate);

    let result: T | null = null;
    let provenance: SandboxRunProvenance | null = null;
    for await (const event of route.engine.execute(experiment, controller.signal)) {
      onEvent(event);
      if (event.type === "result") {
        if (event.source !== "JavaScript Web Worker") throw new Error("The sandbox worker returned an unexpected event source.");
        result = event.result as T;
        provenance = event.provenance;
      } else if (event.type === "error") {
        throw new Error(event.message);
      } else if (event.type === "canceled") {
        throw new DOMException("Local computation canceled", "AbortError");
      }
    }
    if (controller.signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (result === null || provenance === null) throw new Error("The sandbox worker ended without a verified result and provenance.");
    return { result, provenance };
  }
}
