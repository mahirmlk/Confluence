import { ComputeEngineRegistry, createLocalExperimentIdentity, JavaScriptEngine, type JavaScriptModuleId, type JavaScriptWorkerFactories } from "./experiment-engine.ts";
import type { ComputeEstimate } from "./experiment-engine.ts";
import type { ExperimentEvent, JavaScriptRuntimeProvenance } from "@confluence/schemas/worker-contract";

export interface CoordinatedJavaScriptRun<T> {
  runId: string;
  promise: Promise<{ result: T; provenance: JavaScriptRuntimeProvenance; completedAt: string }>;
}

/** Routes fixed, bounded JavaScript lab workers through the shared engine contract. */
export class JavaScriptRunCoordinator {
  private readonly registry = new ComputeEngineRegistry();
  private readonly engine: JavaScriptEngine;
  private readonly activeRuns = new Map<string, AbortController>();

  constructor(workers: JavaScriptWorkerFactories) {
    this.engine = new JavaScriptEngine(workers);
    this.registry.register(this.engine);
  }

  start<T>(
    moduleId: JavaScriptModuleId,
    request: Record<string, unknown>,
    onEvent: (event: ExperimentEvent) => void,
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): CoordinatedJavaScriptRun<T> {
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
    moduleId: JavaScriptModuleId,
    request: Record<string, unknown>,
    runId: string,
    attemptId: string,
    controller: AbortController,
    onEvent: (event: ExperimentEvent) => void,
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): Promise<{ result: T; provenance: JavaScriptRuntimeProvenance; completedAt: string }> {
    const experiment = { moduleId, runId, attemptId, request, preference: "local-only" as const };
    const route = await this.registry.route(experiment, {
      javascript: typeof window !== "undefined",
      worker: typeof Worker !== "undefined" && typeof window !== "undefined",
      webAssembly: typeof WebAssembly !== "undefined",
      pyodideProbePassed: false,
    });
    if (controller.signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (route.engine !== this.engine) throw new Error(route.support.reason);
    onEstimate?.(await route.engine.estimate(experiment));

    let result: T | null = null;
    let provenance: JavaScriptRuntimeProvenance | null = null;
    let completedAt: string | null = null;
    for await (const event of route.engine.execute(experiment, controller.signal)) {
      onEvent(event);
      if (event.type === "result") {
        if (event.source !== "JavaScript Web Worker") throw new Error("The JavaScript worker returned an unexpected event source.");
        if (event.provenance.algorithm !== moduleId) throw new Error("The JavaScript worker provenance does not match the selected lab.");
        result = event.result as T;
        provenance = event.provenance;
        completedAt = event.timestamp;
      } else if (event.type === "error") {
        throw new Error(event.message);
      } else if (event.type === "canceled") {
        throw new DOMException("Local computation canceled", "AbortError");
      }
    }
    if (controller.signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (result === null || provenance === null || completedAt === null) {
      throw new Error("The JavaScript worker ended without a verified result, provenance, and completion timestamp.");
    }
    return { result, provenance, completedAt };
  }
}
