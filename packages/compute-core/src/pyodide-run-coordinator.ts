import { probeLocalRuntime } from "./local-runtime-probe.ts";
import { ComputeEngineRegistry, createLocalExperimentIdentity, PyodideEngine, type ComputeEstimate } from "./experiment-engine.ts";
import { LocalMlWorkerClient, type LocalRuntimeProvenance } from "./local-ml.ts";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";

export interface CoordinatedLocalRun<T> {
  /** Kept as the common UI handle; legacy callers may continue using numeric worker IDs. */
  requestId: string;
  promise: Promise<{
    result: T;
    provenance: LocalRuntimeProvenance;
    artifactProvenance: Record<string, unknown>;
    engineId: "PyodideEngine" | "ReplayEngine";
    executionMode: "live-local" | "recorded-replay";
  }>;
}

function formatDeclaredLimits(limits: Readonly<Record<string, unknown>>): string {
  return Object.entries(limits).map(([key, value]) => {
    const rendered = typeof value === "string" || typeof value === "number"
      ? String(value)
      : Array.isArray(value) ? value.join(", ") : JSON.stringify(value) ?? String(value);
    return `${key}=${rendered}`;
  }).join("; ");
}

/** Routes existing fixed Pyodide commands through the catalog and shared engine contract. */
export class PyodideRunCoordinator {
  readonly engine: PyodideEngine;
  private readonly registry = new ComputeEngineRegistry();
  private readonly activeRuns = new Map<string, AbortController>();

  private readonly client: LocalMlWorkerClient;

  constructor(client: LocalMlWorkerClient) {
    this.client = client;
    this.engine = new PyodideEngine(client);
    this.registry.register(this.engine);
  }

  start<T>(
    request: Record<string, unknown>,
    onProgress: (message: string) => void,
    moduleId = "classical-ml-workspace",
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): CoordinatedLocalRun<T> {
    const runId = createLocalExperimentIdentity("run");
    const attemptId = createLocalExperimentIdentity("attempt");
    const controller = new AbortController();
    this.activeRuns.set(runId, controller);
    const promise = this.execute<T>(moduleId, request, runId, attemptId, controller, onProgress, onEstimate)
      .finally(() => this.activeRuns.delete(runId));
    return { requestId: runId, promise };
  }

  /** Pre-load the browser runtime during idle time; see LocalMlWorkerClient.warm. */
  warm(): Promise<void> {
    return this.client.warm();
  }

  async cancel(runId: string): Promise<void> {
    const controller = this.activeRuns.get(runId);
    if (controller) controller.abort();
    else await this.engine.cancel(runId);
  }

  private async execute<T>(
    moduleId: string,
    request: Record<string, unknown>,
    runId: string,
    attemptId: string,
    controller: AbortController,
    onProgress: (message: string) => void,
    onEstimate?: (estimate: ComputeEstimate) => void,
  ): Promise<{
    result: T;
    provenance: LocalRuntimeProvenance;
    artifactProvenance: Record<string, unknown>;
    engineId: "PyodideEngine" | "ReplayEngine";
    executionMode: "live-local" | "recorded-replay";
  }> {
    onProgress("Checking local worker and WebAssembly support…");
    const probe = await probeLocalRuntime();
    if (controller.signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    const experiment = { moduleId, runId, attemptId, request, preference: "local-only" as const };
    const route = await this.registry.route(experiment, {
      javascript: typeof globalThis.window !== "undefined",
      worker: typeof Worker !== "undefined" && probe.workerReady,
      webAssembly: typeof WebAssembly !== "undefined" && probe.webassemblyReady,
      pyodideProbePassed: true,
    });
    if (route.engine !== this.engine) throw new Error(route.support.reason);
    const estimate: ComputeEstimate = await route.engine.estimate(experiment);
    onEstimate?.(estimate);
    const fallbackBounds = onEstimate ? "" : ` Declared input/work limits: ${formatDeclaredLimits(estimate.resourceLimits)}.`;
    onProgress(`${estimate.explanation}${fallbackBounds} The worker checks exact operation and data limits before scientific packages load.`);

    let result: T | null = null;
    let provenance: LocalRuntimeProvenance | null = null;
    let artifactProvenance: Record<string, unknown> | null = null;
    let engineId: "PyodideEngine" | "ReplayEngine" | null = null;
    let executionMode: "live-local" | "recorded-replay" | null = null;
    for await (const event of route.engine.execute(experiment, controller.signal)) {
      if (event.type === "queued" || event.type === "progress") onProgress(event.message);
      else if (event.type === "result") {
        result = event.result as T;
        if (event.source === "ReplayEngine") {
          provenance = event.provenance.source_provenance;
          artifactProvenance = { ...event.provenance };
          engineId = "ReplayEngine";
          executionMode = "recorded-replay";
        } else if (event.source === "Pyodide Web Worker") {
          provenance = event.provenance;
          artifactProvenance = { ...event.provenance };
          engineId = "PyodideEngine";
          executionMode = "live-local";
        } else {
          throw new Error("The Pyodide coordinator received provenance from an unsupported computation engine.");
        }
      } else if (event.type === "error") {
        throw new Error(event.message);
      } else if (event.type === "canceled") {
        throw new DOMException("Local computation canceled", "AbortError");
      }
    }
    if (!result || !provenance || !artifactProvenance || !engineId || !executionMode) {
      throw new Error("The local worker ended without a verified result and provenance.");
    }
    return { result, provenance, artifactProvenance, engineId, executionMode };
  }
}
