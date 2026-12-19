import { LAB_MODULES, validateLabConfig, type LabModule } from "@confluence/module-registry";
import { LocalMlWorkerClient, type LocalExperimentIdentity } from "./local-ml.ts";
import { resolveLabRouteReadiness, type BrowserComputeCapabilities, type LabRouteReadiness } from "./lab-route-capability.ts";
import { bindDedicatedWorkerEvents } from "./dedicated-worker-events.ts";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { validateGrid, type GridConfig } from "@confluence/rl-core/gridworld";
import { validateEfficiencyConfig, type EfficiencyConfig } from "@confluence/llm-core/inference-efficiency";

export interface ComputeExperiment {
  moduleId: string;
  runId: string;
  attemptId: string;
  /** Only fixed, schema-checked operations accepted by the selected engine. */
  request: Record<string, unknown>;
  preference: "automatic-local-first" | "local-only" | "recorded" | "notebook-export" | "hosted-ai";
}

export type DeviceCapabilities = BrowserComputeCapabilities;

export interface SupportResult {
  supported: boolean;
  status: LabRouteReadiness["status"] | "unsupported";
  reason: string;
  engineId: string;
  commandValidation: "worker-boundary" | "not-applicable";
}

export interface ComputeEstimate {
  kind: "bounded-local" | "analytic";
  basis: "resourceLimits";
  status: "not-measured";
  wallClockMs: null;
  peakMemoryBytes: null;
  resourceLimits: Readonly<Record<string, unknown>>;
  explanation: string;
}

export interface ComputeEngine {
  id: string;
  supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult>;
  estimate(experiment: ComputeExperiment): Promise<ComputeEstimate>;
  execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent>;
  cancel(runId: string): Promise<void>;
}

export interface EngineRoute {
  engine: ComputeEngine | null;
  support: SupportResult;
}

const PYODIDE_OPERATIONS = new Set([
  "visualization", "synthetic-classification", "builtin-classification", "uploaded-classification", "uploaded-autopsy", "uploaded-permutation",
  "uploaded-calibration", "uploaded-fairness", "uploaded-robustness", "autopsy", "permutation", "counterfactual", "partial-dependence", "imbalance", "hyperparameter-search", "hyperparameter-grid-search", "bias-variance",
  "calibration", "fairness", "robustness", "pipeline", "uploaded-pipeline", "regression", "regression-metrics", "training-errors", "training-playground", "algorithm-race", "benchmark-suite", "hyperparameter-comparison", "dataset-generator-preview",
  "regression-learning-curve", "regression-cross-validation", "classification-metrics",
  "classification-learning-curve", "classification-cross-validation", "classification-coefficients", "recommendations",
  "clustering", "clustering-elbow", "decision-path", "prediction-explanation", "dim-reduction", "pca-explore",
]);

const moduleFor = (id: string): LabModule | undefined => LAB_MODULES.find((labModule) => labModule.id === id);

export function createLocalExperimentIdentity(prefix: "run" | "attempt" | "pipeline" | "logistic"): string {
  const random = typeof globalThis.crypto !== "undefined" && typeof globalThis.crypto.randomUUID === "function"
    ? globalThis.crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 14)}`;
  return `${prefix}-${random}`;
}

/** Resolve only the engine named by the shared lab module catalog; never try an unrequested remote compute fallback. */
export class ComputeEngineRegistry {
  private readonly engines = new Map<string, ComputeEngine>();

  register(engine: ComputeEngine): void {
    if (["RemoteCPUEngine", "RemoteGPUEngine", "HostedAIEngine"].includes(engine.id)) {
      throw new Error("Remote compute and provider-operation adapters must remain outside the local scientific compute registry.");
    }
    if (this.engines.has(engine.id)) throw new Error(`Compute engine ${engine.id} is already registered.`);
    this.engines.set(engine.id, engine);
  }

  async route(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<EngineRoute> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || !labModule.capabilities) {
      return { engine: null, support: { supported: false, status: "unsupported", reason: "The experiment has no shared engine capability record.", engineId: "none", commandValidation: "not-applicable" } };
    }
    const engine = this.engines.get(labModule.capabilities.engineId) ?? null;
    if (!engine) {
      return { engine: null, support: { supported: false, status: "unsupported", reason: `The catalog requires ${labModule.capabilities.engineId}, but that adapter is not registered in this browser.`, engineId: labModule.capabilities.engineId, commandValidation: "not-applicable" } };
    }
    const support = await engine.supports(experiment, caps);
    return { engine: support.supported ? engine : null, support };
  }
}

function requestOperation(request: Record<string, unknown>): string | null {
  if (request.operation === undefined) return "visualization";
  return typeof request.operation === "string" ? request.operation : null;
}

function transformerSequenceLength(prompt: string): number {
  const words = prompt.trim().match(/\S+/gu) ?? [];
  return 1 + words.reduce((count, word) => count + (word.length > 1 && word.endsWith(".") ? 2 : 1), 0);
}

function isDenseArray(value: unknown, length: number): value is unknown[] {
  return Array.isArray(value) && value.length === length && Object.getPrototypeOf(value) === Array.prototype
    && Object.keys(value).length === length && Object.keys(value).every((key, index) => key === String(index));
}

function isSafeIdentity(identity: LocalExperimentIdentity): boolean {
  return /^[A-Za-z0-9._:-]{1,96}$/.test(identity.runId)
    && /^[A-Za-z0-9._:-]{1,96}$/.test(identity.attemptId);
}

/**
 * Common engine adapter for the fixed-command Pyodide worker. The worker stays
 * responsible for validating exact request schemas and resource budgets; this
 * layer selects the engine from the shared lab module catalog and forwards the
 * validated, correlated event stream without inventing timing or results.
 */
export class PyodideEngine implements ComputeEngine {
  readonly id = "PyodideEngine";
  private readonly activeRuns = new Map<string, number>();
  private readonly client: LocalMlWorkerClient;

  constructor(client: LocalMlWorkerClient) { this.client = client; }

  async supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule) return this.unsupported("The experiment is not listed in the shared lab catalog.");
    if (labModule.compute !== "pyodide") return this.unsupported(`The ${labModule.title} route uses ${labModule.capabilities?.engineId ?? labModule.compute}, not Pyodide.`);
    if (experiment.preference !== "automatic-local-first" && experiment.preference !== "local-only") {
      return this.unsupported("Pyodide runs only under an explicit local-first or local-only preference.");
    }
    const operation = requestOperation(experiment.request);
    if (!operation || !PYODIDE_OPERATIONS.has(operation)) {
      return this.unsupported("This request is not one of the fixed Pyodide worker commands.");
    }
    if (labModule.id === "classical-ml-workspace" && !labModule.capabilities?.configSchema) {
      return this.unsupported("The classical ML workspace has no registered versioned request schema.");
    }
    if (labModule.capabilities?.configSchema
      && !validateLabConfig(experiment.moduleId, labModule.capabilities.configSchemaVersion, experiment.request).valid) {
      return this.unsupported("The request does not match this lab's versioned catalog configuration schema.");
    }
    const readiness = resolveLabRouteReadiness("pyodide", caps);
    return {
      supported: readiness.status === "ready",
      status: readiness.status,
      reason: readiness.status === "ready"
        ? `${readiness.reason} The worker validates this command's dataset, parameters, and work budget before loading scientific packages.`
        : readiness.reason,
      engineId: this.id,
      commandValidation: "worker-boundary",
    };
  }

  async estimate(experiment: ComputeExperiment): Promise<ComputeEstimate> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "pyodide" || !labModule.capabilities) {
      throw new Error("A catalogued Pyodide module is required for a local compute estimate.");
    }
    const declared = labModule.capabilities.computeEstimate;
    return {
      kind: declared.kind,
      basis: declared.basis,
      status: "not-measured",
      wallClockMs: null,
      peakMemoryBytes: null,
      resourceLimits: labModule.capabilities.resourceLimits,
      explanation: "This is a bounded local route, not a device-specific performance estimate. Exact command limits are checked in the worker before runtime initialization.",
    };
  }

  async *execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent> {
    if (!isSafeIdentity(experiment)) throw new TypeError("Run and attempt IDs must be 1–96 safe ASCII characters.");
    if (this.activeRuns.has(experiment.runId)) throw new Error("This run ID already has an active local attempt.");
    if (signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    const labModule = moduleFor(experiment.moduleId);
    const operation = requestOperation(experiment.request);
    if (!labModule || labModule.compute !== "pyodide" || !operation || !PYODIDE_OPERATIONS.has(operation)
      || (labModule.id === "classical-ml-workspace" && !labModule.capabilities?.configSchema)
      || (labModule.capabilities?.configSchema
        && !validateLabConfig(experiment.moduleId, labModule.capabilities.configSchemaVersion, experiment.request).valid)
      || !["automatic-local-first", "local-only"].includes(experiment.preference)) {
      throw new Error("The experiment is not eligible for a fixed Pyodide worker command.");
    }

    const events: ExperimentEvent[] = [];
    let settled = false;
    let failure: unknown;
    let wake: (() => void) | undefined;
    const notify = () => { const current = wake; wake = undefined; current?.(); };
    const started = this.client.runExperiment<Record<string, unknown>>(
      experiment.request,
      (event) => { events.push(event); notify(); },
      { runId: experiment.runId, attemptId: experiment.attemptId },
    );
    this.activeRuns.set(experiment.runId, started.requestId);
    const abort = () => this.client.cancel(started.requestId);
    signal.addEventListener("abort", abort, { once: true });
    void started.promise.then(
      () => { settled = true; notify(); },
      (error: unknown) => { failure = error; settled = true; notify(); },
    );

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
      if (!settled) this.client.cancel(started.requestId);
    }
  }

  async cancel(runId: string): Promise<void> {
    const requestId = this.activeRuns.get(runId);
    if (requestId !== undefined) this.client.cancel(requestId);
  }

  private unsupported(reason: string): SupportResult {
    return { supported: false, status: "unsupported", reason, engineId: this.id, commandValidation: "not-applicable" };
  }
}

export type SandboxWorkerFactory = () => Worker;
let nextSandboxRequestId = 0;

/** Adapter for the fixed, reviewed agent workers registered as sandbox modules. */
export class SandboxAgentEngine implements ComputeEngine {
  readonly id = "SandboxAgentEngine";
  private readonly activeRuns = new Map<string, { worker: Worker; abort: () => void }>();
  private readonly workers: Readonly<Record<"agent-workflow" | "agent-evaluation", SandboxWorkerFactory>>;

  constructor(workers: Readonly<Record<"agent-workflow" | "agent-evaluation", SandboxWorkerFactory>>) { this.workers = workers; }

  async supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "sandbox" || !Object.hasOwn(this.workers, experiment.moduleId)) {
      return this.unsupported("The experiment is not one of the catalogued fixed agent workers.");
    }
    if (experiment.preference !== "automatic-local-first" && experiment.preference !== "local-only") {
      return this.unsupported("Sandbox agent runs require an explicit local-first or local-only preference.");
    }
    if (!this.validRequest(experiment.moduleId, experiment.request)) {
      return this.unsupported("The request does not match the bounded input schema for this fixed agent worker.");
    }
    const readiness = resolveLabRouteReadiness("sandbox", caps);
    return {
      supported: readiness.status === "ready",
      status: readiness.status,
      reason: readiness.status === "ready"
        ? `${readiness.reason} The selected worker accepts only its reviewed, bounded request schema.`
        : readiness.reason,
      engineId: this.id,
      commandValidation: "worker-boundary",
    };
  }

  async estimate(experiment: ComputeExperiment): Promise<ComputeEstimate> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "sandbox" || !labModule.capabilities) {
      throw new Error("A catalogued sandbox module is required for a local estimate.");
    }
    return {
      kind: "bounded-local",
      basis: "resourceLimits",
      status: "not-measured",
      wallClockMs: null,
      peakMemoryBytes: null,
      resourceLimits: labModule.capabilities.resourceLimits,
      explanation: "This is the catalog's request and workflow bound; execution time and peak memory are not measured estimates.",
    };
  }

  async *execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent> {
    if (!isSafeIdentity(experiment)) throw new TypeError("Run and attempt IDs must be 1–96 safe ASCII characters.");
    if (this.activeRuns.has(experiment.runId)) throw new Error("This run ID already has an active sandbox attempt.");
    if (signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (!this.validRequest(experiment.moduleId, experiment.request)
      || !["automatic-local-first", "local-only"].includes(experiment.preference)) {
      throw new Error("The experiment is not eligible for a fixed sandbox worker.");
    }

    const workerFactory = this.workers[experiment.moduleId as "agent-workflow" | "agent-evaluation"];
    const worker = workerFactory();
    nextSandboxRequestId = nextSandboxRequestId >= 2_147_483_647 ? 1 : nextSandboxRequestId + 1;
    const requestId = nextSandboxRequestId;
    const events: ExperimentEvent[] = [];
    let settled = false;
    let failure: unknown;
    let wake: (() => void) | undefined;
    let dispose: () => void = () => {};
    const notify = () => { const current = wake; wake = undefined; current?.(); };
    dispose = bindDedicatedWorkerEvents(worker, {
      source: "JavaScript Web Worker",
      runId: experiment.runId,
      attemptId: experiment.attemptId,
      requestId,
    }, (event) => {
      events.push(event);
      if (event.type === "result" || event.type === "error" || event.type === "canceled") settled = true;
      notify();
    }, (reason) => {
      failure = new Error(`The sandbox worker ended without a valid event (${reason}).`);
      settled = true;
      notify();
    });
    const abort = () => {
      if (settled) return;
      failure = new DOMException("Local computation canceled", "AbortError");
      settled = true;
      dispose();
      notify();
    };
    this.activeRuns.set(experiment.runId, { worker, abort });
    signal.addEventListener("abort", abort, { once: true });
    try {
      const message = experiment.moduleId === "agent-workflow"
        ? { type: "run", query: experiment.request.query, requestId, runId: experiment.runId, attemptId: experiment.attemptId }
        : { type: "run", requestId, runId: experiment.runId, attemptId: experiment.attemptId };
      worker.postMessage(message);
    } catch (error) {
      failure = error;
      settled = true;
      dispose();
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
      dispose();
    }
  }

  async cancel(runId: string): Promise<void> {
    this.activeRuns.get(runId)?.abort();
  }

  private validRequest(moduleId: string, request: Record<string, unknown>): boolean {
    if (typeof request !== "object" || request === null || Array.isArray(request)) return false;
    const prototype = Object.getPrototypeOf(request);
    if (prototype !== Object.prototype && prototype !== null) return false;
    const configSchemaVersion = moduleFor(moduleId)?.capabilities?.configSchemaVersion ?? 0;
    if (!validateLabConfig(moduleId, configSchemaVersion, request).valid) return false;
    if (moduleId === "agent-workflow") {
      return Object.keys(request).length === 1 && Object.hasOwn(request, "query")
        && typeof request.query === "string" && request.query.trim().length > 0 && request.query.length <= 180;
    }
    return moduleId === "agent-evaluation" && Object.keys(request).length === 0;
  }

  private unsupported(reason: string): SupportResult {
    return { supported: false, status: "unsupported", reason, engineId: this.id, commandValidation: "not-applicable" };
  }
}

let nextJavaScriptRequestId = 0;
export type JavaScriptModuleId = "generative-diffusion" | "flow-matching" | "vectors" | "matrices" | "matrix-svd" | "info-theory" | "bayes" | "chain-rule" | "discrete-probability" | "discrete-poisson" | "continuous-distributions" | "derivatives" | "span-bases" | "sampling-statistics" | "optimization" | "multivariable-calculus" | "mutual-information" | "forecasting" | "reinforcement-learning" | "text-generation" | "computer-vision" | "retrieval" | "inference-efficiency" | "tokenizer-position" | "transformer-microscope";
export type JavaScriptWorkerFactories = Readonly<Partial<Record<JavaScriptModuleId, DedicatedWorkerFactory>>>;

/** Adapter for fixed, bounded JavaScript lab workers; it never accepts executable code. */
export class JavaScriptEngine implements ComputeEngine {
  readonly id = "JavaScriptEngine";
  private readonly activeRuns = new Map<string, { worker: Worker; abort: () => void }>();
  private readonly workers: JavaScriptWorkerFactories;

  constructor(workers: JavaScriptWorkerFactories) { this.workers = workers; }

  async supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "javascript" || !Object.hasOwn(this.workers, experiment.moduleId)) {
      return this.unsupported("This JavaScript adapter supports only its catalogued fixed workers.");
    }
    if (experiment.preference !== "automatic-local-first" && experiment.preference !== "local-only") {
      return this.unsupported("This JavaScript lab requires an explicit local-first or local-only preference.");
    }
    if (!this.validRequest(experiment.moduleId, experiment.request)) {
      if (experiment.moduleId === "transformer-microscope" && typeof experiment.request.prompt === "string"
        && transformerSequenceLength(experiment.request.prompt) > 8) {
        return this.unsupported("The prompt is over the teaching model's limit of 7 text tokens plus BOS. Shorten the prompt and run again.");
      }
      return this.unsupported("The request does not match the selected worker's bounded input schema.");
    }
    const readiness = resolveLabRouteReadiness("javascript", caps);
    if (readiness.status !== "ready") return { supported: false, ...readiness, engineId: this.id, commandValidation: "not-applicable" };
    if (!caps.worker) return {
      supported: false,
      status: "unavailable",
      reason: "This JavaScript lab route requires a dedicated browser worker.",
      engineId: this.id,
      commandValidation: "not-applicable",
    };
    return {
      supported: true,
      status: "ready",
      reason: experiment.moduleId === "inference-efficiency"
        ? "The bounded inference-efficiency worker is available; it returns exact analytic size and operation estimates, not device benchmarks."
        : experiment.moduleId === "transformer-microscope"
          ? "The fixed transformer worker reuses the hand-authored causal forward pass and LoRA kernels, returning bounded base/adapted tensors; the fixture is not trained or pretrained."
        : experiment.moduleId === "tokenizer-position"
          ? "The bounded tokenizer-position worker reuses deterministic byte-level BPE and returns at most 32 merge steps (64 compact before/after states) for local playback; no model or network is used."
        : experiment.moduleId === "generative-diffusion"
        ? "The bounded analytic diffusion worker is available; the run is a known-mixture simulation, not a trained model."
        : experiment.moduleId === "flow-matching"
          ? "The bounded flow-matching worker integrates the exact analytic velocity field for a declared Gaussian-mixture target; no network is trained."
        : experiment.moduleId === "vectors"
          ? "The bounded vector-geometry worker is available; results use the existing double-precision formulas."
        : experiment.moduleId === "matrices"
          ? "The bounded matrix-transform worker is available; results use the existing double-precision 2×2 formulas."
        : experiment.moduleId === "matrix-svd"
          ? "The bounded matrix-SVD worker is available; results use the existing double-precision 2×2 formulas with verified reconstruction."
        : experiment.moduleId === "info-theory"
          ? "The bounded information-theory worker is available; results use exact discrete entropy/KL formulas with infinite values reported honestly."
        : experiment.moduleId === "bayes"
          ? "The bounded Bayes worker is available; results use exact posterior formulas with expected frequency tables."
        : experiment.moduleId === "chain-rule"
          ? "The bounded chain-rule worker is available; results use exact local derivatives verified by finite differences."
        : experiment.moduleId === "discrete-probability"
          ? "The bounded binomial worker is available; results use exact recurrence probabilities with no sampling."
        : experiment.moduleId === "discrete-poisson"
          ? "The bounded Poisson worker is available; results use exact recurrence probabilities with no sampling."
        : experiment.moduleId === "continuous-distributions"
          ? "The bounded continuous-distribution worker is available; results use exact normal/exponential CDF formulas with no sampling."
        : experiment.moduleId === "derivatives"
          ? "The bounded derivatives worker is available; results use analytic polynomial derivatives verified by finite differences."
        : experiment.moduleId === "span-bases"
          ? "The bounded span worker is available; results use exact 2D linear-combination and determinant formulas."
        : experiment.moduleId === "sampling-statistics"
          ? "The bounded sampling worker runs 200 seeded experiments and compares them with exact sigma/sqrt(n) theory."
        : experiment.moduleId === "optimization"
          ? "The bounded optimization worker races GD, momentum and Adam on the exact quadratic objective with divergence detection."
        : experiment.moduleId === "multivariable-calculus"
          ? "The bounded multivariable worker computes exact partials, Hessian classification and stationary points with finite-difference checks."
        : experiment.moduleId === "mutual-information"
          ? "The bounded mutual-information worker computes exact discrete MI and conditional entropies with decomposition identity checks."
          : experiment.moduleId === "forecasting"
            ? "The bounded forecasting worker is available; it reuses the seeded chronological baselines and training-only robust detector."
            : experiment.moduleId === "reinforcement-learning"
              ? "The bounded gridworld worker is available; it reuses the validated seeded tabular RL implementation."
              : experiment.moduleId === "text-generation"
                ? "The bounded sampling worker runs the existing fixed-weight teaching transformer and seeded decoding implementation."
                : experiment.moduleId === "retrieval"
                  ? "The bounded retrieval worker reuses the existing deterministic chunking, BM25, labeled evaluation, fusion, and curated graph implementation."
                  : "The bounded vision worker reuses the existing convolution, pooling, segmentation, and connected-component kernels on its fixed synthetic image.",
      engineId: this.id,
      commandValidation: "worker-boundary",
    };
  }

  async estimate(experiment: ComputeExperiment): Promise<ComputeEstimate> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "javascript" || !Object.hasOwn(this.workers, labModule.id) || !labModule.capabilities) {
      throw new Error("A catalogued fixed JavaScript labModule is required for a local estimate.");
    }
    return {
      basis: "resourceLimits",
      status: "not-measured",
      wallClockMs: null,
      peakMemoryBytes: null,
      resourceLimits: labModule.capabilities.resourceLimits,
      kind: labModule.capabilities.computeEstimate.kind,
      explanation: labModule.id === "inference-efficiency"
        ? "These are closed-form architecture estimates computed in a local worker. They do not measure model latency, throughput, or device memory."
        : labModule.id === "transformer-microscope"
          ? "This route is bounded to a 120-character prompt, at most 8 tokens including BOS, 4D/2-head tensors, and LoRA rank 1–4. Prompt or adapter edits start a local worker run; head/query selection is presentation-only. Device time and memory are not measured."
        : labModule.id === "tokenizer-position"
          ? "This is the tokenizer lesson's declared 2,048-byte corpus, 512-byte input, and 32-merge bound. The 64 before/after states use compact frames of at most four bounded chunks each. Corpus, input, merge-count, position, or selection edits start a bounded worker run; playback selects stored frames locally. Device time and memory remain unmeasured."
        : labModule.id === "generative-diffusion"
        ? "This is the diffusion lab's declared sample, step, and seed bound; execution time and memory are not estimated for this device."
        : labModule.id === "flow-matching"
          ? "This is the flow-matching section's declared particle, step, and seed bound; execution time and memory are not estimated for this device."
        : labModule.id === "vectors"
          ? "This is the vector lesson's declared two-dimensional input bound; execution time and memory are not estimated for this device."
        : labModule.id === "matrices"
          ? "This is the matrix lesson's declared 2×2 entry and vector bounds; execution time and memory are not estimated for this device."
        : labModule.id === "matrix-svd"
          ? "This is the SVD lesson's declared 2×2 entry bound; execution time and memory are not estimated for this device."
        : labModule.id === "info-theory"
          ? "This is the information-theory lesson's declared four-outcome weight bounds; execution time and memory are not estimated for this device."
        : labModule.id === "bayes"
          ? "This is the Bayes lesson's declared probability bounds; execution time and memory are not estimated for this device."
        : labModule.id === "chain-rule"
          ? "This is the chain-rule lesson's declared scalar bounds; execution time and memory are not estimated for this device."
        : labModule.id === "discrete-probability"
          ? "This is the discrete-probability lesson's declared trial and probability bounds; execution time and memory are not estimated for this device."
        : labModule.id === "discrete-poisson"
          ? "This is the discrete-Poisson lesson's declared rate and threshold bounds; execution time and memory are not estimated for this device."
        : labModule.id === "continuous-distributions"
          ? "This is the continuous-distributions lesson's declared parameter and interval bounds; execution time and memory are not estimated for this device."
        : labModule.id === "derivatives"
          ? "This is the derivatives lesson's declared coefficient and point bounds; execution time and memory are not estimated for this device."
        : labModule.id === "span-bases"
          ? "This is the span lesson's declared vector and coefficient bounds; execution time and memory are not estimated for this device."
        : labModule.id === "sampling-statistics"
          ? "This is the sampling lesson's declared parameter bounds with 200 seeded replicates; execution time and memory are not estimated for this device."
        : labModule.id === "optimization"
          ? "This is the optimization lesson's declared curvature, start, learning-rate and step bounds; execution time and memory are not estimated for this device."
        : labModule.id === "multivariable-calculus"
          ? "This is the multivariable lesson's declared coefficient and point bounds; execution time and memory are not estimated for this device."
        : labModule.id === "mutual-information"
          ? "This is the mutual-information lesson's declared joint-weight bounds; execution time and memory are not estimated for this device."
          : labModule.id === "forecasting"
            ? "This is the forecasting module's declared series, seasonal-period, and training-fraction bound; execution time and memory are not estimated for this device."
            : labModule.id === "reinforcement-learning"
              ? "This is the gridworld module's declared state and interaction bound; execution time and memory are not estimated for this device."
              : labModule.id === "text-generation"
                ? "This is the sampling module's declared prompt, context, and token budget; execution time and memory are not estimated for this device."
              : labModule.id === "retrieval"
                ? "This is the retrieval lab's declared corpus and query bound; execution time and memory are not estimated for this device."
                : "This is the vision module's declared image pixel and threshold bound; execution time and memory are not estimated for this device.",
    };
  }

  async *execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent> {
    if (!isSafeIdentity(experiment)) throw new TypeError("Run and attempt IDs must be 1–96 safe ASCII characters.");
    if (this.activeRuns.has(experiment.runId)) throw new Error("This run ID already has an active JavaScript attempt.");
    if (signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    if (!Object.hasOwn(this.workers, experiment.moduleId) || !this.validRequest(experiment.moduleId, experiment.request)
      || !["automatic-local-first", "local-only"].includes(experiment.preference)) {
      throw new Error("The experiment is not eligible for a fixed JavaScript worker.");
    }

    const moduleId = experiment.moduleId as JavaScriptModuleId;
    const workerFactory = this.workers[moduleId];
    if (!workerFactory) throw new Error("No fixed worker factory is registered for this JavaScript lab.");
    const worker = workerFactory();
    nextJavaScriptRequestId = nextJavaScriptRequestId >= 2_147_483_647 ? 1 : nextJavaScriptRequestId + 1;
    const requestId = nextJavaScriptRequestId;
    const events: ExperimentEvent[] = [];
    let settled = false;
    let failure: unknown;
    let wake: (() => void) | undefined;
    let dispose: () => void = () => {};
    const notify = () => { const current = wake; wake = undefined; current?.(); };
    dispose = bindDedicatedWorkerEvents(worker, {
      source: "JavaScript Web Worker",
      runId: experiment.runId,
      attemptId: experiment.attemptId,
      requestId,
    }, (event) => {
      events.push(event);
      if (event.type === "result" || event.type === "error" || event.type === "canceled") settled = true;
      notify();
    }, (reason) => {
      failure = new Error(`The JavaScript worker ended without a valid event (${reason}).`);
      settled = true;
      notify();
    });
    const abort = () => {
      if (settled) return;
      failure = new DOMException("Local computation canceled", "AbortError");
      settled = true;
      dispose();
      notify();
    };
    this.activeRuns.set(experiment.runId, { worker, abort });
    signal.addEventListener("abort", abort, { once: true });
    try {
      const message = moduleId === "generative-diffusion"
        ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          options: experiment.request.options,
        }
        : moduleId === "vectors"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          vector_a: experiment.request.vectorA,
          vector_b: experiment.request.vectorB,
          }
        : moduleId === "matrices"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          matrix: experiment.request.matrix,
          vector: experiment.request.vector,
          }
        : moduleId === "matrix-svd"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          matrix: experiment.request.matrix,
          }
        : moduleId === "info-theory"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          p: experiment.request.p,
          q: experiment.request.q,
          }
        : moduleId === "bayes"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          prevalence: experiment.request.prevalence,
          sensitivity: experiment.request.sensitivity,
          specificity: experiment.request.specificity,
          }
        : moduleId === "chain-rule"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          x: experiment.request.x,
          w: experiment.request.w,
          b: experiment.request.b,
          target: experiment.request.target,
          lr: experiment.request.lr,
          activation: experiment.request.activation,
          }
        : moduleId === "discrete-probability"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          n: experiment.request.n,
          p: experiment.request.p,
          k: experiment.request.k,
          }
        : moduleId === "discrete-poisson"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          lambda: experiment.request.lambda,
          k: experiment.request.k,
          }
        : moduleId === "continuous-distributions"
          ? experiment.request.distribution === "exponential"
            ? {
            type: "run",
            request_id: requestId,
            run_id: experiment.runId,
            attempt_id: experiment.attemptId,
            distribution: "exponential",
            rate: experiment.request.rate,
            a: experiment.request.a,
            b: experiment.request.b,
            }
            : {
            type: "run",
            request_id: requestId,
            run_id: experiment.runId,
            attempt_id: experiment.attemptId,
            distribution: "normal",
            mean: experiment.request.mean,
            stdDev: experiment.request.stdDev,
            a: experiment.request.a,
            b: experiment.request.b,
            }
        : moduleId === "derivatives"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          a: experiment.request.a,
          b: experiment.request.b,
          c: experiment.request.c,
          d: experiment.request.d,
          x: experiment.request.x,
          }
        : moduleId === "span-bases"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          a: experiment.request.a,
          b: experiment.request.b,
          alpha: experiment.request.alpha,
          beta: experiment.request.beta,
          target: experiment.request.target,
          }
        : moduleId === "sampling-statistics"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          mean: experiment.request.mean,
          stdDev: experiment.request.stdDev,
          sampleSize: experiment.request.sampleSize,
          seed: experiment.request.seed,
          }
        : moduleId === "optimization"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          a: experiment.request.a,
          b: experiment.request.b,
          startX: experiment.request.startX,
          startY: experiment.request.startY,
          method: experiment.request.method,
          lr: experiment.request.lr,
          steps: experiment.request.steps,
          }
        : moduleId === "multivariable-calculus"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          a: experiment.request.a,
          b: experiment.request.b,
          c: experiment.request.c,
          d: experiment.request.d,
          e: experiment.request.e,
          x: experiment.request.x,
          y: experiment.request.y,
          thetaDeg: experiment.request.thetaDeg,
          }
        : moduleId === "mutual-information"
          ? {
          type: "run",
          request_id: requestId,
          run_id: experiment.runId,
          attempt_id: experiment.attemptId,
          joint: experiment.request.joint,
          }
          : {
            type: "run",
            request_id: requestId,
            run_id: experiment.runId,
            attempt_id: experiment.attemptId,
            ...experiment.request,
          };
      worker.postMessage(message);
    } catch (error) {
      failure = error;
      settled = true;
      dispose();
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
      dispose();
      worker.terminate();
    }
  }

  async cancel(runId: string): Promise<void> {
    this.activeRuns.get(runId)?.abort();
  }

  private validRequest(moduleId: string, request: Record<string, unknown>): boolean {
    if (typeof request !== "object" || request === null || Array.isArray(request)
      || Object.getPrototypeOf(request) !== Object.prototype) return false;
    const configSchemaVersion = moduleFor(moduleId)?.capabilities?.configSchemaVersion ?? 0;
    if (!validateLabConfig(moduleId, configSchemaVersion, request).valid) return false;
    if (moduleId === "inference-efficiency") {
      if (Object.keys(request).length !== 1 || !Object.hasOwn(request, "config")
        || !request.config || typeof request.config !== "object" || Array.isArray(request.config)) return false;
      try {
        validateEfficiencyConfig(request.config as EfficiencyConfig);
        return true;
      } catch {
        return false;
      }
    }
    if (moduleId === "generative-diffusion") {
      if (Object.keys(request).length !== 1 || !Object.hasOwn(request, "options")
        || typeof request.options !== "object" || request.options === null || Array.isArray(request.options)) return false;
      const options = request.options as Record<string, unknown>;
      if (Object.getPrototypeOf(options) !== Object.prototype || Object.keys(options).length !== 5
        || !["steps", "betaStart", "betaEnd", "sampleCount", "seed"].every((key) => Object.hasOwn(options, key))) return false;
      return Number.isInteger(options.steps) && (options.steps as number) >= 8 && (options.steps as number) <= 100
        && options.betaStart === 0.02
        && typeof options.betaEnd === "number" && Number.isFinite(options.betaEnd) && options.betaEnd >= 0.02 && options.betaEnd < 0.5
        && Number.isInteger(options.sampleCount) && (options.sampleCount as number) >= 64 && (options.sampleCount as number) <= 512
        && Number.isInteger(options.seed) && (options.seed as number) >= 0 && (options.seed as number) <= 2_147_483_647;
    }
    if (moduleId === "flow-matching") {
      if (Object.keys(request).length !== 1 || !Object.hasOwn(request, "options")) return false;
      const rawOptions = request.options;
      if (typeof rawOptions !== "object" || rawOptions === null || Array.isArray(rawOptions) || Object.getPrototypeOf(rawOptions) !== Object.prototype) return false;
      const options = rawOptions as Record<string, unknown>;
      if (Object.keys(options).length !== 5 || !["targetId", "particleCount", "steps", "method", "seed"].every((key) => Object.hasOwn(options, key))) return false;
      return (options.targetId === "two-blobs" || options.targetId === "shifted-blob")
        && Number.isInteger(options.particleCount) && (options.particleCount as number) >= 32 && (options.particleCount as number) <= 512
        && Number.isInteger(options.steps) && (options.steps as number) >= 8 && (options.steps as number) <= 64
        && (options.method === "euler" || options.method === "midpoint")
        && Number.isInteger(options.seed) && (options.seed as number) >= 0 && (options.seed as number) <= 9_999;
    }
    if (moduleId === "vectors") {
      if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "vectorA") || !Object.hasOwn(request, "vectorB")) return false;
      return [request.vectorA, request.vectorB].every((vector) => Array.isArray(vector) && Object.getPrototypeOf(vector) === Array.prototype
        && Object.keys(vector).length === 2 && Object.keys(vector).every((key, index) => key === String(index)) && vector.length === 2
        && vector.every((component) => typeof component === "number" && Number.isFinite(component) && Math.abs(component) <= 5));
    }
    if (moduleId === "mutual-information") {
      if (Object.keys(request).length !== 1 || !Object.hasOwn(request, "joint")) return false;
      const boundedRow = (value: unknown) => Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
          && Object.keys(value).length === 3 && Object.keys(value).every((key, index) => key === String(index)) && value.length === 3
          && value.every((weight) => typeof weight === "number" && Number.isFinite(weight) && weight >= 0 && weight <= 10);
      return Array.isArray(request.joint) && Object.getPrototypeOf(request.joint) === Array.prototype
        && Object.keys(request.joint).length === 3 && Object.keys(request.joint).every((key, index) => key === String(index))
        && request.joint.length === 3 && request.joint.every((row) => boundedRow(row))
        && request.joint.flat().some((weight: number) => weight > 0);
    }
    if (moduleId === "multivariable-calculus") {
      if (Object.keys(request).length !== 8
        || !["a", "b", "c", "d", "e", "x", "y", "thetaDeg"].every((key) => Object.hasOwn(request, key))) return false;
      const bounded = (value: unknown) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 3;
      return bounded(request.a) && bounded(request.b) && bounded(request.c) && bounded(request.d) && bounded(request.e)
        && bounded(request.x) && bounded(request.y)
        && typeof request.thetaDeg === "number" && Number.isFinite(request.thetaDeg) && request.thetaDeg >= 0 && request.thetaDeg <= 360;
    }
    if (moduleId === "optimization") {
      if (Object.keys(request).length !== 7
        || !["a", "b", "startX", "startY", "method", "lr", "steps"].every((key) => Object.hasOwn(request, key))) return false;
      const inRange = (value: unknown, min: number, max: number) => typeof value === "number" && Number.isFinite(value) && value >= min && value <= max;
      return inRange(request.a, 0.1, 10) && inRange(request.b, 0.1, 10)
        && inRange(request.startX, -3, 3) && inRange(request.startY, -3, 3)
        && inRange(request.lr, 0.001, 2)
        && (request.method === "gd" || request.method === "momentum" || request.method === "adam")
        && Number.isInteger(request.steps) && (request.steps as number) >= 1 && (request.steps as number) <= 200;
    }
    if (moduleId === "sampling-statistics") {
      if (Object.keys(request).length !== 4 || !["mean", "stdDev", "sampleSize", "seed"].every((key) => Object.hasOwn(request, key))) return false;
      return typeof request.mean === "number" && Number.isFinite(request.mean) && Math.abs(request.mean) <= 5
        && typeof request.stdDev === "number" && Number.isFinite(request.stdDev) && request.stdDev >= 0.1 && request.stdDev <= 5
        && Number.isInteger(request.sampleSize) && (request.sampleSize as number) >= 2 && (request.sampleSize as number) <= 200
        && Number.isInteger(request.seed) && (request.seed as number) >= 0 && (request.seed as number) <= 9_999;
    }
    if (moduleId === "span-bases") {
      if (Object.keys(request).length !== 5 || !["a", "b", "alpha", "beta", "target"].every((key) => Object.hasOwn(request, key))) return false;
      const boundedVector = (value: unknown) => Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
        && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index)) && value.length === 2
        && value.every((component) => typeof component === "number" && Number.isFinite(component) && Math.abs(component) <= 5);
      const boundedScalar = (value: unknown) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 3;
      return boundedVector(request.a) && boundedVector(request.b) && boundedVector(request.target)
        && boundedScalar(request.alpha) && boundedScalar(request.beta);
    }
    if (moduleId === "derivatives") {
      if (Object.keys(request).length !== 5 || !["a", "b", "c", "d", "x"].every((key) => Object.hasOwn(request, key))) return false;
      const bounded = (value: unknown) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 3;
      return bounded(request.a) && bounded(request.b) && bounded(request.c) && bounded(request.d) && bounded(request.x);
    }
    if (moduleId === "discrete-probability") {
      if (Object.keys(request).length !== 3 || !Object.hasOwn(request, "n") || !Object.hasOwn(request, "p") || !Object.hasOwn(request, "k")) return false;
      return Number.isInteger(request.n) && (request.n as number) >= 1 && (request.n as number) <= 30
        && typeof request.p === "number" && Number.isFinite(request.p) && request.p > 0 && request.p < 1
        && Number.isInteger(request.k) && (request.k as number) >= 0 && (request.k as number) <= (request.n as number);
    }
    if (moduleId === "discrete-poisson") {
      if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "lambda") || !Object.hasOwn(request, "k")) return false;
      return typeof request.lambda === "number" && Number.isFinite(request.lambda) && request.lambda > 0 && request.lambda <= 20
        && Number.isInteger(request.k) && (request.k as number) >= 0 && (request.k as number) <= 80;
    }
    if (moduleId === "continuous-distributions") {
      const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value);
      if (!finite(request.a) || !finite(request.b) || (request.a as number) > (request.b as number)) return false;
      if (request.distribution === "normal") {
        if (Object.keys(request).length !== 5 || !["mean", "stdDev", "a", "b"].every((key) => Object.hasOwn(request, key))) return false;
        return finite(request.mean) && Math.abs(request.mean as number) <= 5
          && finite(request.stdDev) && (request.stdDev as number) >= 0.1 && (request.stdDev as number) <= 5
          && Math.abs(request.a as number) <= 30 && Math.abs(request.b as number) <= 30;
      }
      if (request.distribution === "exponential") {
        if (Object.keys(request).length !== 4 || !["rate", "a", "b"].every((key) => Object.hasOwn(request, key))) return false;
        return finite(request.rate) && (request.rate as number) >= 0.05 && (request.rate as number) <= 5
          && (request.a as number) >= 0 && Math.abs(request.b as number) <= 30;
      }
      return false;
    }
    if (moduleId === "chain-rule") {
      if (Object.keys(request).length !== 6
        || !["x", "w", "b", "target", "lr", "activation"].every((key) => Object.hasOwn(request, key))) return false;
      const bounded = (value: unknown, bound: number) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= bound;
      return bounded(request.x, 5) && bounded(request.w, 5) && bounded(request.b, 5) && bounded(request.target, 5)
        && bounded(request.lr, 1) && (request.lr as number) >= 0
        && (request.activation === "identity" || request.activation === "sigmoid" || request.activation === "tanh" || request.activation === "relu");
    }
    if (moduleId === "bayes") {
      if (Object.keys(request).length !== 3 || !Object.hasOwn(request, "prevalence") || !Object.hasOwn(request, "sensitivity") || !Object.hasOwn(request, "specificity")) return false;
      const inRange = (value: unknown, lowerExclusive: boolean) => typeof value === "number" && Number.isFinite(value)
        && (lowerExclusive ? value > 0 && value < 1 : value >= 0 && value <= 1);
      return inRange(request.prevalence, true) && inRange(request.sensitivity, false) && inRange(request.specificity, false);
    }
    if (moduleId === "info-theory") {
      if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "p") || !Object.hasOwn(request, "q")) return false;
      const boundedWeights = (value: unknown) => Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
        && Object.keys(value).length === 4 && Object.keys(value).every((key, index) => key === String(index)) && value.length === 4
        && value.every((weight) => typeof weight === "number" && Number.isFinite(weight) && weight >= 0 && weight <= 10)
        && value.some((weight) => (weight as number) > 0);
      return boundedWeights(request.p) && boundedWeights(request.q);
    }
    if (moduleId === "matrix-svd") {
      if (Object.keys(request).length !== 1 || !Object.hasOwn(request, "matrix")) return false;
      const boundedPair = (value: unknown) => Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
        && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index)) && value.length === 2
        && value.every((component) => typeof component === "number" && Number.isFinite(component) && Math.abs(component) <= 3);
      return Array.isArray(request.matrix) && Object.getPrototypeOf(request.matrix) === Array.prototype
        && Object.keys(request.matrix).length === 2 && Object.keys(request.matrix).every((key, index) => key === String(index))
        && request.matrix.length === 2 && request.matrix.every((row) => boundedPair(row));
    }
    if (moduleId === "matrices") {
      if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "matrix") || !Object.hasOwn(request, "vector")) return false;
      const boundedPair = (value: unknown, bound: number) => Array.isArray(value) && Object.getPrototypeOf(value) === Array.prototype
        && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index)) && value.length === 2
        && value.every((component) => typeof component === "number" && Number.isFinite(component) && Math.abs(component) <= bound);
      return Array.isArray(request.matrix) && Object.getPrototypeOf(request.matrix) === Array.prototype
        && Object.keys(request.matrix).length === 2 && Object.keys(request.matrix).every((key, index) => key === String(index))
        && request.matrix.length === 2 && request.matrix.every((row) => boundedPair(row, 3))
        && boundedPair(request.vector, 5);
    }
    if (moduleId === "reinforcement-learning") return this.validGridworldRequest(request);
    if (moduleId === "forecasting") return this.validForecastRequest(request);
    if (moduleId === "text-generation") return this.validSamplingRequest(request);
    if (moduleId === "retrieval") return this.validRetrievalRequest(request);
    if (moduleId === "tokenizer-position") return Object.keys(request).length === 5
      && ["corpus", "input", "mergeCount", "position", "selectedTokenId"].every((key) => Object.hasOwn(request, key))
      && Object.keys(request).every((key) => ["corpus", "input", "mergeCount", "position", "selectedTokenId"].includes(key))
      && typeof request.corpus === "string" && new TextEncoder().encode(request.corpus).length <= 2_048
      && typeof request.input === "string" && new TextEncoder().encode(request.input).length <= 512
      && Number.isInteger(request.mergeCount) && (request.mergeCount as number) >= 0 && (request.mergeCount as number) <= 32
      && Number.isInteger(request.position) && (request.position as number) >= 0 && (request.position as number) <= 24
      && (request.selectedTokenId === null || (Number.isInteger(request.selectedTokenId)
        && (request.selectedTokenId as number) >= 0 && (request.selectedTokenId as number) <= 287));
    if (moduleId === "transformer-microscope") {
      if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "prompt") || !Object.hasOwn(request, "factors")
        || typeof request.prompt !== "string" || request.prompt.trim().length === 0 || request.prompt.length > 120
        || transformerSequenceLength(request.prompt) > 8
        || !request.factors || typeof request.factors !== "object" || Array.isArray(request.factors)) return false;
      const factors = request.factors as Record<string, unknown>;
      if (Object.getPrototypeOf(factors) !== Object.prototype || Object.keys(factors).length !== 3
        || !["A", "B", "alpha"].every((key) => Object.hasOwn(factors, key))
        || typeof factors.alpha !== "number" || !Number.isFinite(factors.alpha) || factors.alpha < 0 || factors.alpha > 8
        || !Array.isArray(factors.B) || factors.B.length < 1 || factors.B.length > 4 || !isDenseArray(factors.B, factors.B.length)
        || !isDenseArray(factors.A, 4)) return false;
      const rank = factors.B.length;
      return factors.A.every((row) => isDenseArray(row, rank)
        && row.every((value) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 4))
        && factors.B.every((row) => isDenseArray(row, 4)
          && row.every((value) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 4));
    }
    if (moduleId === "computer-vision") return Object.keys(request).length === 4
      && ["operation", "kernel", "stride", "threshold"].every((key) => Object.hasOwn(request, key))
      && Object.keys(request).every((key) => ["operation", "kernel", "stride", "threshold"].includes(key))
      && request.operation === "preview"
      && Object.hasOwn(request, "kernel") && ["edge-x", "edge-y", "blur", "identity"].includes(String(request.kernel))
      && Object.hasOwn(request, "stride") && (request.stride === 1 || request.stride === 2)
      && Object.hasOwn(request, "threshold") && Number.isInteger(request.threshold)
      && (request.threshold as number) >= 0 && (request.threshold as number) <= 255;
    return false;
  }

  private validRetrievalRequest(request: Record<string, unknown>): boolean {
    const keys = ["operation", "queryId", "customQuery", "chunkSize", "overlap", "topK", "topic", "k1", "b", "graphDepth"];
    const topics = ["all", "chunking", "ranking", "evaluation", "context", "filtering"];
    return Object.keys(request).length === keys.length && keys.every((key) => Object.hasOwn(request, key))
      && Object.keys(request).every((key) => keys.includes(key))
      && request.operation === "retrieve"
      && ["overlap", "bm25", "metrics", "split-evidence", "custom"].includes(String(request.queryId))
      && typeof request.customQuery === "string" && request.customQuery.length <= 240
      && Number.isInteger(request.chunkSize) && (request.chunkSize as number) >= 240 && (request.chunkSize as number) <= 760
      && Number.isInteger(request.overlap) && (request.overlap as number) >= 0 && (request.overlap as number) <= 180 && (request.overlap as number) < (request.chunkSize as number)
      && Number.isInteger(request.topK) && (request.topK as number) >= 1 && (request.topK as number) <= 5
      && typeof request.topic === "string" && topics.includes(request.topic)
      && typeof request.k1 === "number" && Number.isFinite(request.k1) && request.k1 >= 0.2 && request.k1 <= 3
      && typeof request.b === "number" && Number.isFinite(request.b) && request.b >= 0 && request.b <= 1
      && Number.isInteger(request.graphDepth) && (request.graphDepth as number) >= 1 && (request.graphDepth as number) <= 3;
  }

  private validSamplingRequest(request: Record<string, unknown>): boolean {
    if (Object.keys(request).length !== 2 || !Object.hasOwn(request, "prompt") || !Object.hasOwn(request, "options")
      || typeof request.prompt !== "string" || request.prompt.trim().length === 0 || request.prompt.length > 120
      || typeof request.options !== "object" || request.options === null || Array.isArray(request.options)) return false;
    const options = request.options as Record<string, unknown>;
    if (Object.getPrototypeOf(options) !== Object.prototype || Object.keys(options).length !== 7
      || !["mode", "seed", "temperature", "topK", "topP", "repetitionPenalty", "maxNewTokens"].every((key) => Object.hasOwn(options, key))) return false;
    return (options.mode === "greedy" || options.mode === "sample")
      && Number.isInteger(options.seed) && (options.seed as number) >= 0 && (options.seed as number) <= 2_147_483_647
      && typeof options.temperature === "number" && Number.isFinite(options.temperature) && options.temperature >= 0.1 && options.temperature <= 2
      && (options.topK === null || (Number.isInteger(options.topK) && (options.topK as number) >= 1 && (options.topK as number) <= 6))
      && typeof options.topP === "number" && Number.isFinite(options.topP) && options.topP >= 0.05 && options.topP <= 1
      && typeof options.repetitionPenalty === "number" && Number.isFinite(options.repetitionPenalty) && options.repetitionPenalty >= 1 && options.repetitionPenalty <= 4
      && Number.isInteger(options.maxNewTokens) && (options.maxNewTokens as number) >= 1 && (options.maxNewTokens as number) <= 6;
  }

  private validGridworldRequest(request: Record<string, unknown>): boolean {
    if ((request.operation !== "train" && request.operation !== "compare")
      || !Object.hasOwn(request, "config") || !Object.hasOwn(request, "options")
      || typeof request.config !== "object" || request.config === null || Array.isArray(request.config)
      || typeof request.options !== "object" || request.options === null || Array.isArray(request.options)) return false;
    const config = request.config as Record<string, unknown>;
    const configKeys = ["width", "height", "start", "goal", "obstacles", "slipProbability", "stepReward", "goalReward", "discount"];
    if (Object.getPrototypeOf(config) !== Object.prototype || Object.keys(config).length !== configKeys.length
      || configKeys.some((key) => !Object.hasOwn(config, key))) return false;
    try { validateGrid(config as unknown as GridConfig); } catch { return false; }
    const options = request.options as Record<string, unknown>;
    const common = ["interactionBudget", "alpha", "epsilon", "maxEpisodeSteps"];
    if (!Number.isInteger(options.interactionBudget) || (options.interactionBudget as number) < 0 || (options.interactionBudget as number) > 5_000
      || typeof options.alpha !== "number" || !Number.isFinite(options.alpha) || options.alpha < 0.01 || options.alpha > 1
      || typeof options.epsilon !== "number" || !Number.isFinite(options.epsilon) || options.epsilon < 0 || options.epsilon > 1
      || !Number.isInteger(options.maxEpisodeSteps) || (options.maxEpisodeSteps as number) < 1 || (options.maxEpisodeSteps as number) > 100) return false;
    if (request.operation === "train") {
      return Object.keys(request).length === 4 && Object.keys(options).length === common.length + 1
        && common.every((key) => Object.hasOwn(options, key)) && Object.hasOwn(options, "seed")
        && (request.algorithm === "q-learning" || request.algorithm === "sarsa")
        && Number.isInteger(options.seed) && (options.seed as number) >= 0 && (options.seed as number) <= 2_147_483_647;
    }
    return Object.keys(request).length === 3 && Object.keys(options).length === common.length + 2
      && common.every((key) => Object.hasOwn(options, key)) && Object.hasOwn(options, "seeds") && Object.hasOwn(options, "evaluationEpisodes")
      && Array.isArray(options.seeds) && options.seeds.length === 4
      && options.seeds.every((seed) => Number.isInteger(seed) && seed >= 0 && seed <= 2_147_483_647)
      && new Set(options.seeds).size === 4 && Number.isInteger(options.evaluationEpisodes)
      && (options.evaluationEpisodes as number) >= 1 && (options.evaluationEpisodes as number) <= 100;
  }

  private validForecastRequest(request: Record<string, unknown>): boolean {
    if (!Object.hasOwn(request, "operation") || (request.operation !== "forecast" && request.operation !== "anomaly")
      || !Object.hasOwn(request, "config") || typeof request.config !== "object" || request.config === null || Array.isArray(request.config)) return false;
    const config = request.config as Record<string, unknown>;
    const configKeys = ["length", "period", "trainingFraction", "seed", "level", "trendPerStep", "seasonalAmplitude", "noiseStd"];
    if (Object.getPrototypeOf(config) !== Object.prototype || Object.keys(config).length !== configKeys.length
      || configKeys.some((key) => !Object.hasOwn(config, key))) return false;
    if (!Number.isInteger(config.length) || (config.length as number) < 48 || (config.length as number) > 240
      || !Number.isInteger(config.period) || (config.period as number) < 2 || (config.period as number) > 24
      || typeof config.trainingFraction !== "number" || !Number.isFinite(config.trainingFraction) || config.trainingFraction < 0.6 || config.trainingFraction > 0.85
      || !Number.isInteger(config.seed) || (config.seed as number) < 0 || (config.seed as number) > 2_147_483_647
      || typeof config.level !== "number" || !Number.isFinite(config.level) || Math.abs(config.level) > 1000
      || typeof config.trendPerStep !== "number" || !Number.isFinite(config.trendPerStep) || Math.abs(config.trendPerStep) > 20
      || typeof config.seasonalAmplitude !== "number" || !Number.isFinite(config.seasonalAmplitude) || config.seasonalAmplitude < 0 || config.seasonalAmplitude > 100
      || typeof config.noiseStd !== "number" || !Number.isFinite(config.noiseStd) || config.noiseStd < 0 || config.noiseStd > 50) return false;
    const trainSize = Math.floor((config.length as number) * config.trainingFraction);
    if (trainSize < 2 * (config.period as number) || trainSize >= (config.length as number)) return false;
    if (request.operation === "forecast") return Object.keys(request).length === 2;
    if (Object.keys(request).length !== 5 || !Object.hasOwn(request, "series")
      || !Object.hasOwn(request, "threshold") || !Object.hasOwn(request, "impulseMagnitude")) return false;
    const series = request.series;
    return Array.isArray(series) && Object.getPrototypeOf(series) === Array.prototype
      && Object.keys(series).length === config.length && Object.keys(series).every((key, index) => key === String(index)) && series.length === config.length
      && series.every((value) => typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= 10_000)
      && typeof request.threshold === "number" && Number.isFinite(request.threshold) && request.threshold >= 1 && request.threshold <= 10
      && typeof request.impulseMagnitude === "number" && Number.isFinite(request.impulseMagnitude) && request.impulseMagnitude >= 1 && request.impulseMagnitude <= 1_000;
  }

  private unsupported(reason: string): SupportResult {
    return { supported: false, status: "unsupported", reason, engineId: this.id, commandValidation: "not-applicable" };
  }
}

export type DedicatedWorkerFactory = () => Worker;
let nextTensorFlowRequestId = 0;

/** Adapter for a fixed, same-origin TensorFlow.js worker (never arbitrary code). */
export class TensorFlowEngine implements ComputeEngine {
  readonly id = "TensorFlowEngine";
  private readonly activeRuns = new Map<string, { worker: Worker; requestId: number; attemptId: string }>();
  private readonly createWorker: DedicatedWorkerFactory;

  constructor(createWorker: DedicatedWorkerFactory) { this.createWorker = createWorker; }

  async probeRuntime(signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) throw new DOMException("TensorFlow.js runtime probe canceled", "AbortError");
    const worker = this.createWorker();
    const probeId = `tensorflow-probe-${Date.now().toString(36)}`;
    try {
      await new Promise<void>((resolve, reject) => {
        const timer = globalThis.setTimeout(() => reject(new Error("TensorFlow.js CPU startup probe timed out.")), 45_000);
        const abort = () => finish(new DOMException("TensorFlow.js runtime probe canceled", "AbortError"));
        const finish = (error?: Error) => {
          globalThis.clearTimeout(timer);
          signal?.removeEventListener("abort", abort);
          worker.onmessage = null;
          worker.onerror = null;
          error ? reject(error) : resolve();
        };
        signal?.addEventListener("abort", abort, { once: true });
        if (signal?.aborted) {
          abort();
          return;
        }
        worker.onmessage = (event: MessageEvent<unknown>) => {
          const data = event.data as Record<string, unknown> | null;
          if (!data || data.probe_id !== probeId) return;
          if (data.type === "runtime-probe-result" && Object.keys(data).length === 5
            && ["type", "probe_id", "backend", "version", "checksum"].every((key) => Object.hasOwn(data, key))
            && data.backend === "cpu" && data.version === "4.22.0" && data.checksum === 14) finish();
          else if (data.type === "runtime-probe-error" && Object.keys(data).length === 3
            && ["type", "probe_id", "message"].every((key) => Object.hasOwn(data, key))
            && typeof data.message === "string" && data.message.length > 0 && data.message.length <= 512) finish(new Error(data.message));
          else finish(new Error("TensorFlow.js CPU startup probe returned an invalid response."));
        };
        worker.onerror = () => finish(new Error("TensorFlow.js CPU startup worker failed."));
        worker.postMessage({ type: "probe-runtime", probe_id: probeId });
      });
    } finally {
      worker.terminate();
    }
  }

  async supports(experiment: ComputeExperiment, caps: DeviceCapabilities): Promise<SupportResult> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "tensorflow-worker") return this.unsupported("The experiment is not a catalogued TensorFlow.js worker module.");
    if (experiment.preference !== "automatic-local-first" && experiment.preference !== "local-only") {
      return this.unsupported("TensorFlow.js runs only under an explicit local-first or local-only preference.");
    }
    const configSchemaVersion = labModule.capabilities?.configSchemaVersion ?? 0;
    if (!validateLabConfig(experiment.moduleId, configSchemaVersion, experiment.request).valid) {
      return this.unsupported("The TensorFlow worker accepts only its bounded training configuration.");
    }
    const readiness = resolveLabRouteReadiness("tensorflow-worker", caps);
    return {
      supported: readiness.status === "ready",
      status: readiness.status,
      reason: readiness.status === "ready"
        ? `${readiness.reason} The worker validates training bounds and runs only on the TensorFlow.js CPU backend.`
        : readiness.reason,
      engineId: this.id,
      commandValidation: "worker-boundary",
    };
  }

  async estimate(experiment: ComputeExperiment): Promise<ComputeEstimate> {
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "tensorflow-worker" || !labModule.capabilities) {
      throw new Error("A catalogued TensorFlow.js module is required for a local compute estimate.");
    }
    const declared = labModule.capabilities.computeEstimate;
    return {
      kind: declared.kind,
      basis: declared.basis,
      status: "not-measured",
      wallClockMs: null,
      peakMemoryBytes: null,
      resourceLimits: labModule.capabilities.resourceLimits,
      explanation: "This reports the lab's declared input bounds. Training time and peak memory are not estimated for this device.",
    };
  }

  async *execute(experiment: ComputeExperiment, signal: AbortSignal): AsyncIterable<ExperimentEvent> {
    if (!isSafeIdentity(experiment)) throw new TypeError("Run and attempt IDs must be 1–96 safe ASCII characters.");
    if (this.activeRuns.has(experiment.runId)) throw new Error("This run ID already has an active TensorFlow.js attempt.");
    if (signal.aborted) throw new DOMException("Local computation canceled", "AbortError");
    const labModule = moduleFor(experiment.moduleId);
    if (!labModule || labModule.compute !== "tensorflow-worker"
      || !validateLabConfig(experiment.moduleId, labModule.capabilities?.configSchemaVersion ?? 0, experiment.request).valid
      || !["automatic-local-first", "local-only"].includes(experiment.preference)) {
      throw new Error("The experiment is not eligible for the fixed TensorFlow.js worker.");
    }

    const worker = this.createWorker();
    const requestId = nextTensorFlowRequestId = nextTensorFlowRequestId >= 2_147_483_647 ? 1 : nextTensorFlowRequestId + 1;
    const queue: ExperimentEvent[] = [];
    let settled = false;
    let failure: unknown;
    let wake: (() => void) | undefined;
    const notify = () => { const current = wake; wake = undefined; current?.(); };
    const dispose = bindDedicatedWorkerEvents(worker, {
      source: "TensorFlow.js Web Worker", runId: experiment.runId, attemptId: experiment.attemptId, requestId,
    }, (event) => {
      queue.push(event);
      if (event.type === "result" || event.type === "error" || event.type === "canceled") settled = true;
      notify();
    }, (reason) => {
      failure = new Error(`TensorFlow.js worker ended without a valid event (${reason}).`);
      settled = true;
      notify();
    });
    this.activeRuns.set(experiment.runId, { worker, requestId, attemptId: experiment.attemptId });
    const abort = () => worker.postMessage({ type: "cancel", run_id: experiment.runId, attempt_id: experiment.attemptId, request_id: requestId });
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) {
      signal.removeEventListener("abort", abort);
      this.activeRuns.delete(experiment.runId);
      dispose();
      throw new DOMException("Local computation canceled", "AbortError");
    }
    worker.postMessage({ type: "train", run_id: experiment.runId, attempt_id: experiment.attemptId, request_id: requestId, config: experiment.request.config });

    try {
      while (true) {
        const event = queue.shift();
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
      dispose();
    }
  }

  async cancel(runId: string): Promise<void> {
    const active = this.activeRuns.get(runId);
    if (active) active.worker.postMessage({ type: "cancel", run_id: runId, attempt_id: active.attemptId, request_id: active.requestId });
  }

  private unsupported(reason: string): SupportResult {
    return { supported: false, status: "unsupported", reason, engineId: this.id, commandValidation: "not-applicable" };
  }
}
