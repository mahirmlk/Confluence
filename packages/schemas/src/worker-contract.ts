export const EXPERIMENT_EVENT_SCHEMA_VERSION = 1;
export const LOCAL_COMPUTE_PROTOCOL_VERSION = 3;

export interface LocalRuntimeProvenance {
  engine: "Pyodide Web Worker";
  pyodide_version: string;
  python_version: string;
  scikit_learn_version: string;
  scikit_image_version: string | null;
  numpy_version: string;
  seed: number;
  ml_core_sha256: string;
  /** Wall time from worker queue admission through result serialization, including cold runtime/package loading. */
  worker_elapsed_ms?: number;
  /** True when this exact deterministic output was reused from the current tab's bounded result cache. */
  cache_hit?: boolean;
}

export interface JavaScriptRuntimeProvenance extends Record<string, unknown> {
  engine: "JavaScript Web Worker";
  algorithm: string;
  /** Present only when this operation actually uses a reproducible seed. */
  seed?: number;
  worker_elapsed_ms?: number;
}

export interface TensorFlowRuntimeProvenance {
  engine: "TensorFlow.js";
  mode: "live-local";
  version: "4.22.0";
  backend: "cpu";
  started_at: string;
  seed: number;
  worker_elapsed_ms?: number;
}

export interface ReplayRuntimeProvenance {
  engine: "ReplayEngine";
  source_engine: "Pyodide Web Worker";
  source_run_id: string;
  replayed_at: string;
  source_provenance: LocalRuntimeProvenance;
}

export type ExperimentEventSource = "Pyodide Web Worker" | "JavaScript Web Worker" | "TensorFlow.js Web Worker" | "ReplayEngine";

interface ExperimentEventBase<Source extends ExperimentEventSource> {
  schema_version: typeof EXPERIMENT_EVENT_SCHEMA_VERSION;
  protocol_version: typeof LOCAL_COMPUTE_PROTOCOL_VERSION;
  run_id: string;
  attempt_id: string;
  request_id: number;
  sequence: number;
  timestamp: string;
  source: Source;
}

type ExperimentEventFamily<Source extends ExperimentEventSource, Provenance> =
  | (ExperimentEventBase<Source> & { type: "queued"; message: string })
  | (ExperimentEventBase<Source> & { type: "started" })
  | (ExperimentEventBase<Source> & { type: "progress"; message: string })
  | (ExperimentEventBase<Source> & { type: "checkpoint"; checkpoint_kind: "dataset" | "epoch"; payload: Record<string, unknown> })
  | (ExperimentEventBase<Source> & { type: "result"; result: Record<string, unknown>; provenance: Provenance })
  | (ExperimentEventBase<Source> & { type: "error"; message: string })
  | (ExperimentEventBase<Source> & { type: "cancel_requested" })
  | (ExperimentEventBase<Source> & { type: "canceled" });

export type PyodideExperimentEvent = ExperimentEventFamily<"Pyodide Web Worker", LocalRuntimeProvenance>;
export type JavaScriptExperimentEvent = ExperimentEventFamily<"JavaScript Web Worker", JavaScriptRuntimeProvenance>;
export type TensorFlowExperimentEvent = ExperimentEventFamily<"TensorFlow.js Web Worker", TensorFlowRuntimeProvenance>;
export type ReplayExperimentEvent = ExperimentEventBase<"ReplayEngine"> & {
  type: "result";
  result: Record<string, unknown>;
  provenance: ReplayRuntimeProvenance;
};
export type ExperimentEvent = PyodideExperimentEvent | JavaScriptExperimentEvent | TensorFlowExperimentEvent | ReplayExperimentEvent;

/** Backwards-compatible name for the current Pyodide adapter. */
export type LocalWorkerEvent = PyodideExperimentEvent;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const isBoundedText = (value: unknown, maxLength: number): value is string =>
  typeof value === "string" && value.length > 0 && value.length <= maxLength;

const MAX_RESULT_NODES = 150_000;
const MAX_RESULT_DEPTH = 16;
const MAX_RESULT_TEXT = 4096;
const MAX_RESULT_TEXT_TOTAL = 1_500_000;

function isBoundedResult(value: unknown): value is Record<string, unknown> {
  if (!isRecord(value) || Object.keys(value).length === 0) return false;
  const stack: Array<{ value: unknown; depth: number }> = [{ value, depth: 0 }];
  let nodeCount = 0;
  let textCount = 0;
  while (stack.length > 0) {
    const current = stack.pop()!;
    nodeCount += 1;
    if (nodeCount > MAX_RESULT_NODES || current.depth > MAX_RESULT_DEPTH) return false;
    if (current.value instanceof Float32Array || current.value instanceof Float64Array) {
      if (current.value.length > MAX_RESULT_NODES - nodeCount) return false;
      for (const entry of current.value) if (!Number.isFinite(entry)) return false;
      continue;
    }
    if (current.value === null || typeof current.value === "boolean") continue;
    if (typeof current.value === "bigint") {
      const decimalLength = current.value.toString(10).length;
      textCount += decimalLength;
      if (decimalLength > MAX_RESULT_TEXT || textCount > MAX_RESULT_TEXT_TOTAL) return false;
      continue;
    }
    if (typeof current.value === "number") {
      if (!Number.isFinite(current.value)) return false;
      continue;
    }
    if (typeof current.value === "string") {
      textCount += current.value.length;
      if (current.value.length > MAX_RESULT_TEXT || textCount > MAX_RESULT_TEXT_TOTAL) return false;
      continue;
    }
    if (Array.isArray(current.value)) {
      if (current.value.length > MAX_RESULT_NODES - nodeCount) return false;
      for (const entry of current.value) stack.push({ value: entry, depth: current.depth + 1 });
      continue;
    }
    if (!isRecord(current.value)) return false;
    const entries = Object.entries(current.value);
    if (entries.length > 256 || entries.some(([key]) => key.length > 256)) return false;
    for (const [key, entry] of entries) {
      stack.push({ value: key, depth: current.depth + 1 });
      stack.push({ value: entry, depth: current.depth + 1 });
    }
  }
  return true;
}

function parsePyodideProvenance(value: unknown): LocalRuntimeProvenance | null {
  if (!isRecord(value)) return null;
  const allowedKeys = new Set([
    "engine", "pyodide_version", "python_version", "scikit_learn_version", "scikit_image_version",
    "numpy_version", "seed", "ml_core_sha256", "worker_elapsed_ms", "cache_hit",
  ]);
  if (Object.keys(value).some((key) => !allowedKeys.has(key))) return null;
  const versions = [value.pyodide_version, value.python_version, value.scikit_learn_version, value.numpy_version];
  if (value.engine !== "Pyodide Web Worker" || versions.some((version) => !isBoundedText(version, 512))) return null;
  if (value.scikit_image_version !== null && !isBoundedText(value.scikit_image_version, 512)) return null;
  if (!Number.isInteger(value.seed) || (value.seed as number) < 0 || (value.seed as number) > 2147483647) return null;
  if (typeof value.ml_core_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.ml_core_sha256)) return null;
  if (value.worker_elapsed_ms !== undefined
    && (!Number.isInteger(value.worker_elapsed_ms) || (value.worker_elapsed_ms as number) < 0 || (value.worker_elapsed_ms as number) > 86_400_000)) return null;
  if (value.cache_hit !== undefined && typeof value.cache_hit !== "boolean") return null;
  return value as unknown as LocalRuntimeProvenance;
}

function parseJavaScriptProvenance(value: unknown): JavaScriptRuntimeProvenance | null {
  if (!isRecord(value) || value.engine !== "JavaScript Web Worker" || !isBoundedText(value.algorithm, 128)) return null;
  if (Object.keys(value).some((key) => !["engine", "algorithm", "seed", "worker_elapsed_ms"].includes(key))) return null;
  if (value.seed !== undefined && (!Number.isInteger(value.seed) || (value.seed as number) < 0 || (value.seed as number) > 2147483647)) return null;
  if (value.worker_elapsed_ms !== undefined
    && (!Number.isInteger(value.worker_elapsed_ms) || (value.worker_elapsed_ms as number) < 0 || (value.worker_elapsed_ms as number) > 86_400_000)) return null;
  return value as unknown as JavaScriptRuntimeProvenance;
}

function parseTensorFlowProvenance(value: unknown): TensorFlowRuntimeProvenance | null {
  if (!isRecord(value) || Object.keys(value).some((key) => !["engine", "mode", "version", "backend", "started_at", "seed", "worker_elapsed_ms"].includes(key))) return null;
  if (value.engine !== "TensorFlow.js" || value.mode !== "live-local" || value.version !== "4.22.0" || value.backend !== "cpu") return null;
  if (typeof value.started_at !== "string" || value.started_at.length > 40
    || !Number.isFinite(Date.parse(value.started_at)) || new Date(value.started_at).toISOString() !== value.started_at) return null;
  if (!Number.isInteger(value.seed) || (value.seed as number) < 0 || (value.seed as number) > 0xffffffff) return null;
  if (value.worker_elapsed_ms !== undefined
    && (!Number.isInteger(value.worker_elapsed_ms) || (value.worker_elapsed_ms as number) < 0 || (value.worker_elapsed_ms as number) > 86_400_000)) return null;
  return value as unknown as TensorFlowRuntimeProvenance;
}

function parseReplayProvenance(value: unknown): ReplayRuntimeProvenance | null {
  if (!isRecord(value) || Object.keys(value).some((key) => !["engine", "source_engine", "source_run_id", "replayed_at", "source_provenance"].includes(key))) return null;
  if (value.engine !== "ReplayEngine" || value.source_engine !== "Pyodide Web Worker") return null;
  if (typeof value.source_run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.source_run_id)) return null;
  if (typeof value.replayed_at !== "string" || value.replayed_at.length > 40
    || !Number.isFinite(Date.parse(value.replayed_at)) || new Date(value.replayed_at).toISOString() !== value.replayed_at) return null;
  const sourceProvenance = parsePyodideProvenance(value.source_provenance);
  if (!sourceProvenance || sourceProvenance.cache_hit === true) return null;
  return value as unknown as ReplayRuntimeProvenance;
}

/** Validate the structured-clone boundary before trusting a worker event. */
export function parseExperimentEvent(value: unknown): ExperimentEvent | null {
  if (!isRecord(value)
    || value.schema_version !== EXPERIMENT_EVENT_SCHEMA_VERSION
    || value.protocol_version !== LOCAL_COMPUTE_PROTOCOL_VERSION
    || !Number.isInteger(value.request_id) || (value.request_id as number) < 1 || (value.request_id as number) > 2147483647
    || !Number.isInteger(value.sequence) || (value.sequence as number) < 1 || (value.sequence as number) > 2147483647
    || (value.source !== "Pyodide Web Worker" && value.source !== "JavaScript Web Worker" && value.source !== "TensorFlow.js Web Worker" && value.source !== "ReplayEngine")
    || typeof value.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.run_id)
    || typeof value.attempt_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(value.attempt_id)
    || typeof value.timestamp !== "string" || value.timestamp.length > 40
    || !Number.isFinite(Date.parse(value.timestamp)) || new Date(value.timestamp).toISOString() !== value.timestamp) return null;

  const envelope = {
    schema_version: EXPERIMENT_EVENT_SCHEMA_VERSION,
    protocol_version: LOCAL_COMPUTE_PROTOCOL_VERSION,
    run_id: value.run_id,
    attempt_id: value.attempt_id,
    request_id: value.request_id as number,
    sequence: value.sequence as number,
    timestamp: value.timestamp,
    source: value.source as ExperimentEventSource,
  };
  const event = (fields: Record<string, unknown>) => ({ ...envelope, ...fields }) as unknown as ExperimentEvent;
  if (value.source === "ReplayEngine" && value.type !== "result") return null;
  if (value.type === "queued" && isBoundedText(value.message, 512)) {
    if (Object.keys(value).some((key) => !["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source", "type", "message"].includes(key))) return null;
    return event({ type: "queued", message: value.message });
  }
  if (value.type === "started") {
    if (Object.keys(value).length !== 9) return null;
    return event({ type: "started" });
  }
  if (value.type === "progress" && isBoundedText(value.message, 512)) {
    if (Object.keys(value).some((key) => !["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source", "type", "message"].includes(key))) return null;
    return event({ type: "progress", message: value.message });
  }
  if (value.type === "checkpoint" && (value.checkpoint_kind === "dataset" || value.checkpoint_kind === "epoch") && isBoundedResult(value.payload)) {
    if (Object.keys(value).some((key) => !["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source", "type", "checkpoint_kind", "payload"].includes(key))) return null;
    if (value.source === "TensorFlow.js Web Worker") return { ...envelope, source: value.source, type: "checkpoint", checkpoint_kind: value.checkpoint_kind, payload: value.payload } as unknown as ExperimentEvent;
    return null;
  }
  if (value.type === "error" && isBoundedText(value.message, 4096)) {
    if (Object.keys(value).some((key) => !["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source", "type", "message"].includes(key))) return null;
    return event({ type: "error", message: value.message });
  }
  if (value.type === "cancel_requested" || value.type === "canceled") {
    if (Object.keys(value).length !== 9) return null;
    return event({ type: value.type });
  }
  if (value.type === "result" && isBoundedResult(value.result)) {
    if (Object.keys(value).some((key) => !["schema_version", "protocol_version", "run_id", "attempt_id", "request_id", "sequence", "timestamp", "source", "type", "result", "provenance"].includes(key))) return null;
    if (value.source === "Pyodide Web Worker") {
      const provenance = parsePyodideProvenance(value.provenance);
      if (provenance) return { ...envelope, source: value.source, type: "result", result: value.result, provenance } as unknown as ExperimentEvent;
    } else if (value.source === "ReplayEngine") {
      const provenance = parseReplayProvenance(value.provenance);
      if (provenance && value.result.cache_hit === true) return { ...envelope, source: value.source, type: "result", result: value.result, provenance } as unknown as ExperimentEvent;
    } else {
      const provenance = value.source === "JavaScript Web Worker"
        ? parseJavaScriptProvenance(value.provenance)
        : parseTensorFlowProvenance(value.provenance);
      if (provenance) return { ...envelope, source: value.source, type: "result", result: value.result, provenance } as unknown as ExperimentEvent;
    }
  }
  return null;
}

export function parseLocalWorkerEvent(value: unknown): LocalWorkerEvent | null {
  const event = parseExperimentEvent(value);
  return event?.source === "Pyodide Web Worker" ? event : null;
}

export function isValidExperimentEventTransition(
  previous: ExperimentEvent["type"] | null,
  next: ExperimentEvent["type"],
  source?: ExperimentEventSource,
): boolean {
  if (previous === null) return next === "queued" || next === "error" || (next === "result" && source === "ReplayEngine");
  if (previous === "queued") return next === "started" || next === "cancel_requested" || next === "error";
  if (previous === "started" || previous === "progress" || previous === "checkpoint") return next === "progress" || next === "checkpoint" || next === "result" || next === "error" || next === "cancel_requested";
  if (previous === "cancel_requested") return next === "canceled" || next === "error";
  return false;
}
