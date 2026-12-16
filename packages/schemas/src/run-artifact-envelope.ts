export const RUN_ARTIFACT_ENVELOPE_VERSION = 1;
// Leave room for the versioned envelope itself under the guest file import cap.
export const RUN_ARTIFACT_PAYLOAD_BYTES_LIMIT = 4 * 1024 * 1024 - 4096;

export type RunArtifactExecutionMode = "live-local" | "deterministic-simulation" | "recorded-replay" | "concept-illustration";

export interface RunArtifactEnvelope {
  schema_version: typeof RUN_ARTIFACT_ENVELOPE_VERSION;
  artifact_type: "confluence.experiment-run";
  run_id: string;
  module_id: string;
  execution_mode: RunArtifactExecutionMode;
  created_at: string;
  engine_id: string;
  provenance: Record<string, unknown>;
  config_field: "config" | "configuration";
  config_sha256: string;
  payload_format: "application/json";
  payload_bytes: number;
  payload_sha256: string;
  payload: Record<string, unknown>;
}

const EXECUTION_MODES = new Set<RunArtifactExecutionMode>([
  "live-local", "deterministic-simulation", "recorded-replay", "concept-illustration",
]);
const ENVELOPE_KEYS = new Set([
  "schema_version", "artifact_type", "run_id", "module_id", "execution_mode", "created_at", "engine_id",
  "provenance", "config_field", "config_sha256", "payload_format", "payload_bytes", "payload_sha256", "payload",
]);
const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);

function payloadText(payload: unknown): string {
  if (!isRecord(payload)) throw new Error("A run artifact payload must be a JSON object.");
  const stack: Array<{ value: unknown; depth: number }> = [{ value: payload, depth: 0 }];
  let nodes = 0;
  let textChars = 0;
  while (stack.length > 0) {
    const current = stack.pop()!;
    nodes += 1;
    if (nodes > 150_000 || current.depth > 16) throw new Error("The run artifact payload exceeds its structural limits.");
    if (current.value === null || typeof current.value === "boolean") continue;
    if (typeof current.value === "number") {
      if (!Number.isFinite(current.value)) throw new Error("The run artifact payload must contain only finite numeric values.");
      continue;
    }
    if (typeof current.value === "string") {
      textChars += current.value.length;
      if (current.value.length > 4096 || textChars > 1_500_000) throw new Error("The run artifact payload text exceeds its limits.");
      continue;
    }
    if (Array.isArray(current.value)) {
      if (current.value.length > 150_000 - nodes) throw new Error("The run artifact payload exceeds its structural limits.");
      for (const item of current.value) stack.push({ value: item, depth: current.depth + 1 });
      continue;
    }
    if (!isRecord(current.value)) throw new Error("The run artifact payload must contain only JSON values.");
    const entries = Object.entries(current.value);
    if (entries.length > 256 || entries.some(([key]) => key.length > 256)) throw new Error("The run artifact payload contains an oversized object.");
    for (const [key, item] of entries) {
      textChars += key.length;
      if (textChars > 1_500_000) throw new Error("The run artifact payload text exceeds its limits.");
      stack.push({ value: key, depth: current.depth + 1 }, { value: item, depth: current.depth + 1 });
    }
  }
  let serialized: string | undefined;
  try { serialized = JSON.stringify(payload); } catch { throw new Error("The run artifact payload could not be serialized as JSON."); }
  if (typeof serialized !== "string") throw new Error("The run artifact payload could not be serialized as JSON.");
  const bytes = new TextEncoder().encode(serialized).byteLength;
  if (bytes < 2 || bytes > RUN_ARTIFACT_PAYLOAD_BYTES_LIMIT) throw new Error("The run artifact payload is outside the 4 MiB export limit.");
  return serialized;
}

function requireCrypto(): SubtleCrypto {
  if (!globalThis.crypto?.subtle) throw new Error("This browser does not support SHA-256 run artifact verification.");
  return globalThis.crypto.subtle;
}

async function sha256(text: string): Promise<string> {
  const digest = await requireCrypto().digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

function validateMetadata(input: Pick<RunArtifactEnvelope, "run_id" | "module_id" | "execution_mode" | "created_at" | "engine_id" | "config_field">): void {
  if (typeof input.run_id !== "string" || !/^[A-Za-z0-9._:-]{1,96}$/.test(input.run_id)
    || typeof input.module_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$/.test(input.module_id)
    || !EXECUTION_MODES.has(input.execution_mode)
    || typeof input.engine_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$/.test(input.engine_id)
    || (input.config_field !== "config" && input.config_field !== "configuration")
    || typeof input.created_at !== "string" || input.created_at.length > 40
    || !Number.isFinite(Date.parse(input.created_at)) || new Date(input.created_at).toISOString() !== input.created_at) {
    throw new Error("The run artifact metadata is invalid.");
  }
}

function validateEngineProvenance(moduleId: string, engineId: string, provenance: unknown): provenance is Record<string, unknown> {
  if (!isRecord(provenance)) return false;
  if (engineId === "ReplayEngine") {
    if (!["classical-ml", "classical-ml-workspace", "logistic-regression", "pipeline-engineering"].includes(moduleId)
      || Object.keys(provenance).some((key) => !["engine", "source_engine", "source_run_id", "replayed_at", "source_provenance"].includes(key))) return false;
    const sourceProvenance = provenance.source_provenance;
    return provenance.engine === "ReplayEngine"
      && provenance.source_engine === "Pyodide Web Worker"
      && typeof provenance.source_run_id === "string" && /^[A-Za-z0-9._:-]{1,96}$/.test(provenance.source_run_id)
      && typeof provenance.replayed_at === "string" && provenance.replayed_at.length <= 40
      && Number.isFinite(Date.parse(provenance.replayed_at)) && new Date(provenance.replayed_at).toISOString() === provenance.replayed_at
      && validateEngineProvenance(moduleId, "PyodideEngine", sourceProvenance)
      && sourceProvenance.cache_hit !== true;
  }
  if (engineId === "TensorFlowEngine") {
    if (moduleId !== "neural-network") return false;
    if (Object.keys(provenance).some((key) => !["engine", "mode", "version", "backend", "started_at", "seed", "worker_elapsed_ms"].includes(key))) return false;
    return provenance.engine === "TensorFlow.js"
      && provenance.mode === "live-local"
      && provenance.version === "4.22.0"
      && provenance.backend === "cpu"
      && typeof provenance.started_at === "string" && provenance.started_at.length <= 40
      && Number.isFinite(Date.parse(provenance.started_at)) && new Date(provenance.started_at).toISOString() === provenance.started_at
      && Number.isInteger(provenance.seed) && (provenance.seed as number) >= 0 && (provenance.seed as number) <= 0xffffffff
      && (provenance.worker_elapsed_ms === undefined
        || (Number.isInteger(provenance.worker_elapsed_ms) && (provenance.worker_elapsed_ms as number) >= 0 && (provenance.worker_elapsed_ms as number) <= 86_400_000));
  }
  if (engineId === "SandboxAgentEngine") {
    if (moduleId !== "agent-workflow" && moduleId !== "agent-evaluation") return false;
    if (Object.keys(provenance).some((key) => !["engine", "algorithm", "worker_elapsed_ms"].includes(key))) return false;
    return provenance.engine === "JavaScript Web Worker"
      && provenance.algorithm === moduleId
      && (provenance.worker_elapsed_ms === undefined
        || (Number.isInteger(provenance.worker_elapsed_ms) && (provenance.worker_elapsed_ms as number) >= 0 && (provenance.worker_elapsed_ms as number) <= 86_400_000));
  }
  if (engineId === "JavaScriptEngine") {
    if (!["generative-diffusion", "vectors", "forecasting", "forecast-anomaly", "reinforcement-learning", "text-generation", "tokenizer-position", "computer-vision", "retrieval", "inference-efficiency", "transformer-microscope"].includes(moduleId)) return false;
    const allowedKeys = moduleId === "forecast-anomaly"
      ? ["engine", "algorithm", "operation", "seed", "worker_elapsed_ms"]
      : ["engine", "algorithm", "seed", "worker_elapsed_ms"];
    if (Object.keys(provenance).some((key) => !allowedKeys.includes(key))) return false;
    return provenance.engine === "JavaScript Web Worker"
      && provenance.algorithm === (moduleId === "forecast-anomaly" ? "forecasting" : moduleId)
      && (moduleId !== "forecast-anomaly" || provenance.operation === "anomaly")
      && (provenance.seed === undefined || (Number.isInteger(provenance.seed) && (provenance.seed as number) >= 0 && (provenance.seed as number) <= 2147483647))
      && (provenance.worker_elapsed_ms === undefined
        || (Number.isInteger(provenance.worker_elapsed_ms) && (provenance.worker_elapsed_ms as number) >= 0 && (provenance.worker_elapsed_ms as number) <= 86_400_000));
  }
  if (engineId !== "PyodideEngine"
    || !["classical-ml", "classical-ml-workspace", "logistic-regression", "pipeline-engineering", "model-autopsy"].includes(moduleId)) return false;
  if (Object.keys(provenance).some((key) => ![
    "engine", "pyodide_version", "python_version", "scikit_learn_version", "scikit_image_version",
    "numpy_version", "seed", "ml_core_sha256", "worker_elapsed_ms", "cache_hit",
  ].includes(key))) return false;
  const versionValues = [provenance.pyodide_version, provenance.python_version, provenance.scikit_learn_version, provenance.numpy_version];
  return provenance.engine === "Pyodide Web Worker"
    && versionValues.every((version) => typeof version === "string" && version.length > 0 && version.length <= 512)
    && (provenance.scikit_image_version === null || (typeof provenance.scikit_image_version === "string" && provenance.scikit_image_version.length > 0 && provenance.scikit_image_version.length <= 512))
    && Number.isInteger(provenance.seed) && (provenance.seed as number) >= 0 && (provenance.seed as number) <= 2147483647
    && typeof provenance.ml_core_sha256 === "string" && /^[a-f0-9]{64}$/.test(provenance.ml_core_sha256)
    && (provenance.worker_elapsed_ms === undefined
      || (Number.isInteger(provenance.worker_elapsed_ms) && (provenance.worker_elapsed_ms as number) >= 0 && (provenance.worker_elapsed_ms as number) <= 86_400_000))
    && (provenance.cache_hit === undefined || typeof provenance.cache_hit === "boolean");
}

export async function createRunArtifactEnvelope(
  input: Pick<RunArtifactEnvelope, "run_id" | "module_id" | "execution_mode" | "created_at" | "engine_id" | "config_field" | "provenance"> & { payload: Record<string, unknown> },
): Promise<RunArtifactEnvelope> {
  validateMetadata(input);
  if (!validateEngineProvenance(input.module_id, input.engine_id, input.provenance)) throw new Error("Run artifact provenance does not match its module and engine.");
  if ((input.engine_id === "ReplayEngine") !== (input.execution_mode === "recorded-replay")
    || (input.engine_id === "PyodideEngine" && input.execution_mode !== "live-local")
    || (input.engine_id === "TensorFlowEngine" && input.execution_mode !== "live-local")
    || (input.engine_id === "SandboxAgentEngine" && input.execution_mode !== "deterministic-simulation")
    || (input.engine_id === "JavaScriptEngine" && !["live-local", "deterministic-simulation"].includes(input.execution_mode))) {
    throw new Error("Run artifact execution mode does not match its engine.");
  }
  const config = input.payload[input.config_field];
  if (!isRecord(config)) throw new Error("The run artifact must reference its exact configuration object.");
  const serialized = payloadText(input.payload);
  payloadText(input.provenance);
  const configText = payloadText(config);
  const payloadBytes = new TextEncoder().encode(serialized).byteLength;
  return {
    schema_version: RUN_ARTIFACT_ENVELOPE_VERSION,
    artifact_type: "confluence.experiment-run",
    ...input,
    config_sha256: await sha256(configText),
    payload_format: "application/json",
    payload_bytes: payloadBytes,
    payload_sha256: await sha256(serialized),
  };
}

/** Validate a portable envelope and return its unchanged run-specific JSON payload. */
export async function unwrapRunArtifactEnvelope(value: unknown): Promise<{ envelope: RunArtifactEnvelope; payload: Record<string, unknown> }> {
  if (!isRecord(value) || value.schema_version !== RUN_ARTIFACT_ENVELOPE_VERSION
    || value.artifact_type !== "confluence.experiment-run"
    || Object.keys(value).length !== ENVELOPE_KEYS.size || Object.keys(value).some((key) => !ENVELOPE_KEYS.has(key))
    || value.payload_format !== "application/json"
    || !Number.isInteger(value.payload_bytes) || (value.payload_bytes as number) < 2 || (value.payload_bytes as number) > RUN_ARTIFACT_PAYLOAD_BYTES_LIMIT
    || typeof value.payload_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.payload_sha256)
    || typeof value.config_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(value.config_sha256)
    || !validateEngineProvenance(value.module_id as string, value.engine_id as string, value.provenance)
    || (value.config_field !== "config" && value.config_field !== "configuration")
    || !isRecord(value.payload)) throw new Error("The experiment artifact envelope is malformed or unsupported.");
  const metadata = {
    run_id: value.run_id,
    module_id: value.module_id,
    execution_mode: value.execution_mode,
    created_at: value.created_at,
    engine_id: value.engine_id,
    config_field: value.config_field,
  } as Pick<RunArtifactEnvelope, "run_id" | "module_id" | "execution_mode" | "created_at" | "engine_id" | "config_field">;
  validateMetadata(metadata);
  if ((value.engine_id === "ReplayEngine") !== (value.execution_mode === "recorded-replay")
    || (value.engine_id === "PyodideEngine" && value.execution_mode !== "live-local")
    || (value.engine_id === "TensorFlowEngine" && value.execution_mode !== "live-local")
    || (value.engine_id === "SandboxAgentEngine" && value.execution_mode !== "deterministic-simulation")
    || (value.engine_id === "JavaScriptEngine" && !["live-local", "deterministic-simulation"].includes(value.execution_mode as string))) {
    throw new Error("The experiment artifact execution mode does not match its engine.");
  }
  payloadText(value.provenance);
  const serialized = payloadText(value.payload);
  const bytes = new TextEncoder().encode(serialized).byteLength;
  if (bytes !== value.payload_bytes || await sha256(serialized) !== value.payload_sha256) {
    throw new Error("The run artifact checksum or payload size does not match its contents.");
  }
  const config = value.payload[value.config_field as "config" | "configuration"];
  if (!isRecord(config) || await sha256(payloadText(config)) !== value.config_sha256) {
    throw new Error("The run artifact configuration checksum does not match its contents.");
  }
  const envelope: RunArtifactEnvelope = {
    schema_version: RUN_ARTIFACT_ENVELOPE_VERSION,
    artifact_type: "confluence.experiment-run",
    ...metadata,
    provenance: value.provenance,
    config_sha256: value.config_sha256,
    payload_format: "application/json",
    payload_bytes: bytes,
    payload_sha256: value.payload_sha256,
    payload: value.payload,
  };
  return { envelope, payload: value.payload };
}

/** Download a validated envelope without sending its contents to a service. */
export function downloadRunArtifactJson(filename: string, envelope: RunArtifactEnvelope): void {
  if (typeof document === "undefined" || typeof URL.createObjectURL !== "function") {
    throw new Error("Run artifact downloads are unavailable in this environment.");
  }
  const url = URL.createObjectURL(new Blob([JSON.stringify(envelope, null, 2)], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 0);
}
