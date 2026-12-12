import type { ModelAutopsyFailure, ModelAutopsyResponse } from "../../../frontend/src/lib/api/client";
import type { RunArtifactEnvelope } from "../../schemas/src/run-artifact-envelope.ts";

export const MODEL_AUTOPSY_ARTIFACT_VERSION = "model-autopsy-v1";
export const modelAutopsyEvaluatorId = (provenance: {
  ml_core_sha256: string;
  pyodide_version: string;
  python_version: string;
  numpy_version: string;
  scikit_learn_version: string;
}) => `confluence.ml-core.autopsy.v1:${provenance.ml_core_sha256}:pyodide:${provenance.pyodide_version}:python:${provenance.python_version}:numpy:${provenance.numpy_version}:sklearn:${provenance.scikit_learn_version}`;
export type ModelAutopsyRunRole = "baseline" | "candidate";

export interface ModelAutopsyArtifactConfig {
  artifactVersion: typeof MODEL_AUTOPSY_ARTIFACT_VERSION;
  evaluatorId: string;
  source: {
    kind: "builtin" | "registered" | "uploaded-csv";
    fingerprint: string;
    label: string;
    rowCount: number;
    featureNames: string[];
    classNames: string[];
    holdoutRowIds: string[];
  };
  role: ModelAutopsyRunRole;
  parentRunId: string | null;
}

export interface ModelAutopsyArtifactPayload {
  config: ModelAutopsyArtifactConfig;
  result: ModelAutopsyArtifactResult;
}

type ModelAutopsyArtifactFailure = Omit<ModelAutopsyFailure, "features" | "neighbors"> & {
  source_row_id?: string;
  features: Array<Omit<ModelAutopsyFailure["features"][number], "value">>;
  neighbors: Array<Omit<ModelAutopsyFailure["neighbors"][number], "features">>;
};

export type ModelAutopsyArtifactResult = Omit<ModelAutopsyResponse, "failures" | "cases"> & {
  failures: ModelAutopsyArtifactFailure[];
  /** Older locally saved v1 artifacts predate the complete held-out case ledger. */
  cases?: ModelAutopsyResponse["cases"];
};

export interface ModelAutopsyArtifactComparison {
  compatible: boolean;
  reason: string;
  metrics: Array<{ name: string; baseline: number | null; candidate: number | null; delta: number | null; unit: string }>;
}

type RecordValue = Record<string, unknown>;
const isRecord = (value: unknown): value is RecordValue => typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const isInteger = (value: unknown): value is number => Number.isInteger(value);
const boundedString = (value: unknown, max: number) => typeof value === "string" && value.length > 0 && value.length <= max;
const exactKeys = (value: RecordValue, keys: string[]) => Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
const boundedFiniteMap = (value: unknown, maxEntries: number): value is Record<string, number> => isRecord(value)
  && Object.keys(value).length <= maxEntries && Object.entries(value).every(([key, item]) => boundedString(key, 96) && isFiniteNumber(item));

function closeEnough(actual: number, expected: number): boolean {
  return Math.abs(actual - expected) <= 1.5e-6;
}

function validateResponse(value: unknown, config: ModelAutopsyArtifactConfig, sanitized = false, allowLegacyCases = false): value is ModelAutopsyResponse | ModelAutopsyArtifactResult {
  if (!isRecord(value) || !isRecord(value.config) || !isInteger(value.config.n_samples)) return false;
  if (!isRecord(value.split) || !Array.isArray(value.split.train_sample_ids) || !Array.isArray(value.split.holdout_sample_ids)) return false;
  if (!isRecord(value.metrics) || !Array.isArray(value.metrics.per_class) || !Array.isArray(value.metrics.confusion_matrix) || !Array.isArray(value.failures)) return false;
  const sampleCount = value.config.n_samples;
  const trainSampleIds = value.split.train_sample_ids;
  const holdoutSampleIds = value.split.holdout_sample_ids;
  const perClass = value.metrics.per_class;
  const confusionMatrix = value.metrics.confusion_matrix;
  const failures = value.failures;
  const responseKeys = ["schema_version", "provenance", "config", "split", "feature_names", "metrics", "cases", "failures", "failure_count", "returned_failure_count", "truncated", "limitations"];
  const legacyResponseKeys = responseKeys.filter((key) => key !== "cases");
  const hasLocalSourceIdentity = Object.hasOwn(value, "local_source_identity");
  const responseKeysWithSourceIdentity = [...responseKeys, "local_source_identity"];
  const legacyResponseKeysWithSourceIdentity = [...legacyResponseKeys, "local_source_identity"];
  if (!isRecord(value) || !(exactKeys(value, responseKeys)
    || (allowLegacyCases && exactKeys(value, legacyResponseKeys))
    || (hasLocalSourceIdentity && config.source.kind === "uploaded-csv" && exactKeys(value, responseKeysWithSourceIdentity))
    || (hasLocalSourceIdentity && allowLegacyCases && config.source.kind === "uploaded-csv" && exactKeys(value, legacyResponseKeysWithSourceIdentity)))
    || value.schema_version !== 1 || !isRecord(value.provenance) || !exactKeys(value.provenance, ["engine", "model_class", "python_version", "numpy_version", "scikit_learn_version", "computed_at"])
    || value.provenance.engine !== "Pyodide Web Worker" || !boundedString(value.provenance.model_class, 128)
    || !boundedString(value.provenance.python_version, 64) || !boundedString(value.provenance.numpy_version, 64)
    || !boundedString(value.provenance.scikit_learn_version, 64) || !boundedString(value.provenance.computed_at, 40)
    || !Number.isFinite(Date.parse(String(value.provenance.computed_at)))
    || !isRecord(value.config) || !exactKeys(value.config, ["algorithm", "dataset_name", "hyperparameters", "effective_hyperparameters", "noise", "n_samples", "requested_n_samples", "test_fraction", "random_state"])
    || !boundedString(value.config.algorithm, 64) || !boundedString(value.config.dataset_name, 96)
    || !boundedFiniteMap(value.config.hyperparameters, 32) || !boundedFiniteMap(value.config.effective_hyperparameters, 32)
    || !isFiniteNumber(value.config.noise) || value.config.noise < 0 || value.config.noise > 5
    || !isInteger(value.config.n_samples) || value.config.n_samples < 2 || value.config.n_samples > 1000
    || !isInteger(value.config.requested_n_samples) || value.config.requested_n_samples < value.config.n_samples || value.config.requested_n_samples > 1000
    || !isFiniteNumber(value.config.test_fraction) || value.config.test_fraction < 0.1 || value.config.test_fraction > 0.5
    || !isInteger(value.config.random_state) || value.config.random_state < 0 || value.config.random_state > 0xffffffff
    || value.config.n_samples !== config.source.rowCount || value.config.dataset_name !== config.source.label
    || (config.source.kind === "uploaded-csv") !== (value.config.dataset_name === "uploaded-csv")
    || !isRecord(value.split) || !exactKeys(value.split, ["strategy", "train_size", "test_size", "test_fraction", "random_state", "note", "train_sample_ids", "holdout_sample_ids"])
    || value.split.strategy !== "stratified random holdout" || !isInteger(value.split.train_size) || !isInteger(value.split.test_size)
    || value.split.train_size < 1 || value.split.test_size < 1 || value.split.train_size + value.split.test_size !== value.config.n_samples
    || value.split.test_size !== Math.ceil(value.config.test_fraction * value.config.n_samples)
    || !isFiniteNumber(value.split.test_fraction) || value.split.test_fraction !== value.config.test_fraction
    || value.split.random_state !== value.config.random_state || !boundedString(value.split.note, 512)
    || !Array.isArray(value.split.train_sample_ids) || value.split.train_sample_ids.length !== value.split.train_size
    || !trainSampleIds.every((item) => isInteger(item) && item >= 0 && item < sampleCount)
    || new Set(value.split.train_sample_ids).size !== value.split.train_sample_ids.length
    || !Array.isArray(value.split.holdout_sample_ids) || value.split.holdout_sample_ids.length !== value.split.test_size
    || !holdoutSampleIds.every((item) => isInteger(item) && item >= 0 && item < sampleCount)
    || new Set(value.split.holdout_sample_ids).size !== value.split.holdout_sample_ids.length
    || trainSampleIds.some((item) => holdoutSampleIds.includes(item))
    || config.source.holdoutRowIds.length !== value.split.test_size
    || (config.source.kind !== "uploaded-csv" && config.source.holdoutRowIds.some((rowId, index) => rowId !== String(holdoutSampleIds[index])))
    || !Array.isArray(value.feature_names) || value.feature_names.length < 1 || value.feature_names.length > 32
    || !value.feature_names.every((item) => boundedString(item, 128)) || JSON.stringify(value.feature_names) !== JSON.stringify(config.source.featureNames)
    || !isRecord(value.metrics) || !exactKeys(value.metrics, ["accuracy", "balanced_accuracy", "errors", "total", "per_class", "confusion_matrix"])
    || !isFiniteNumber(value.metrics.accuracy) || value.metrics.accuracy < 0 || value.metrics.accuracy > 1
    || !isFiniteNumber(value.metrics.balanced_accuracy) || value.metrics.balanced_accuracy < 0 || value.metrics.balanced_accuracy > 1
    || !isInteger(value.metrics.errors) || value.metrics.errors < 0 || !isInteger(value.metrics.total) || value.metrics.total !== value.split.test_size
    || perClass.length < 2 || perClass.length > 8
    || confusionMatrix.length !== perClass.length
    || !confusionMatrix.every((row) => Array.isArray(row) && row.length === perClass.length && row.every((count) => isInteger(count) && count >= 0))
    || failures.length > 10
    || !isInteger(value.failure_count) || value.failure_count < 0 || value.failure_count > value.metrics.total
    || value.failure_count !== value.metrics.errors || value.returned_failure_count !== failures.length
    || value.returned_failure_count !== Math.min(value.failure_count, failures.length) || value.truncated !== (value.failure_count > value.returned_failure_count)
    || !Array.isArray(value.limitations) || value.limitations.length > 32 || !value.limitations.every((item) => boundedString(item, 512))) return false;

  if (hasLocalSourceIdentity) {
    const identity = value.local_source_identity;
    if (config.source.kind !== "uploaded-csv" || !isRecord(identity)
      || !exactKeys(identity, ["kind", "source_sha256", "row_count", "holdout_source_row_ids"])
      || identity.kind !== "uploaded-csv" || typeof identity.source_sha256 !== "string" || !/^[a-f0-9]{64}$/u.test(identity.source_sha256)
      || !isInteger(identity.row_count) || identity.row_count !== config.source.rowCount
      || !Array.isArray(identity.holdout_source_row_ids) || identity.holdout_source_row_ids.length !== holdoutSampleIds.length
      || !identity.holdout_source_row_ids.every((rowId, index) => boundedString(rowId, 256)
        && rowId === config.source.holdoutRowIds[index]
        && rowId.toLowerCase().startsWith(`${identity.source_sha256}:`))) return false;
  }

  const featureNames = value.feature_names as string[];
  const classes = perClass;
  const matrix = confusionMatrix as number[][];
  if (!classes.every((item, index) => isRecord(item) && exactKeys(item, ["class_label", "precision", "recall", "f1", "support"])
    && item.class_label === index && isFiniteNumber(item.precision) && item.precision >= 0 && item.precision <= 1
    && isFiniteNumber(item.recall) && item.recall >= 0 && item.recall <= 1 && isFiniteNumber(item.f1) && item.f1 >= 0 && item.f1 <= 1
    && isInteger(item.support) && item.support >= 0)) return false;
  const support = matrix.map((row) => row.reduce((sum, count) => sum + count, 0));
  const predicted = matrix.map((_, column) => matrix.reduce((sum, row) => sum + row[column], 0));
  const diagonal = matrix.reduce((sum, row, index) => sum + row[index], 0);
  if (matrix.flat().reduce((sum, count) => sum + count, 0) !== value.metrics.total
    || support.some((count, index) => count !== classes[index].support)
    || !closeEnough(value.metrics.accuracy, diagonal / value.metrics.total)
    || value.metrics.errors !== value.metrics.total - diagonal
    || !closeEnough(value.metrics.balanced_accuracy, classes.reduce((sum, item) => sum + item.recall, 0) / classes.length)) return false;
  const caseOutcomes = new Map<number, { expected: number; predicted: number }>();
  if (Object.hasOwn(value, "cases")) {
    if (!Array.isArray(value.cases) || value.cases.length !== value.split.test_size) return false;
    const caseItems: unknown[] = [...value.cases];
    const caseMatrix = classes.map(() => classes.map(() => 0));
    for (let index = 0; index < caseItems.length; index += 1) {
      const item: unknown = caseItems[index];
      if (!isRecord(item) || !exactKeys(item, ["sample_id", "expected_class", "predicted_class", "probabilities"])) return false;
      const sampleId = item.sample_id;
      const expectedClass = item.expected_class;
      const predictedClass = item.predicted_class;
      const probabilities = item.probabilities;
      if (!isInteger(sampleId) || sampleId !== holdoutSampleIds[index]
        || !isInteger(expectedClass) || expectedClass < 0 || expectedClass >= classes.length
        || !isInteger(predictedClass) || predictedClass < 0 || predictedClass >= classes.length) return false;
      caseMatrix[expectedClass][predictedClass] += 1;
      caseOutcomes.set(sampleId, { expected: expectedClass, predicted: predictedClass });
      if (probabilities !== null) {
        if (!Array.isArray(probabilities) || probabilities.length !== classes.length
          || !probabilities.every((probability, probabilityIndex) => isRecord(probability)
            && exactKeys(probability, ["class_label", "probability"])
            && probability.class_label === probabilityIndex
            && isFiniteNumber(probability.probability) && probability.probability >= 0 && probability.probability <= 1)
          || Math.abs(probabilities.reduce((sum, probability) => sum + (probability as RecordValue).probability as number, 0) - 1) > 5e-6) return false;
      }
    }
    if (JSON.stringify(caseMatrix) !== JSON.stringify(matrix)) return false;
  } else if (!allowLegacyCases) return false;
  for (let index = 0; index < classes.length; index += 1) {
    const item = classes[index];
    const tp = matrix[index][index];
    const precision = predicted[index] ? tp / predicted[index] : 0;
    const recall = support[index] ? tp / support[index] : 0;
    const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
    if (!closeEnough(item.precision, precision) || !closeEnough(item.recall, recall) || !closeEnough(item.f1, f1)) return false;
  }
  if (config.source.classNames.length !== classes.length || !config.source.classNames.every((item) => boundedString(item, 128))) return false;
  const failureIds = new Set<number>();
  return failures.every((failure) => isRecord(failure)
    && (exactKeys(failure, ["sample_id", "features", "expected_class", "predicted_class", "predicted_probability", "true_class_probability", "margin", "probabilities", "neighbors", "neighbor_distance_space", "evidence", "observations", "hypotheses", "proposed_test", "proposed_test_unavailable_reason"])
      || (config.source.kind === "uploaded-csv" && exactKeys(failure, ["sample_id", "source_row_id", "features", "expected_class", "predicted_class", "predicted_probability", "true_class_probability", "margin", "probabilities", "neighbors", "neighbor_distance_space", "evidence", "observations", "hypotheses", "proposed_test", "proposed_test_unavailable_reason"])))
    && isInteger(failure.sample_id) && failure.sample_id >= 0 && failure.sample_id < sampleCount
    && !failureIds.has(failure.sample_id) && Boolean(failureIds.add(failure.sample_id))
    && holdoutSampleIds.includes(failure.sample_id)
    && (!Object.hasOwn(value, "cases") || (caseOutcomes.get(failure.sample_id)?.expected === failure.expected_class
      && caseOutcomes.get(failure.sample_id)?.predicted === failure.predicted_class))
    && (config.source.kind !== "uploaded-csv" || boundedString(failure.source_row_id, 256))
    && config.source.holdoutRowIds[holdoutSampleIds.indexOf(failure.sample_id)] === (config.source.kind === "uploaded-csv" ? failure.source_row_id : String(failure.sample_id))
    && isInteger(failure.expected_class) && failure.expected_class >= 0 && failure.expected_class < classes.length
    && isInteger(failure.predicted_class) && failure.predicted_class >= 0 && failure.predicted_class < classes.length
    && failure.expected_class !== failure.predicted_class
    && Array.isArray(failure.features) && failure.features.length === featureNames.length
    && failure.features.every((feature, index) => isRecord(feature) && exactKeys(feature, sanitized
      ? ["name", "train_min", "train_max", "inside_train_range"]
      : ["name", "value", "train_min", "train_max", "inside_train_range"])
      && feature.name === featureNames[index] && isFiniteNumber(feature.train_min) && isFiniteNumber(feature.train_max)
      && feature.train_min <= feature.train_max && typeof feature.inside_train_range === "boolean"
      && (sanitized || (isFiniteNumber(feature.value) && feature.inside_train_range === (feature.value >= feature.train_min && feature.value <= feature.train_max))))
    && (failure.predicted_probability === null || (isFiniteNumber(failure.predicted_probability) && failure.predicted_probability >= 0 && failure.predicted_probability <= 1))
    && (failure.true_class_probability === null || (isFiniteNumber(failure.true_class_probability) && failure.true_class_probability >= 0 && failure.true_class_probability <= 1))
    && (failure.margin === null || (isFiniteNumber(failure.margin) && failure.margin >= -1 && failure.margin <= 1))
    && Array.isArray(failure.probabilities) && (failure.probabilities.length === 0 || failure.probabilities.length === classes.length)
    && failure.probabilities.every((probability) => isRecord(probability) && exactKeys(probability, ["class_label", "probability"])
      && isInteger(probability.class_label) && probability.class_label >= 0 && probability.class_label < classes.length
      && isFiniteNumber(probability.probability) && probability.probability >= 0 && probability.probability <= 1)
    && (failure.probabilities.length === 0 || (isFiniteNumber(failure.predicted_probability) && isFiniteNumber(failure.true_class_probability) && isFiniteNumber(failure.margin)
      && new Set(failure.probabilities.map((item) => item.class_label)).size === classes.length
      // Probabilities are rounded to six decimals by the shared Python core; up to eight classes can accumulate up to four units of rounding error.
      && Math.abs(failure.probabilities.reduce((sum, item) => sum + item.probability, 0) - 1) <= 5e-6
      && closeEnough(failure.predicted_probability, failure.probabilities.find((item) => item.class_label === failure.predicted_class)?.probability ?? Number.NaN)
      && closeEnough(failure.true_class_probability, failure.probabilities.find((item) => item.class_label === failure.expected_class)?.probability ?? Number.NaN)
      && closeEnough(failure.margin, failure.predicted_probability - failure.true_class_probability)))
    && (failure.probabilities.length > 0 || (failure.predicted_probability === null && failure.true_class_probability === null && failure.margin === null))
    && Array.isArray(failure.neighbors) && failure.neighbors.length <= 10
    && failure.neighbors.every((neighbor) => isRecord(neighbor) && isInteger(neighbor.sample_id) && trainSampleIds.includes(neighbor.sample_id)
      && isInteger(neighbor.label) && neighbor.label >= 0 && neighbor.label < classes.length && isFiniteNumber(neighbor.distance) && neighbor.distance >= 0
      && (sanitized ? exactKeys(neighbor, ["sample_id", "label", "distance"])
        : exactKeys(neighbor, ["sample_id", "label", "distance", "features"]) && Array.isArray(neighbor.features)
          && neighbor.features.length === featureNames.length && neighbor.features.every((feature, index) => isRecord(feature)
            && exactKeys(feature, ["name", "value"]) && feature.name === featureNames[index] && isFiniteNumber(feature.value))))
    && boundedString(failure.neighbor_distance_space, 160)
    && Array.isArray(failure.evidence) && failure.evidence.length <= 8
    && failure.evidence.every((item) => isRecord(item) && boundedString(item.kind, 64) && boundedString(item.title, 128)
      && Array.isArray(item.items) && item.items.length <= 32 && item.items.every((text) => typeof text === "string" && text.length <= 512)
      && boundedString(item.note, 512))
    && Array.isArray(failure.observations) && failure.observations.length <= 16
    && failure.observations.every((item) => isRecord(item) && boundedString(item.label, 96) && boundedString(item.detail, 512))
    && Array.isArray(failure.hypotheses) && failure.hypotheses.length <= 16
    && failure.hypotheses.every((item) => isRecord(item) && boundedString(item.statement, 512) && boundedString(item.basis, 256)
      && Array.isArray(item.evidence) && item.evidence.length <= 16 && item.evidence.every((text) => typeof text === "string" && text.length <= 256)
      && item.status === "possible explanation")
    && (failure.proposed_test === null || (isRecord(failure.proposed_test) && exactKeys(failure.proposed_test, ["id", "description", "parameter", "baseline_value", "candidate_value", "candidate_hyperparameters", "rationale", "limitations"]) && boundedString(failure.proposed_test.id, 64)
      && boundedString(failure.proposed_test.description, 512) && boundedString(failure.proposed_test.parameter, 64)
      && isFiniteNumber(failure.proposed_test.baseline_value) && isFiniteNumber(failure.proposed_test.candidate_value)
      && boundedFiniteMap(failure.proposed_test.candidate_hyperparameters, 32) && boundedString(failure.proposed_test.rationale, 512)
      && Array.isArray(failure.proposed_test.limitations) && failure.proposed_test.limitations.length <= 16
      && failure.proposed_test.limitations.every((text) => typeof text === "string" && text.length <= 256)))
    && (failure.proposed_test_unavailable_reason === null || typeof failure.proposed_test_unavailable_reason === "string" && failure.proposed_test_unavailable_reason.length <= 512));
}

function validateConfig(value: unknown): value is ModelAutopsyArtifactConfig {
  if (!isRecord(value) || !exactKeys(value, ["artifactVersion", "evaluatorId", "source", "role", "parentRunId"])
    || value.artifactVersion !== MODEL_AUTOPSY_ARTIFACT_VERSION || !boundedString(value.evaluatorId, 256)
    || !isRecord(value.source) || !exactKeys(value.source, ["kind", "fingerprint", "label", "rowCount", "featureNames", "classNames", "holdoutRowIds"])
    || !["builtin", "registered", "uploaded-csv"].includes(String(value.source.kind))
    || !/^[a-f0-9]{64}$/u.test(String(value.source.fingerprint)) || !boundedString(value.source.label, 96)
    || !isInteger(value.source.rowCount) || value.source.rowCount < 2 || value.source.rowCount > 1000
    || !Array.isArray(value.source.featureNames) || value.source.featureNames.length < 1 || value.source.featureNames.length > 32 || !value.source.featureNames.every((item) => boundedString(item, 128))
    || !Array.isArray(value.source.classNames) || value.source.classNames.length < 2 || value.source.classNames.length > 8 || !value.source.classNames.every((item) => boundedString(item, 128))
    || !Array.isArray(value.source.holdoutRowIds) || value.source.holdoutRowIds.length < 1 || value.source.holdoutRowIds.length > 500
    || !value.source.holdoutRowIds.every((item) => boundedString(item, 256)) || new Set(value.source.holdoutRowIds).size !== value.source.holdoutRowIds.length
    || !["baseline", "candidate"].includes(String(value.role))
    || (value.parentRunId !== null && !boundedString(value.parentRunId, 96))) return false;
  if (value.source.kind !== "uploaded-csv" && value.source.holdoutRowIds.some((item) => !/^\d+$/u.test(item))) return false;
  if ((value.role === "baseline" && value.parentRunId !== null) || (value.role === "candidate" && value.parentRunId === null)) return false;
  return true;
}

/** Build evidence metadata without retaining the uploaded feature matrix or target rows. */
export function createModelAutopsyArtifactPayload(config: ModelAutopsyArtifactConfig, result: ModelAutopsyResponse): ModelAutopsyArtifactPayload {
  if (!validateConfig(config) || !validateResponse(result, config)) throw new Error("The Model Autopsy evidence does not match its bounded local artifact contract.");
  const sanitized: ModelAutopsyArtifactResult = {
    ...result,
    failures: result.failures.map((failure) => ({
      ...failure,
      features: failure.features.map(({ name, train_min, train_max, inside_train_range }) => ({ name, train_min, train_max, inside_train_range })),
      neighbors: failure.neighbors.map(({ sample_id, label, distance }) => ({ sample_id, label, distance })),
      ...(config.source.kind === "uploaded-csv" && typeof (failure as ModelAutopsyFailure & { source_row_id?: unknown }).source_row_id === "string"
        ? { source_row_id: (failure as ModelAutopsyFailure & { source_row_id: string }).source_row_id } : {}),
    })),
  };
  return { config, result: sanitized };
}

export function validateModelAutopsyArtifactPayload(value: unknown): value is ModelAutopsyArtifactPayload {
  return isRecord(value) && exactKeys(value, ["config", "result"]) && validateConfig(value.config)
    && validateResponse(value.result, value.config, true, true);
}

export function validateModelAutopsyArtifactEnvelope(envelope: RunArtifactEnvelope): boolean {
  const payload = envelope.payload;
  if (envelope.module_id !== "model-autopsy" || envelope.engine_id !== "PyodideEngine" || envelope.execution_mode !== "live-local"
    || !validateModelAutopsyArtifactPayload(payload) || !isRecord(envelope.provenance)) return false;
  const { config, result } = payload;
  const provenance = envelope.provenance;
  const resultProvenance = result.provenance;
  return evaluatorIdFromEnvelope(envelope) === config.evaluatorId
    && provenance.engine === "Pyodide Web Worker"
    && provenance.seed === result.config.random_state
    && resultProvenance.engine === provenance.engine
    && resultProvenance.python_version === provenance.python_version
    && resultProvenance.numpy_version === provenance.numpy_version
    && resultProvenance.scikit_learn_version === provenance.scikit_learn_version;
}

function incompatible(reason: string): ModelAutopsyArtifactComparison {
  return { compatible: false, reason, metrics: [] };
}

function evaluatorIdFromEnvelope(envelope: RunArtifactEnvelope): string | null {
  const provenance = envelope.provenance;
  if (envelope.engine_id !== "PyodideEngine" || envelope.execution_mode !== "live-local"
    || !/^[a-f0-9]{64}$/u.test(String(provenance.ml_core_sha256))
    || !boundedString(provenance.pyodide_version, 512) || !boundedString(provenance.python_version, 512)
    || !boundedString(provenance.numpy_version, 512) || !boundedString(provenance.scikit_learn_version, 512)) return null;
  return modelAutopsyEvaluatorId({
    ml_core_sha256: String(provenance.ml_core_sha256),
    pyodide_version: String(provenance.pyodide_version),
    python_version: String(provenance.python_version),
    numpy_version: String(provenance.numpy_version),
    scikit_learn_version: String(provenance.scikit_learn_version),
  });
}

/** Compare only a candidate explicitly linked to the same source, holdout and evaluator as its baseline. */
export function compareModelAutopsyArtifacts(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): ModelAutopsyArtifactComparison {
  const before = baseline.payload;
  const after = candidate.payload;
  if (baseline.module_id !== "model-autopsy" || candidate.module_id !== "model-autopsy"
    || !validateModelAutopsyArtifactEnvelope(baseline) || !validateModelAutopsyArtifactEnvelope(candidate)) return incompatible("Both files must contain valid saved Model Autopsy evidence with matching runtime provenance.");
  if (!validateModelAutopsyArtifactPayload(before) || !validateModelAutopsyArtifactPayload(after)) return incompatible("Both files must contain valid saved Model Autopsy evidence.");
  const left = before.config;
  const right = after.config;
  const baselineEvaluatorId = evaluatorIdFromEnvelope(baseline);
  const candidateEvaluatorId = evaluatorIdFromEnvelope(candidate);
  if (left.role !== "baseline" || right.role !== "candidate" || right.parentRunId !== baseline.run_id) return incompatible("The candidate is not explicitly linked to this baseline run.");
  if (baselineEvaluatorId === null || candidateEvaluatorId === null || left.evaluatorId !== baselineEvaluatorId || right.evaluatorId !== candidateEvaluatorId
    || left.artifactVersion !== right.artifactVersion || left.evaluatorId !== right.evaluatorId
    || left.source.kind !== right.source.kind || left.source.fingerprint !== right.source.fingerprint || left.source.label !== right.source.label || left.source.rowCount !== right.source.rowCount
    || JSON.stringify(left.source.featureNames) !== JSON.stringify(right.source.featureNames)
    || JSON.stringify(left.source.classNames) !== JSON.stringify(right.source.classNames)
    || JSON.stringify(left.source.holdoutRowIds) !== JSON.stringify(right.source.holdoutRowIds)
    || before.result.config.dataset_name !== after.result.config.dataset_name
    || before.result.config.test_fraction !== after.result.config.test_fraction
    || before.result.config.random_state !== after.result.config.random_state
    || JSON.stringify(before.result.split.train_sample_ids) !== JSON.stringify(after.result.split.train_sample_ids)
    || JSON.stringify(before.result.split.holdout_sample_ids) !== JSON.stringify(after.result.split.holdout_sample_ids)) return incompatible("Comparison requires the exact same source fingerprint, ordered train/holdout split, feature/class mapping, artifact version and evaluator.");
  const metrics: ModelAutopsyArtifactComparison["metrics"] = [];
  const append = (name: string, a: number, b: number, unit: string) => metrics.push({ name, baseline: a, candidate: b, delta: b - a, unit });
  append("Accuracy", before.result.metrics.accuracy, after.result.metrics.accuracy, "fraction");
  append("Balanced accuracy", before.result.metrics.balanced_accuracy, after.result.metrics.balanced_accuracy, "fraction");
  append("Misclassified holdout rows", before.result.metrics.errors, after.result.metrics.errors, "rows");
  before.result.metrics.per_class.forEach((item, index) => {
    const next = after.result.metrics.per_class[index];
    const label = left.source.classNames[index];
    append(`${label} precision`, item.precision, next.precision, "fraction");
    append(`${label} recall`, item.recall, next.recall, "fraction");
    append(`${label} F1`, item.f1, next.f1, "fraction");
  });
  return {
    compatible: true,
    reason: "Same explicit source fingerprint, ordered train/holdout split and evaluator. These are recorded local results; their unsigned payload is not independently recomputed from source data.",
    metrics,
  };
}
