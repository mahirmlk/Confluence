import { unwrapRunArtifactEnvelope, type RunArtifactEnvelope } from "../../schemas/src/run-artifact-envelope.ts";
import { derivePipelineEvaluation, pipelineEvaluationCompatibilityKey, PIPELINE_EVALUATOR_VERSION, type MetricValue, type PipelineEvaluation } from "./pipeline-evaluation.ts";
import { runAnomalyExperiment, runForecastExperiment, type AnomalyResult, type ForecastConfig, type ForecastResult } from "../../forecast-core/src/baselines.mjs";
import { inspectVectors, type VectorInspection } from "../../math-core/src/vector-core.mjs";
import { inspectMatrixTransform, type MatrixTransformInspection } from "../../math-core/src/matrix-core.mjs";
import { inspectMatrixSvd, type MatrixSvdInspection } from "../../math-core/src/matrix-svd-core.mjs";
import { inspectInfoTheory, type InfoTheoryInspection } from "../../math-core/src/info-theory-core.mjs";
import { inspectBayes, type BayesInspection } from "../../math-core/src/bayes-core.mjs";
import { inspectChainRule, type ChainRuleInspection } from "../../math-core/src/chain-rule-core.mjs";
import { inspectBinomial, type BinomialInspection } from "../../math-core/src/binomial-core.mjs";
import { inspectDerivatives, type DerivativesInspection } from "../../math-core/src/derivatives-core.mjs";
import { inspectSpan, type SpanInspection } from "../../math-core/src/span-core.mjs";
import { inspectSampling, type SamplingInspection } from "../../math-core/src/sampling-core.mjs";
import { inspectOptimization, type OptimizationInspection } from "../../math-core/src/optimization-core.mjs";
import { inspectMultivariable, type MultivariableInspection } from "../../math-core/src/multivariable-core.mjs";
import { inspectMutualInformation, type MutualInformationInspection } from "../../math-core/src/mutual-information-core.mjs";
import { runSamplingExperiment, type SamplingOptions, type SamplingResult } from "../../llm-core/src/sampling.mjs";
import { MAX_INPUT_BYTES, MAX_MERGES } from "../../llm-core/src/tokenizer-core.mjs";
import { runTokenizerExperiment, TOKENIZER_EXPERIMENT_VERSION } from "../../llm-core/src/tokenizer-experiment.mjs";
import { runRetrievalArtifactExperiment, RETRIEVAL_EXPERIMENT_VERSION } from "../../retrieval-core/src/experiment.mjs";
import { estimateEfficiency, INFERENCE_EFFICIENCY_CONTENT_VERSION, serializeEfficiencyEstimate, validateEfficiencyConfig } from "../../llm-core/src/inference-efficiency.mjs";
import { runVisionExperiment, VISION_EXPERIMENT_CONTENT_VERSION, type VisionExperimentConfig } from "../../vision-core/src/image-ops.ts";
import { runTransformerExperiment, TRANSFORMER_EXPERIMENT_CONTENT_VERSION } from "../../transformer-core/src/experiment.ts";
import { compareSpecializedLabArtifacts } from "./specialized-lab-comparison.ts";
import { compareModelAutopsyArtifacts, validateModelAutopsyArtifactEnvelope } from "./model-autopsy-artifact.ts";

export const GUEST_LAB_ARTIFACT_MODULES = [
  "generative-diffusion", "reinforcement-learning", "agent-workflow", "agent-evaluation", "neural-network", "pipeline-engineering", "forecasting", "forecast-anomaly", "vectors", "matrices", "matrix-svd", "info-theory", "bayes", "chain-rule", "discrete-probability", "derivatives", "span-bases", "sampling-statistics", "optimization", "multivariable-calculus", "mutual-information", "text-generation", "tokenizer-position", "retrieval", "inference-efficiency", "computer-vision", "transformer-microscope", "model-autopsy",
] as const;
export type GuestLabArtifactModule = (typeof GUEST_LAB_ARTIFACT_MODULES)[number];

export interface GuestLabArtifactComparison {
  compatible: boolean;
  reason: string;
  metrics: Array<{ name: string; baseline: number | null; candidate: number | null; delta: number | null; unit: string }>;
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value)
  && (Object.getPrototypeOf(value) === Object.prototype || Object.getPrototypeOf(value) === null);
const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const isInteger = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value);
const keysAre = (value: Record<string, unknown>, allowed: string[], required: string[] = allowed) =>
  Object.keys(value).every((key) => allowed.includes(key)) && required.every((key) => Object.hasOwn(value, key));
const boundedText = (value: unknown, max: number): value is string => typeof value === "string" && value.length <= max;
const finiteArray = (value: unknown, min: number, max: number): value is number[] => Array.isArray(value) && value.length >= min && value.length <= max && value.every(isFiniteNumber);
const unavailable = (unsupported_reason: string): MetricValue => ({ value: null, unsupported_reason });
const metric = (value: number): MetricValue => ({ value, unsupported_reason: null });
function validateTraceSpan(span: unknown, index: number): boolean {
  if (!isRecord(span) || !keysAre(span, ["schemaVersion", "spanId", "parentSpanId", "name", "spanKind", "status", "startedAtMs", "durationMs", "input", "output", "error", "attributes"], ["schemaVersion", "spanId", "parentSpanId", "name", "spanKind", "status", "startedAtMs", "durationMs", "input", "attributes"])
    || span.schemaVersion !== 1 || !boundedText(span.spanId, 64) || (span.parentSpanId !== null && !boundedText(span.parentSpanId, 64))
    || !boundedText(span.name, 96) || !["CHAIN", "TOOL", "ROUTER", "OUTPUT"].includes(String(span.spanKind))
    || !["ok", "error", "cancelled"].includes(String(span.status)) || !isFiniteNumber(span.startedAtMs) || !isFiniteNumber(span.durationMs) || span.durationMs < 0
    || !isRecord(span.attributes) || !keysAre(span.attributes, ["permission", "sideEffects", "sequence"], ["sequence"])
    || span.attributes.sequence !== index + 1) return false;
  if (Object.hasOwn(span, "output") && span.output !== null && !isRecord(span.output) && typeof span.output !== "string") return false;
  return !Object.hasOwn(span, "error") || span.error === null || (isRecord(span.error) && keysAre(span.error, ["code", "message"]) && boundedText(span.error.code, 64) && boundedText(span.error.message, 512));
}

function validateGridConfig(config: unknown): config is Record<string, unknown> {
  if (!isRecord(config) || !keysAre(config, ["width", "height", "start", "goal", "obstacles", "slipProbability", "stepReward", "goalReward", "discount"])) return false;
  const cells = Number(config.width) * Number(config.height);
  return Number.isInteger(config.width) && Number.isInteger(config.height) && Number(config.width) >= 2 && Number(config.height) >= 2 && cells <= 100
    && Number.isInteger(config.start) && Number.isInteger(config.goal) && Number(config.start) >= 0 && Number(config.goal) >= 0
    && Number(config.start) < cells && Number(config.goal) < cells && config.start !== config.goal
    && Array.isArray(config.obstacles) && config.obstacles.length <= 96 && config.obstacles.every((cell) => isInteger(cell) && cell >= 0 && cell < cells && cell !== config.start && cell !== config.goal)
    && new Set(config.obstacles).size === config.obstacles.length
    && isFiniteNumber(config.slipProbability) && config.slipProbability >= 0 && config.slipProbability <= 0.75
    && isFiniteNumber(config.stepReward) && isFiniteNumber(config.goalReward) && isFiniteNumber(config.discount) && config.discount >= 0 && config.discount <= 1;
}

function validateDiffusionPayload(payload: Record<string, unknown>, envelope: RunArtifactEnvelope): boolean {
  if (!keysAre(payload, ["schemaVersion", "lab", "executionMode", "modelType", "createdAt", "run", "configuration", "result"])
    || payload.schemaVersion !== 1 || payload.lab !== "GEN-01 analytic Gaussian-mixture diffusion"
    || payload.executionMode !== "deterministic simulation" || payload.modelType !== "known-mixture exact-posterior sampler; not a trained neural model"
    || payload.createdAt !== envelope.created_at || !isRecord(payload.run) || !keysAre(payload.run, ["runId", "completedAt"])
    || (payload.run.runId !== null && payload.run.runId !== envelope.run_id)
    || (payload.run.completedAt !== null && !boundedText(payload.run.completedAt, 40))
    || !isRecord(payload.configuration) || !isRecord(payload.result)) return false;
  const config = payload.configuration;
  const result = payload.result;
  const steps = config.steps;
  const count = config.sampleCount;
  if (!keysAre(config, ["seed", "sampleCount", "steps", "betaStart", "betaEnd", "targetMixture"])
    || !isRecord(config.targetMixture) || !keysAre(config.targetMixture, ["means", "weights", "componentStdDev"])
    || JSON.stringify(config.targetMixture.means) !== "[-3,0,3]" || JSON.stringify(config.targetMixture.weights) !== "[0.25,0.5,0.25]" || config.targetMixture.componentStdDev !== 0.45
    || !Number.isInteger(steps) || Number(steps) < 8 || Number(steps) > 100 || !Number.isInteger(count) || Number(count) < 64 || Number(count) > 512
    || config.seed !== result.seed || count !== result.sampleCount || steps !== (result.schedule as Record<string, unknown> | undefined)?.steps
    || !isFiniteNumber(config.betaStart) || !isFiniteNumber(config.betaEnd) || !isRecord(result.schedule)) return false;
  const schedule = result.schedule as Record<string, unknown>;
  if (!finiteArray(schedule.beta, Number(steps) + 1, Number(steps) + 1) || schedule.beta[1] !== config.betaStart || schedule.beta[Number(steps)] !== config.betaEnd) return false;
  if (!finiteArray(result.targetValues, Number(count), Number(count)) || !finiteArray(result.generatedValues, Number(count), Number(count))) return false;
  const checkSummary = (summary: unknown, n: number) => isRecord(summary) && summary.count === n && isFiniteNumber(summary.mean) && isFiniteNumber(summary.variance) && summary.variance >= 0 && isFiniteNumber(summary.standardDeviation) && summary.standardDeviation >= 0;
  return checkSummary(result.targetSummary, Number(count)) && checkSummary(result.generatedSummary, Number(count))
    && isRecord(result.terminalSummary) && checkSummary(result.terminalSummary, Number(count))
    && Array.isArray(result.forwardSamplesByT) && result.forwardSamplesByT.length === Number(steps) + 1
    && result.forwardSamplesByT.every((row) => finiteArray(row, Number(count), Number(count)))
    && Array.isArray(result.reversePaths) && result.reversePaths.length <= 8 && result.reversePaths.every((path) => finiteArray(path, Number(steps) + 1, Number(steps) + 1))
    && finiteArray(result.selectedForwardPath, Number(steps) + 1, Number(steps) + 1);
}

function validateAgentWorkflow(payload: Record<string, unknown>, envelope: RunArtifactEnvelope): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !keysAre(payload.config, ["query"])
    || !boundedText(payload.config.query, 180) || !isRecord(payload.result)) return false;
  const result = payload.result;
  if (!keysAre(result, ["status", "runId", "answer", "evidence", "trace", "durationMs", "provenance"])
    || result.runId !== envelope.run_id || !["succeeded", "failed", "cancelled"].includes(String(result.status))
    || !boundedText(result.answer, 4096) || result.provenance !== "deterministic-local-simulation"
    || !isFiniteNumber(result.durationMs) || result.durationMs < 0 || !Array.isArray(result.trace) || result.trace.length > 8) return false;
  return result.evidence === null || (isRecord(result.evidence) && keysAre(result.evidence, ["id", "title", "excerpt", "source"])
    && boundedText(result.evidence.id, 64) && boundedText(result.evidence.title, 160) && boundedText(result.evidence.excerpt, 1000) && result.evidence.source === "curated-local")
    ? result.trace.every(validateTraceSpan) : false;
}

function validateAgentEvaluation(payload: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || Object.keys(payload.config).length !== 0 || !isRecord(payload.result)) return false;
  const result = payload.result;
  const summary = result.summary;
  if (!keysAre(result, ["suiteVersion", "provenance", "cases", "summary", "elapsedMs", "timingNote"])
    || result.suiteVersion !== "agent-workflow-fixed-v1" || result.provenance !== "deterministic-local-fixed-suite"
    || result.timingNote !== "single local run; not a benchmark" || !Array.isArray(result.cases) || result.cases.length !== 4
    || !isRecord(summary) || !keysAre(summary, ["totalCases", "completedCases", "failedCases", "cancelledCases", "skippedCases", "coverage", "taskExactMatchRate", "traceConformanceRate", "toolSelectionRate", "meanSteps", "meanTraceDepth", "meanDurationMs"])
    || summary.totalCases !== 4 || ![summary.completedCases, summary.failedCases, summary.cancelledCases, summary.skippedCases].every((count) => isInteger(count) && count >= 0 && count <= 4)
    || !isFiniteNumber(summary.coverage) || summary.coverage < 0 || summary.coverage > 1
    || !["taskExactMatchRate", "traceConformanceRate", "toolSelectionRate"].every((key) => summary[key] === null || (isFiniteNumber(summary[key]) && summary[key] >= 0 && summary[key] <= 1))
    || !["meanSteps", "meanTraceDepth", "meanDurationMs"].every((key) => summary[key] === null || (isFiniteNumber(summary[key]) && summary[key] >= 0))
    || !isFiniteNumber(result.elapsedMs) || result.elapsedMs < 0 || result.elapsedMs > 3000) return false;
  const caseIds = ["trace-observations", "permission-boundary", "bounded-execution", "no-catalog-match"];
  const questions = ["How do workflow traces work?", "Why are tool permissions fixed?", "How do bounded workflows stop?", "Explain quasar nebula chronometer."];
  const expectedEvidence = ["local-01", "local-02", "local-03", null];
  return result.cases.every((item, index) => isRecord(item) && keysAre(item, ["caseId", "question", "status", "checks", "expectedEvidenceId", "actualEvidenceId", "actualToolCalls", "stepCount", "maxTraceDepth", "durationMs", "trace", "note"], ["caseId", "question", "status", "checks", "expectedEvidenceId", "actualEvidenceId", "actualToolCalls", "stepCount", "maxTraceDepth", "durationMs", "trace"])
    && item.caseId === caseIds[index] && item.question === questions[index] && item.expectedEvidenceId === expectedEvidence[index]
    && ["passed", "failed", "cancelled", "skipped"].includes(String(item.status))
    && (item.expectedEvidenceId === null || ["local-01", "local-02", "local-03"].includes(String(item.expectedEvidenceId)))
    && (item.actualEvidenceId === null || ["local-01", "local-02", "local-03"].includes(String(item.actualEvidenceId)))
    && isInteger(item.stepCount) && item.stepCount >= 0 && item.stepCount <= 8 && isInteger(item.maxTraceDepth) && item.maxTraceDepth >= 0 && item.maxTraceDepth <= 4
    && (item.durationMs === null || (isFiniteNumber(item.durationMs) && item.durationMs >= 0))
    && Array.isArray(item.actualToolCalls) && item.actualToolCalls.length <= 4 && item.actualToolCalls.every((tool) => tool === "curated-knowledge-lookup")
    && (item.checks === null || (isRecord(item.checks) && keysAre(item.checks, ["workflowSucceeded", "evidenceExactMatch", "traceSequenceMatches", "toolSelectionMatches"]) && Object.values(item.checks).every((value) => typeof value === "boolean")))
    && ((item.status === "passed" || item.status === "failed") ? item.checks !== null : item.checks === null)
    && Array.isArray(item.trace) && item.trace.length <= 8 && item.trace.every(validateTraceSpan));
}

function validateReinforcement(payload: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "operation", "algorithm", "options", "result"], ["config", "operation", "options", "result"]) || !validateGridConfig(payload.config)
    || !["train", "compare"].includes(String(payload.operation)) || !isRecord(payload.options) || !isRecord(payload.result) && !Array.isArray(payload.result)) return false;
  const options = payload.options;
  if (payload.operation === "train") {
    if (!Object.hasOwn(payload, "algorithm") || !keysAre(options, ["seed", "interactionBudget", "alpha", "epsilon", "maxEpisodeSteps"])
      || !isFiniteNumber(options.alpha) || options.alpha < 0 || options.alpha > 1
      || !isFiniteNumber(options.epsilon) || options.epsilon < 0 || options.epsilon > 1
      || !isInteger(options.seed) || !isInteger(options.interactionBudget) || options.interactionBudget < 1 || options.interactionBudget > 5000
      || options.maxEpisodeSteps !== 100) return false;
    const result = payload.result as Record<string, unknown>;
    return keysAre(result, ["algorithm", "seed", "interactionBudget", "interactions", "q", "episodes", "finalEpisodeTrace", "completedEpisodes"])
      && ["q-learning", "sarsa"].includes(String(result.algorithm)) && result.algorithm === payload.algorithm
      && result.seed === options.seed && result.interactionBudget === options.interactionBudget
      && Number.isInteger(result.seed) && Number.isInteger(result.interactionBudget) && Number(result.interactionBudget) <= 5000
      && Number.isInteger(result.interactions) && Number(result.interactions) >= 0 && Number(result.interactions) <= Number(result.interactionBudget)
      && result.completedEpisodes === (Array.isArray(result.episodes) ? result.episodes.length : -1)
      && Array.isArray(result.q) && result.q.length === Number(payload.config.width) * Number(payload.config.height)
      && result.q.every((row) => finiteArray(row, 4, 4)) && Array.isArray(result.episodes) && result.episodes.length <= 50000
      && result.episodes.every((episode) => isRecord(episode) && keysAre(episode, ["steps", "shapedReturn", "success"]) && isInteger(episode.steps) && episode.steps >= 0 && episode.steps <= 100 && isFiniteNumber(episode.shapedReturn) && typeof episode.success === "boolean")
      && Array.isArray(result.finalEpisodeTrace) && result.finalEpisodeTrace.length <= 100 && result.finalEpisodeTrace.every((step) => isRecord(step)
        && keysAre(step, ["state", "action", "reward", "cumulativeReturn", "nextState", "terminated"]) && isInteger(step.state) && step.state >= 0
        && isInteger(step.nextState) && step.nextState >= 0 && ["up", "right", "down", "left"].includes(String(step.action))
        && isFiniteNumber(step.reward) && isFiniteNumber(step.cumulativeReturn) && typeof step.terminated === "boolean");
  }
  if (Object.hasOwn(payload, "algorithm") || !keysAre(options, ["seeds", "interactionBudget", "alpha", "epsilon", "evaluationEpisodes", "maxEpisodeSteps"])
    || !Array.isArray(options.seeds) || options.seeds.length !== 4 || !options.seeds.every(isInteger)
    || !isInteger(options.interactionBudget) || options.interactionBudget < 1 || options.interactionBudget > 5000
    || !isFiniteNumber(options.alpha) || options.alpha < 0 || options.alpha > 1
    || !isFiniteNumber(options.epsilon) || options.epsilon < 0 || options.epsilon > 1
    || !isInteger(options.evaluationEpisodes) || options.evaluationEpisodes !== 30 || !isInteger(options.maxEpisodeSteps) || options.maxEpisodeSteps !== 100) return false;
  const result = payload.result;
  const expectedSeeds = options.seeds;
  const interactionBudget = options.interactionBudget as number;
  return Array.isArray(result) && result.length === 8 && result.every((row) => isRecord(row) && keysAre(row, ["algorithm", "seed", "training", "evaluation"])
    && ["q-learning", "sarsa"].includes(String(row.algorithm)) && Number.isInteger(row.seed)
    && expectedSeeds.includes(row.seed as number) && isRecord(row.training) && keysAre(row.training, ["interactions"]) && Number.isInteger(row.training.interactions)
    && Number(row.training.interactions) >= 0 && Number(row.training.interactions) <= interactionBudget
    && isRecord(row.evaluation) && keysAre(row.evaluation, ["taskSuccessRate", "meanShapedReturn"]) && isFiniteNumber(row.evaluation.taskSuccessRate) && row.evaluation.taskSuccessRate >= 0 && row.evaluation.taskSuccessRate <= 1
    && isFiniteNumber(row.evaluation.meanShapedReturn))
    && expectedSeeds.every((seed) => ["q-learning", "sarsa"].every((algorithm) => result.some((row) => (row as Record<string, unknown>).seed === seed && (row as Record<string, unknown>).algorithm === algorithm)));
}

function validateNeural(payload: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["schema_version", "config", "run", "dataset", "checkpoint", "training", "trace"])
    || payload.schema_version !== 1 || !isRecord(payload.config) || !isRecord(payload.run) || !isRecord(payload.dataset)
    || !keysAre(payload.run, ["started_at", "selected_epoch"]) || !boundedText(payload.run.started_at, 40) || !Number.isInteger(payload.run.selected_epoch)
    || payload.dataset.id !== "seeded-xor" || !Array.isArray(payload.dataset.samples) || payload.dataset.samples.length < 40 || payload.dataset.samples.length > 512
    || !isRecord(payload.checkpoint) || !keysAre(payload.checkpoint, ["epoch", "weights", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"])
    || !isRecord(payload.training) || !keysAre(payload.training, ["train_count", "validation_count", "duration_ms", "runtime"])
    || !Array.isArray(payload.trace) || payload.trace.length > 512) return false;
  const checkpoint = payload.checkpoint;
  return keysAre(payload.config, ["hiddenUnits", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sampleCount"])
    && Number.isInteger(payload.config.hiddenUnits) && Number(payload.config.hiddenUnits) >= 1 && Number(payload.config.hiddenUnits) <= 64
    && Number.isInteger(payload.config.epochs) && Number(payload.config.epochs) >= 1 && Number(payload.config.epochs) <= 1000
    && Number.isInteger(payload.config.batchSize) && Number(payload.config.batchSize) >= 1 && Number(payload.config.batchSize) <= 512
    && isFiniteNumber(payload.config.learningRate) && Number(payload.config.learningRate) > 0 && Number(payload.config.learningRate) <= 1
    && ["adam", "sgd"].includes(String(payload.config.optimizer)) && Number.isInteger(payload.config.seed) && Number.isInteger(payload.config.sampleCount)
    && Number.isInteger(checkpoint.epoch) && Array.isArray(checkpoint.weights) && checkpoint.weights.length >= 1 && checkpoint.weights.length <= 16
    && checkpoint.weights.every((layer) => isRecord(layer) && keysAre(layer, ["name", "weights"]) && boundedText(layer.name, 64)
      && Array.isArray(layer.weights) && layer.weights.length >= 1 && layer.weights.length <= 8
      && layer.weights.every((tensor) => isRecord(tensor) && keysAre(tensor, ["shape", "values"]) && Array.isArray(tensor.shape)
        && tensor.shape.length >= 1 && tensor.shape.length <= 4 && tensor.shape.every((dimension) => isInteger(dimension) && dimension > 0 && dimension <= 4096)
        && finiteArray(tensor.values, 1, 100_000) && tensor.shape.reduce((size, dimension) => size * Number(dimension), 1) === tensor.values.length))
    && isFiniteNumber(checkpoint.train_loss) && checkpoint.train_loss >= 0 && isFiniteNumber(checkpoint.validation_loss) && checkpoint.validation_loss >= 0
    && isFiniteNumber(checkpoint.train_accuracy) && checkpoint.train_accuracy >= 0 && checkpoint.train_accuracy <= 1
    && isFiniteNumber(checkpoint.validation_accuracy) && checkpoint.validation_accuracy >= 0 && checkpoint.validation_accuracy <= 1
    && Number.isInteger(payload.training.train_count) && Number.isInteger(payload.training.validation_count)
    && isRecord(payload.training.runtime) && keysAre(payload.training.runtime, ["tensorflowjs_version", "backend", "seed"])
    && boundedText(payload.training.runtime.tensorflowjs_version, 64) && boundedText(payload.training.runtime.backend, 64) && payload.training.runtime.seed === payload.config.seed
    && payload.dataset.samples.length === payload.config.sampleCount
    && payload.dataset.samples.every((sample) => isRecord(sample) && keysAre(sample, ["id", "x", "y", "label", "split"])
      && Number.isInteger(sample.id)
      && finiteArray(sample.x, 2, 2) && isFiniteNumber(sample.y) && Number.isInteger(sample.label)
      && (sample.label === 0 || sample.label === 1) && sample.y === sample.label
      && ["train", "validation", "unknown"].includes(String(sample.split)))
    && payload.trace.every((snapshot) => isRecord(snapshot) && keysAre(snapshot, ["epoch", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"])
      && Number.isInteger(snapshot.epoch) && ["train_loss", "validation_loss", "train_accuracy", "validation_accuracy"].every((key) => isFiniteNumber(snapshot[key]) && (key.endsWith("accuracy") ? snapshot[key] >= 0 && snapshot[key] <= 1 : snapshot[key] >= 0)));
}

function validateForecast(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)) return false;
  const config = payload.config;
  if (!keysAre(config, ["length", "period", "trainingFraction", "seed", "level", "trendPerStep", "seasonalAmplitude", "noiseStd"])
    || provenance.algorithm !== "forecasting" || provenance.seed !== config.seed) return false;
  try {
    const expected = runForecastExperiment(config as unknown as ForecastConfig);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected as ForecastResult));
  } catch { return false; }
}

function validateForecastAnomaly(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)) return false;
  const config = payload.config;
  if (!keysAre(config, ["forecast", "threshold", "impulseMagnitude"]) || !isRecord(config.forecast)
    || !keysAre(config.forecast, ["length", "period", "trainingFraction", "seed", "level", "trendPerStep", "seasonalAmplitude", "noiseStd"])
    || !isFiniteNumber(config.threshold) || !isFiniteNumber(config.impulseMagnitude)
    || provenance.algorithm !== "forecasting" || provenance.operation !== "anomaly" || provenance.seed !== config.forecast.seed) return false;
  try {
    const forecastConfig = config.forecast as unknown as ForecastConfig;
    const generated = runForecastExperiment(forecastConfig);
    const expected = runAnomalyExperiment(generated.series, forecastConfig, {
      threshold: config.threshold,
      impulseMagnitude: config.impulseMagnitude,
    });
    if (expected.scores.some((point) => !Number.isFinite(point.score))) return false;
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected as AnomalyResult));
  } catch { return false; }
}

function validateVectors(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["vectorA", "vectorB"])
    || provenance.algorithm !== "vectors" || provenance.seed !== undefined) return false;
  const isVector = (value: unknown): value is number[] => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((component) => isFiniteNumber(component) && Math.abs(component) <= 5);
  if (!isVector(payload.config.vectorA) || !isVector(payload.config.vectorB)) return false;
  try {
    const expected = inspectVectors(payload.config.vectorA, payload.config.vectorB);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateMatrices(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["matrix", "vector"])
    || provenance.algorithm !== "matrices" || provenance.seed !== undefined) return false;
  const isBoundedRow = (value: unknown, bound: number): boolean => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((component) => isFiniteNumber(component) && Math.abs(component) <= bound);
  const isBoundedMatrix = (value: unknown): boolean => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((row) => isBoundedRow(row, 3));
  if (!isBoundedMatrix(payload.config.matrix) || !isBoundedRow(payload.config.vector, 5)) return false;
  try {
    const expected = inspectMatrixTransform(
      payload.config.matrix as [[number, number], [number, number]],
      payload.config.vector as [number, number],
    );
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateMatrixSvd(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["matrix"])
    || provenance.algorithm !== "matrix-svd" || provenance.seed !== undefined) return false;
  const isBoundedRow = (value: unknown): boolean => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((component) => isFiniteNumber(component) && Math.abs(component) <= 3);
  const isBoundedMatrix = (value: unknown): boolean => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((row) => isBoundedRow(row));
  if (!isBoundedMatrix(payload.config.matrix)) return false;
  try {
    const expected = inspectMatrixSvd(payload.config.matrix as [[number, number], [number, number]]);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateInfoTheory(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["p", "q"])
    || provenance.algorithm !== "info-theory" || provenance.seed !== undefined) return false;
  const isWeights = (value: unknown): boolean => Array.isArray(value) && value.length === 4
    && Object.keys(value).length === 4 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((weight) => isFiniteNumber(weight) && weight >= 0 && weight <= 10)
    && value.some((weight) => (weight as number) > 0);
  if (!isWeights(payload.config.p) || !isWeights(payload.config.q)) return false;
  try {
    const expected = inspectInfoTheory(payload.config.p as number[], payload.config.q as number[]);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateBayes(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["prevalence", "sensitivity", "specificity"])
    || provenance.algorithm !== "bayes" || provenance.seed !== undefined) return false;
  const { prevalence, sensitivity, specificity } = payload.config;
  if (!isFiniteNumber(prevalence) || !(prevalence > 0 && prevalence < 1)) return false;
  if (!isFiniteNumber(sensitivity) || sensitivity < 0 || sensitivity > 1) return false;
  if (!isFiniteNumber(specificity) || specificity < 0 || specificity > 1) return false;
  try {
    const expected = inspectBayes(prevalence, sensitivity, specificity);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateChainRule(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["x", "w", "b", "target", "lr", "activation"])
    || provenance.algorithm !== "chain-rule" || provenance.seed !== undefined) return false;
  const { x, w, b, target, lr, activation } = payload.config;
  const bounded = (value: unknown, bound: number): value is number => isFiniteNumber(value) && Math.abs(value) <= bound;
  if (!bounded(x, 5) || !bounded(w, 5) || !bounded(b, 5) || !bounded(target, 5)) return false;
  if (!isFiniteNumber(lr) || lr < 0 || lr > 1) return false;
  if (activation !== "identity" && activation !== "sigmoid" && activation !== "tanh" && activation !== "relu") return false;
  try {
    const expected = inspectChainRule({ x, w, b, target, lr, activation });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateBinomial(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["n", "p", "k"])
    || provenance.algorithm !== "discrete-probability" || provenance.seed !== undefined) return false;
  const { n, p, k } = payload.config;
  if (!Number.isInteger(n) || (n as number) < 1 || (n as number) > 30) return false;
  if (!isFiniteNumber(p) || !(p > 0 && p < 1)) return false;
  if (!Number.isInteger(k) || (k as number) < 0 || (k as number) > (n as number)) return false;
  try {
    const expected = inspectBinomial(n as number, p as number, k as number);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateDerivatives(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["a", "b", "c", "d", "x"])
    || provenance.algorithm !== "derivatives" || provenance.seed !== undefined) return false;
  const { a, b, c, d, x } = payload.config;
  const bounded = (value: unknown): value is number => isFiniteNumber(value) && Math.abs(value) <= 3;
  if (!bounded(a) || !bounded(b) || !bounded(c) || !bounded(d) || !bounded(x)) return false;
  try {
    const expected = inspectDerivatives({ a, b, c, d, x });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateSpan(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["a", "b", "alpha", "beta", "target"])
    || provenance.algorithm !== "span-bases" || provenance.seed !== undefined) return false;
  const { a, b, alpha, beta, target } = payload.config;
  const isVector = (value: unknown): value is [number, number] => Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((component) => isFiniteNumber(component) && Math.abs(component) <= 5);
  if (!isVector(a) || !isVector(b) || !isVector(target)) return false;
  if (!isFiniteNumber(alpha) || Math.abs(alpha) > 3 || !isFiniteNumber(beta) || Math.abs(beta) > 3) return false;
  try {
    const expected = inspectSpan({ a, b, alpha, beta, target });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateSampling(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["mean", "stdDev", "sampleSize", "seed"])
    || provenance.algorithm !== "sampling-statistics" || provenance.seed !== payload.config.seed) return false;
  const { mean, stdDev, sampleSize, seed } = payload.config;
  if (!isFiniteNumber(mean) || Math.abs(mean) > 5) return false;
  if (!isFiniteNumber(stdDev) || stdDev < 0.1 || stdDev > 5) return false;
  if (!Number.isInteger(sampleSize) || (sampleSize as number) < 2 || (sampleSize as number) > 200) return false;
  if (!Number.isInteger(seed) || (seed as number) < 0 || (seed as number) > 9_999) return false;
  try {
    const expected = inspectSampling({ mean, stdDev, sampleSize: sampleSize as number, seed: seed as number });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateOptimization(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["a", "b", "startX", "startY", "method", "lr", "steps"])
    || provenance.algorithm !== "optimization" || provenance.seed !== undefined) return false;
  const { a, b, startX, startY, method, lr, steps } = payload.config;
  const inRange = (value: unknown, min: number, max: number): value is number => isFiniteNumber(value) && value >= min && value <= max;
  if (!inRange(a, 0.1, 10) || !inRange(b, 0.1, 10)) return false;
  if (!inRange(startX, -3, 3) || !inRange(startY, -3, 3)) return false;
  if (!inRange(lr, 0.001, 2)) return false;
  if (method !== "gd" && method !== "momentum" && method !== "adam") return false;
  if (!Number.isInteger(steps) || (steps as number) < 1 || (steps as number) > 200) return false;
  try {
    const expected = inspectOptimization({ a, b, startX, startY, method, lr, steps: steps as number });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateMultivariable(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["a", "b", "c", "d", "e", "x", "y", "thetaDeg"])
    || provenance.algorithm !== "multivariable-calculus" || provenance.seed !== undefined) return false;
  const { a, b, c, d, e, x, y, thetaDeg } = payload.config;
  const bounded = (value: unknown): value is number => isFiniteNumber(value) && Math.abs(value) <= 3;
  if (!bounded(a) || !bounded(b) || !bounded(c) || !bounded(d) || !bounded(e) || !bounded(x) || !bounded(y)) return false;
  if (!isFiniteNumber(thetaDeg) || thetaDeg < 0 || thetaDeg > 360) return false;
  try {
    const expected = inspectMultivariable({ a, b, c, d, e, x, y, thetaDeg });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateMutualInformation(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["joint"])
    || provenance.algorithm !== "mutual-information" || provenance.seed !== undefined) return false;
  const { joint } = payload.config;
  const isRow = (value: unknown): value is number[] => Array.isArray(value) && value.length === 3
    && Object.keys(value).length === 3 && Object.keys(value).every((key, index) => key === String(index))
    && value.every((weight) => isFiniteNumber(weight) && weight >= 0 && weight <= 10);
  if (!Array.isArray(joint) || joint.length !== 3 || !joint.every(isRow)) return false;
  if (!joint.flat().some((weight: number) => weight > 0)) return false;
  try {
    const expected = inspectMutualInformation(joint as number[][]);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateTextGeneration(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)) return false;
  const config = payload.config;
  if (!keysAre(config, ["prompt", "options"]) || !boundedText(config.prompt, 120) || !config.prompt.trim()
    || !isRecord(config.options) || !keysAre(config.options, ["mode", "seed", "temperature", "topK", "topP", "repetitionPenalty", "maxNewTokens"])
    || provenance.algorithm !== "text-generation" || provenance.seed !== config.options.seed) return false;
  try {
    const expected = runSamplingExperiment(config.prompt, config.options as unknown as SamplingOptions);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected as SamplingResult));
  } catch { return false; }
}

function validateTokenizerPosition(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)) return false;
  const config = payload.config;
  if (!keysAre(config, ["contentVersion", "corpus", "input", "mergeCount", "position", "selectedTokenId"])
    || config.contentVersion !== TOKENIZER_EXPERIMENT_VERSION
    || !boundedText(config.corpus, MAX_INPUT_BYTES * 4) || !boundedText(config.input, MAX_INPUT_BYTES)
    || new TextEncoder().encode(config.corpus).byteLength > MAX_INPUT_BYTES * 4
    || new TextEncoder().encode(config.input).byteLength > MAX_INPUT_BYTES
    || !isInteger(config.mergeCount) || config.mergeCount < 0 || config.mergeCount > MAX_MERGES
    || !isInteger(config.position) || config.position < 0 || config.position > 24
    || (config.selectedTokenId !== null && (!isInteger(config.selectedTokenId) || config.selectedTokenId < 0 || config.selectedTokenId > 287))
    || provenance.algorithm !== "tokenizer-position" || provenance.seed !== undefined) return false;
  try {
    const expected = runTokenizerExperiment({
      corpus: config.corpus,
      input: config.input,
      mergeCount: config.mergeCount,
      position: config.position,
      selectedTokenId: config.selectedTokenId,
    });
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateRetrieval(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || provenance.algorithm !== "retrieval" || provenance.seed !== undefined) return false;
  if (payload.config.contentVersion !== RETRIEVAL_EXPERIMENT_VERSION) return false;
  try {
    const expected = runRetrievalArtifactExperiment(payload.config);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateInferenceEfficiency(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  const configKeys = ["contentVersion", "hiddenSize", "layers", "queryHeads", "kvHeads", "batchSize", "promptTokens", "generatedTokens", "vocabularySize", "ffnMultiplier", "tileSize"];
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, configKeys) || payload.config.contentVersion !== INFERENCE_EFFICIENCY_CONTENT_VERSION
    || provenance.algorithm !== "inference-efficiency" || provenance.seed !== undefined) return false;
  try {
    const { contentVersion: _version, ...config } = payload.config;
    validateEfficiencyConfig(config as unknown as Parameters<typeof estimateEfficiency>[0]);
    const expected = serializeEfficiencyEstimate(estimateEfficiency(config as unknown as Parameters<typeof estimateEfficiency>[0]));
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateComputerVision(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["contentVersion", "operation", "kernel", "stride", "threshold"])
    || payload.config.contentVersion !== VISION_EXPERIMENT_CONTENT_VERSION
    || provenance.algorithm !== "computer-vision" || provenance.seed !== undefined) return false;
  try {
    const { contentVersion: _version, ...config } = payload.config;
    const expected = runVisionExperiment(config as unknown as VisionExperimentConfig);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validateTransformerMicroscope(payload: Record<string, unknown>, provenance: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "result"]) || !isRecord(payload.config) || !isRecord(payload.result)
    || !keysAre(payload.config, ["contentVersion", "prompt", "factors"])
    || payload.config.contentVersion !== TRANSFORMER_EXPERIMENT_CONTENT_VERSION
    || provenance.algorithm !== "transformer-microscope" || provenance.seed !== undefined) return false;
  try {
    const { contentVersion: _version, ...config } = payload.config;
    const expected = runTransformerExperiment(config);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.result)) === JSON.stringify(canonicalize(expected));
  } catch { return false; }
}

function validatePipelineEvaluationPayload(payload: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "evaluation", "summary"]) || !isRecord(payload.config) || !isRecord(payload.evaluation) || !isRecord(payload.summary)) return false;
  const config = payload.config;
  if (!keysAre(config, ["dataset_kind", "n_samples", "n_features", "scaler", "select_features", "pca_components", "classifier", "hyperparameters", "random_state"])
    || config.dataset_kind !== "mapped-csv" || !Number.isInteger(config.n_samples) || Number(config.n_samples) < 120 || Number(config.n_samples) > 1000
    || !Number.isInteger(config.n_features) || Number(config.n_features) < 2 || Number(config.n_features) > 10
    || !["standard", "robust", "minmax"].includes(String(config.scaler)) || !Number.isInteger(config.select_features) || Number(config.select_features) < 1 || Number(config.select_features) > Number(config.n_features)
    || !Number.isInteger(config.pca_components) || Number(config.pca_components) < 0 || Number(config.pca_components) > Number(config.select_features)
    || !["logistic-regression", "decision-tree", "random-forest"].includes(String(config.classifier)) || config.random_state !== 42
    || !isRecord(config.hyperparameters) || Object.values(config.hyperparameters).some((value) => !isFiniteNumber(value))) return false;
  const hyperparameters = config.hyperparameters;
  if (config.classifier === "logistic-regression"
    ? !keysAre(hyperparameters, ["C"]) || Number(hyperparameters.C) < 0.1 || Number(hyperparameters.C) > 10
    : config.classifier === "decision-tree"
      ? !keysAre(hyperparameters, ["max_depth"]) || !Number.isInteger(hyperparameters.max_depth) || Number(hyperparameters.max_depth) < 1 || Number(hyperparameters.max_depth) > 20
      : !keysAre(hyperparameters, ["n_estimators"]) || !Number.isInteger(hyperparameters.n_estimators) || Number(hyperparameters.n_estimators) < 10 || Number(hyperparameters.n_estimators) > 100) return false;
  const evaluation = payload.evaluation;
  if (!keysAre(evaluation, ["evaluator_version", "source_sha256", "source_format", "feature_names", "target_name", "class_names", "source_row_count", "included_row_count", "excluded_row_count", "excluded_blank_target_count", "excluded_invalid_feature_row_count", "missing_feature_cell_count", "split", "positive_class_id", "score_order", "cases"], ["evaluator_version", "source_sha256", "feature_names", "target_name", "class_names", "source_row_count", "included_row_count", "excluded_row_count", "split", "positive_class_id", "score_order", "cases"])
    || evaluation.evaluator_version !== PIPELINE_EVALUATOR_VERSION || typeof evaluation.source_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(evaluation.source_sha256)
    || (Object.hasOwn(evaluation, "source_format") && !["csv", "tsv", "txt", "json"].includes(String(evaluation.source_format)))
    || !Array.isArray(evaluation.feature_names) || evaluation.feature_names.length !== config.n_features || evaluation.feature_names.some((name) => !boundedText(name, 128) || name.length === 0)
    || new Set(evaluation.feature_names).size !== evaluation.feature_names.length || !boundedText(evaluation.target_name, 128) || evaluation.target_name.length === 0
    || evaluation.feature_names.includes(evaluation.target_name as string)
    || !Array.isArray(evaluation.class_names) || evaluation.class_names.length !== 2 || evaluation.class_names.some((name) => !boundedText(name, 128) || name.length === 0)
    || new Set(evaluation.class_names).size !== 2
    || !Number.isInteger(evaluation.source_row_count) || Number(evaluation.source_row_count) < 120 || Number(evaluation.source_row_count) > 10_000
    || !Number.isInteger(evaluation.included_row_count) || evaluation.included_row_count !== config.n_samples
    || !Number.isInteger(evaluation.excluded_row_count) || Number(evaluation.excluded_row_count) !== Number(evaluation.source_row_count) - Number(evaluation.included_row_count)
    || ([evaluation.excluded_blank_target_count, evaluation.excluded_invalid_feature_row_count, evaluation.missing_feature_cell_count].some((count) => count !== undefined)
      && (!Number.isInteger(evaluation.excluded_blank_target_count) || Number(evaluation.excluded_blank_target_count) < 0
        || !Number.isInteger(evaluation.excluded_invalid_feature_row_count) || Number(evaluation.excluded_invalid_feature_row_count) < 0
        || Number(evaluation.excluded_blank_target_count) + Number(evaluation.excluded_invalid_feature_row_count) !== Number(evaluation.excluded_row_count)
        || !Number.isInteger(evaluation.missing_feature_cell_count) || Number(evaluation.missing_feature_cell_count) < 0
        || !Array.isArray(evaluation.feature_names)
        || Number(evaluation.missing_feature_cell_count) > Number(evaluation.included_row_count) * (evaluation.feature_names as unknown[]).length))
    || evaluation.positive_class_id !== 1 || JSON.stringify(evaluation.score_order) !== "[0,1]" || !isRecord(evaluation.split)
    || !keysAre(evaluation.split, ["strategy", "test_fraction", "random_state", "holdout_row_ids"])
    || evaluation.split.strategy !== "stratified random holdout" || evaluation.split.random_state !== 42
    || !isFiniteNumber(evaluation.split.test_fraction) || evaluation.split.test_fraction <= 0 || evaluation.split.test_fraction >= 1
    || !Array.isArray(evaluation.split.holdout_row_ids) || evaluation.split.holdout_row_ids.length < 30 || evaluation.split.holdout_row_ids.length > 250
    || !Array.isArray(evaluation.cases) || evaluation.cases.length !== evaluation.split.holdout_row_ids.length) return false;
  const prefix = `${evaluation.source_sha256}:`;
  const rowIds = evaluation.split.holdout_row_ids;
  if (rowIds.some((rowId) => typeof rowId !== "string" || !rowId.startsWith(prefix) || !/^\d+$/.test(rowId.slice(prefix.length))
    || String(Number(rowId.slice(prefix.length))) !== rowId.slice(prefix.length) || Number(rowId.slice(prefix.length)) >= Number(evaluation.source_row_count))
    || new Set(rowIds).size !== rowIds.length
    || Math.abs(Number(evaluation.split.test_fraction) - rowIds.length / Number(evaluation.included_row_count)) > 1e-10
    || String(evaluation.class_names[0]) >= String(evaluation.class_names[1])) return false;
  const validCases = evaluation.cases.every((item, index) => isRecord(item) && keysAre(item, ["row_id", "status", "expected_class", "predicted_class", "class_scores", "reason"], ["row_id", "status"])
    && item.row_id === rowIds[index] && ["evaluated", "failed", "unsupported", "unevaluated"].includes(String(item.status))
    && (item.status === "evaluated"
      ? Object.hasOwn(item, "expected_class") && [0, 1].includes(Number(item.expected_class)) && Object.hasOwn(item, "predicted_class") && [0, 1].includes(Number(item.predicted_class))
        && finiteArray(item.class_scores, 2, 2) && item.class_scores.every((score) => score >= 0 && score <= 1)
        && Math.abs(item.class_scores[0] + item.class_scores[1] - 1) <= 1e-8
        && item.predicted_class === (item.class_scores[1] > item.class_scores[0] ? 1 : 0) && item.reason === undefined
      : boundedText(item.reason, 256) && item.reason.length > 0
        && !Object.hasOwn(item, "expected_class") && !Object.hasOwn(item, "predicted_class") && !Object.hasOwn(item, "class_scores")));
  if (!validCases) return false;
  try {
    const normalized = evaluation as unknown as PipelineEvaluation;
    const derived = derivePipelineEvaluation(normalized);
    const canonicalize = (value: unknown): unknown => Array.isArray(value)
      ? value.map(canonicalize)
      : isRecord(value) ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonicalize(value[key])])) : value;
    return JSON.stringify(canonicalize(payload.summary)) === JSON.stringify(canonicalize(derived));
  } catch { return false; }
}

/** Validate both the generic checksum envelope and the selected lab's closed payload contract. */
export async function validateGuestLabRunArtifact(value: unknown): Promise<RunArtifactEnvelope> {
  const { envelope, payload } = await unwrapRunArtifactEnvelope(value);
  if (!(GUEST_LAB_ARTIFACT_MODULES as readonly string[]).includes(envelope.module_id)) throw new Error("This lab module is not supported by the local run library yet.");
  const valid = envelope.module_id === "model-autopsy"
    ? envelope.engine_id === "PyodideEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateModelAutopsyArtifactEnvelope(envelope)
    : envelope.module_id === "generative-diffusion"
    ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "configuration" && validateDiffusionPayload(payload, envelope)
    : envelope.module_id === "reinforcement-learning"
      ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateReinforcement(payload)
      : envelope.module_id === "agent-workflow"
        ? envelope.engine_id === "SandboxAgentEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateAgentWorkflow(payload, envelope)
      : envelope.module_id === "agent-evaluation"
          ? envelope.engine_id === "SandboxAgentEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateAgentEvaluation(payload)
          : envelope.module_id === "neural-network"
            ? envelope.engine_id === "TensorFlowEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateNeural(payload)
            : envelope.module_id === "forecasting"
              ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateForecast(payload, envelope.provenance)
              : envelope.module_id === "forecast-anomaly"
                ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateForecastAnomaly(payload, envelope.provenance)
                : envelope.module_id === "vectors"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateVectors(payload, envelope.provenance)
                : envelope.module_id === "matrices"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateMatrices(payload, envelope.provenance)
                : envelope.module_id === "matrix-svd"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateMatrixSvd(payload, envelope.provenance)
                : envelope.module_id === "info-theory"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateInfoTheory(payload, envelope.provenance)
                : envelope.module_id === "bayes"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateBayes(payload, envelope.provenance)
                : envelope.module_id === "chain-rule"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateChainRule(payload, envelope.provenance)
                : envelope.module_id === "discrete-probability"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateBinomial(payload, envelope.provenance)
                : envelope.module_id === "derivatives"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateDerivatives(payload, envelope.provenance)
                : envelope.module_id === "span-bases"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateSpan(payload, envelope.provenance)
                : envelope.module_id === "sampling-statistics"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateSampling(payload, envelope.provenance)
                : envelope.module_id === "optimization"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateOptimization(payload, envelope.provenance)
                : envelope.module_id === "multivariable-calculus"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateMultivariable(payload, envelope.provenance)
                : envelope.module_id === "mutual-information"
                  ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateMutualInformation(payload, envelope.provenance)
                  : envelope.module_id === "text-generation"
                    ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateTextGeneration(payload, envelope.provenance)
                    : envelope.module_id === "tokenizer-position"
                      ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateTokenizerPosition(payload, envelope.provenance)
                      : envelope.module_id === "retrieval"
                        ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateRetrieval(payload, envelope.provenance)
                        : envelope.module_id === "inference-efficiency"
                          ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateInferenceEfficiency(payload, envelope.provenance)
                          : envelope.module_id === "computer-vision"
                            ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateComputerVision(payload, envelope.provenance)
                            : envelope.module_id === "transformer-microscope"
                              ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateTransformerMicroscope(payload, envelope.provenance)
              : envelope.config_field === "config" && ((envelope.engine_id === "PyodideEngine" && envelope.execution_mode === "live-local") || (envelope.engine_id === "ReplayEngine" && envelope.execution_mode === "recorded-replay")) && validatePipelineEvaluationPayload(payload);
  if (!valid) throw new Error("The run artifact payload does not match its module's supported recorded-result contract.");
  return envelope;
}

export function compareGuestLabRunArtifacts(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  if (baseline.module_id !== candidate.module_id) return { compatible: false, reason: "Only artifacts from the same lab module can be compared.", metrics: [] };
  if (baseline.module_id === "model-autopsy") return compareModelAutopsyArtifacts(baseline, candidate);
  const specializedComparison = compareSpecializedLabArtifacts(baseline, candidate);
  if (specializedComparison) return specializedComparison;
  if (baseline.module_id === "pipeline-engineering") {
    const beforeEvaluation = baseline.payload.evaluation as unknown as PipelineEvaluation;
    const afterEvaluation = candidate.payload.evaluation as unknown as PipelineEvaluation;
    if (pipelineEvaluationCompatibilityKey(beforeEvaluation) !== pipelineEvaluationCompatibilityKey(afterEvaluation)) {
      return { compatible: false, reason: "Evaluation unavailable: source hash, feature/target/class mapping, split, ordered holdout IDs, score orientation, or evaluator version differs.", metrics: [] };
    }
    const before = derivePipelineEvaluation(beforeEvaluation);
    const after = derivePipelineEvaluation(afterEvaluation);
    const definitions: Array<[string, MetricValue, MetricValue, string]> = [
      ["coverage", before.coverage === null ? unavailable("No declared evaluation cases.") : metric(before.coverage), after.coverage === null ? unavailable("No declared evaluation cases.") : metric(after.coverage), "fraction"],
      ["accuracy", before.accuracy, after.accuracy, "fraction"],
      ["balanced accuracy", before.balanced_accuracy, after.balanced_accuracy, "fraction"],
      ["ROC-AUC", before.roc_auc, after.roc_auc, "fraction"],
      ["Average precision", before.average_precision, after.average_precision, "fraction"],
      ...before.per_class.flatMap((item, index): Array<[string, MetricValue, MetricValue, string]> => [
        [`${beforeEvaluation.class_names[item.class_id]} precision`, item.precision, after.per_class[index].precision, "fraction"],
        [`${beforeEvaluation.class_names[item.class_id]} recall`, item.recall, after.per_class[index].recall, "fraction"],
        [`${beforeEvaluation.class_names[item.class_id]} F1`, item.f1, after.per_class[index].f1, "fraction"],
      ]),
    ];
    return { compatible: true, reason: "Same evaluator version and exact source/mapping/holdout contract; metrics are derived from saved per-case outcomes. Model configuration is allowed to differ.", metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left.value, candidate: right.value, delta: left.value === null || right.value === null ? null : right.value - left.value, unit })) };
  }
  if (baseline.module_id === "forecasting") {
    const before = baseline.payload.result as unknown as ForecastResult;
    const after = candidate.payload.result as unknown as ForecastResult;
    if (before.evaluation !== after.evaluation || before.splitIndex !== after.splitIndex
      || before.series.length !== after.series.length
      || before.series.some((value, index) => value !== after.series[index])) {
      return { compatible: false, reason: "Forecast comparison requires the same exact synthetic source series, chronological split, holdout observations, and fixed-origin evaluator.", metrics: [] };
    }
    const definitions = [
      ["naive", "MAE", "series units"], ["naive", "RMSE", "series units"], ["naive", "sMAPE", "%"],
      ["seasonalNaive", "MAE", "series units"], ["seasonalNaive", "RMSE", "series units"], ["seasonalNaive", "sMAPE", "%"],
      ["linearTrend", "MAE", "series units"], ["linearTrend", "RMSE", "series units"], ["linearTrend", "sMAPE", "%"],
    ] as const;
    return {
      compatible: true,
      reason: "Exact source sequence and fixed-origin holdout match. Metrics are the recorded training-only baseline results; these fixed baselines are not competing fitted model variants.",
      metrics: definitions.map(([method, metricName, unit]) => {
        const key = metricName === "MAE" ? "mae" : metricName === "RMSE" ? "rmse" : "smapePercent";
        const left = before.metrics[method][key];
        const right = after.metrics[method][key];
        return { name: `${method === "seasonalNaive" ? "Seasonal naive" : method === "linearTrend" ? "Linear trend" : "Naive"} ${metricName}`, baseline: left, candidate: right, delta: right - left, unit };
      }),
    };
  }
  if (baseline.module_id === "vectors") {
    const before = baseline.payload.result as unknown as VectorInspection;
    const after = candidate.payload.result as unknown as VectorInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Dot product", before.dot, after.dot, "dimensionless"],
      ["Vector a length", before.normA, after.normA, "dimensionless"],
      ["Vector b length", before.normB, after.normB, "dimensionless"],
      ["Tip-to-tip distance", before.distance, after.distance, "dimensionless"],
      ["Cosine similarity", before.cosineSimilarity, after.cosineSimilarity, "dimensionless"],
      ["Angle", before.angleDegrees, after.angleDegrees, "degrees"],
      ["Projection scale", before.projectionScale, after.projectionScale, "dimensionless"],
      ["Projection component x₁", before.projectionOnB?.[0] ?? null, after.projectionOnB?.[0] ?? null, "dimensionless"],
      ["Projection component x₂", before.projectionOnB?.[1] ?? null, after.projectionOnB?.[1] ?? null, "dimensionless"],
      ["Rejection component x₁", before.rejectionFromB?.[0] ?? null, after.rejectionFromB?.[0] ?? null, "dimensionless"],
      ["Rejection component x₂", before.rejectionFromB?.[1] ?? null, after.rejectionFromB?.[1] ?? null, "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic 2D dot-product, norm, distance, angle, and projection formulas. Input vectors may differ; undefined zero-vector metrics stay unavailable.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "matrices") {
    const before = baseline.payload.result as unknown as MatrixTransformInspection;
    const after = candidate.payload.result as unknown as MatrixTransformInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Transformed component x₁", before.transformedVector[0], after.transformedVector[0], "dimensionless"],
      ["Transformed component x₂", before.transformedVector[1], after.transformedVector[1], "dimensionless"],
      ["Determinant", before.determinant, after.determinant, "dimensionless"],
      ["Trace", before.trace, after.trace, "dimensionless"],
      ["Rank", before.rank, after.rank, "dimensionless"],
      ["Frobenius norm", before.frobeniusNorm, after.frobeniusNorm, "dimensionless"],
      ["Inverse check deviation", before.inverseCheckMaxDeviation, after.inverseCheckMaxDeviation, "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic 2×2 transform, determinant, trace, rank and inverse-check formulas. Matrices and vectors may differ; singular snapshots report an unavailable inverse check instead of a numeric substitute.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "matrix-svd") {
    const before = baseline.payload.result as unknown as MatrixSvdInspection;
    const after = candidate.payload.result as unknown as MatrixSvdInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Singular value σ₁", before.singularValues[0], after.singularValues[0], "dimensionless"],
      ["Singular value σ₂", before.singularValues[1], after.singularValues[1], "dimensionless"],
      ["Condition number", before.conditionNumber, after.conditionNumber, "dimensionless"],
      ["Rank-1 reconstruction error", before.rank1ReconstructionError, after.rank1ReconstructionError, "dimensionless"],
      ["Full reconstruction error", before.fullReconstructionError, after.fullReconstructionError, "dimensionless"],
      ["Frobenius norm", before.frobeniusNorm, after.frobeniusNorm, "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic 2×2 SVD, Eckart–Young rank-1 error and reconstruction checks. Matrices may differ; singular snapshots report an unavailable (infinite) condition number instead of a numeric substitute.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "info-theory") {
    const before = baseline.payload.result as unknown as InfoTheoryInspection;
    const after = candidate.payload.result as unknown as InfoTheoryInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Entropy H(p)", before.entropyP, after.entropyP, "nats"],
      ["Entropy H(q)", before.entropyQ, after.entropyQ, "nats"],
      ["Cross-entropy H(p, q)", before.crossEntropyPQ, after.crossEntropyPQ, "nats"],
      ["KL D(p‖q)", before.klPQ, after.klPQ, "nats"],
      ["KL D(q‖p)", before.klQP, after.klQP, "nats"],
      ["JS divergence", before.jsDivergence, after.jsDivergence, "nats"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic discrete entropy/KL/JS formulas over normalized weights. Distributions may differ; infinite (support-mismatch) values stay unavailable instead of becoming numeric substitutes.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "bayes") {
    const before = baseline.payload.result as unknown as BayesInspection;
    const after = candidate.payload.result as unknown as BayesInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["PPV P(condition | +)", before.ppv, after.ppv, "probability"],
      ["NPV P(no condition | −)", before.npv, after.npv, "probability"],
      ["P(+) overall", before.pPositive, after.pPositive, "probability"],
      ["LR+", before.likelihoodRatioPositive, after.likelihoodRatioPositive, "odds ratio"],
      ["LR−", before.likelihoodRatioNegative, after.likelihoodRatioNegative, "odds ratio"],
      ["Prior odds", before.priorOdds, after.priorOdds, "odds"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic Bayes posterior and likelihood-ratio formulas. Probabilities may differ; undefined posteriors and infinite likelihood ratios stay unavailable instead of becoming numeric substitutes.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "chain-rule") {
    const before = baseline.payload.result as unknown as ChainRuleInspection;
    const after = candidate.payload.result as unknown as ChainRuleInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Loss", before.loss, after.loss, "loss units"],
      ["Output z", before.z, after.z, "dimensionless"],
      ["dL/dw", before.gradients.dLdW, after.gradients.dLdW, "gradient"],
      ["dL/db", before.gradients.dLdB, after.gradients.dLdB, "gradient"],
      ["Finite-difference deviation", before.finiteDifferenceDeviation, after.finiteDifferenceDeviation, "gradient"],
      ["Loss after one gradient step", before.gradientStep.nextLoss, after.gradientStep.nextLoss, "loss units"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic scalar chain-rule and finite-difference formulas. Scalars and activations may differ; dead-ReLU zero gradients are compared as measured zeros, not missing values.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "discrete-probability") {
    const before = baseline.payload.result as unknown as BinomialInspection;
    const after = candidate.payload.result as unknown as BinomialInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      [`P(X = k)`, before.probabilityExactlyK, after.probabilityExactlyK, "probability"],
      [`P(X ≤ k)`, before.cdfThroughK, after.cdfThroughK, "probability"],
      [`P(X ≥ k)`, before.tailAtLeastK, after.tailAtLeastK, "probability"],
      ["Mean", before.mean, after.mean, "successes"],
      ["Variance", before.variance, after.variance, "successes²"],
      ["Standard deviation", before.stdDev, after.stdDev, "successes"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic exact binomial recurrence. n, p and k may differ; comparisons are of the computed quantities themselves, not of sampled frequencies.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "derivatives") {
    const before = baseline.payload.result as unknown as DerivativesInspection;
    const after = candidate.payload.result as unknown as DerivativesInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["f(x)", before.fx, after.fx, "dimensionless"],
      ["f′(x) analytic", before.fpx, after.fpx, "slope"],
      ["f″(x)", before.fppx, after.fppx, "curvature"],
      ["Secant slope", before.secantSlope, after.secantSlope, "slope"],
      ["Finite-difference deviation", before.fdDeviation, after.fdDeviation, "slope"],
      ["Tangent intercept", before.tangentIntercept, after.tangentIntercept, "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic polynomial derivative and finite-difference formulas. Coefficients and evaluation points may differ; critical-point counts are reported in each artifact, not collapsed into a delta.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "span-bases") {
    const before = baseline.payload.result as unknown as SpanInspection;
    const after = candidate.payload.result as unknown as SpanInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Combination x₁", before.combination[0], after.combination[0], "dimensionless"],
      ["Combination x₂", before.combination[1], after.combination[1], "dimensionless"],
      ["Determinant", before.determinant, after.determinant, "dimensionless"],
      ["Span area |det|", before.area, after.area, "dimensionless"],
      ["Target coordinate α", before.coordinates?.[0] ?? null, after.coordinates?.[0] ?? null, "dimensionless"],
      ["Target coordinate β", before.coordinates?.[1] ?? null, after.coordinates?.[1] ?? null, "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic 2D combination, determinant-as-area and Cramer-coordinate formulas. Vectors and coefficients may differ; dependent snapshots report unavailable coordinates instead of numeric substitutes.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "sampling-statistics") {
    const before = baseline.payload.result as unknown as SamplingInspection;
    const after = candidate.payload.result as unknown as SamplingInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Theoretical SE", before.theoreticalSe, after.theoreticalSe, "units"],
      ["Empirical std of means", before.empiricalStd, after.empiricalStd, "units"],
      ["95% CI half-width", before.ciHalfWidth, after.ciHalfWidth, "units"],
      ["Empirical coverage", before.coverage, after.coverage, "fraction"],
      ["Empirical mean", before.empiricalMean, after.empiricalMean, "units"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same seeded simulation (200 replicates) and exact sigma/sqrt(n) theory. Parameters and seeds may differ; coverage differences within Monte Carlo error are not evidence of superiority.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "optimization") {
    const before = baseline.payload.result as unknown as OptimizationInspection;
    const after = candidate.payload.result as unknown as OptimizationInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Final loss", before.diverged ? null : before.finalValue, after.diverged ? null : after.finalValue, "loss units"],
      ["Final gradient norm", before.diverged ? null : before.finalGradientNorm, after.diverged ? null : after.finalGradientNorm, "gradient"],
      ["Steps executed", before.stepsExecuted, after.stepsExecuted, "steps"],
      ["Final x", before.finalPoint[0], after.finalPoint[0], "dimensionless"],
      ["Final y", before.finalPoint[1], after.finalPoint[1], "dimensionless"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic GD/momentum/Adam updates on the declared quadratic. Objectives and hyperparameters may differ; diverged runs report unavailable final loss instead of a numeric substitute.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "multivariable-calculus") {
    const before = baseline.payload.result as unknown as MultivariableInspection;
    const after = candidate.payload.result as unknown as MultivariableInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["f(x, y)", before.fx, after.fx, "dimensionless"],
      ["∂f/∂x", before.gradient[0], after.gradient[0], "slope"],
      ["∂f/∂y", before.gradient[1], after.gradient[1], "slope"],
      ["Gradient norm", before.gradientNorm, after.gradientNorm, "slope"],
      ["Hessian determinant", before.hessianDeterminant, after.hessianDeterminant, "dimensionless"],
      ["Directional derivative", before.directionalDerivative, after.directionalDerivative, "slope"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic two-variable quadratic calculus with finite-difference checks. Coefficients and points may differ; classification labels are reported per artifact rather than collapsed into a delta.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id === "mutual-information") {
    const before = baseline.payload.result as unknown as MutualInformationInspection;
    const after = candidate.payload.result as unknown as MutualInformationInspection;
    const definitions: Array<[string, number | null, number | null, string]> = [
      ["Mutual information", before.mutualInformation, after.mutualInformation, "nats"],
      ["H(X)", before.entropyX, after.entropyX, "nats"],
      ["H(Y)", before.entropyY, after.entropyY, "nats"],
      ["H(X, Y)", before.jointEntropy, after.jointEntropy, "nats"],
      ["H(X | Y)", before.conditionalEntropyXGivenY, after.conditionalEntropyXGivenY, "nats"],
      ["Normalized MI", before.normalizedMutualInformation, after.normalizedMutualInformation, "ratio"],
    ];
    return {
      compatible: true,
      reason: "Both snapshots use the same deterministic discrete MI and entropy-decomposition formulas over normalized joint weights. Joints may differ; undefined normalized MI (zero-entropy variable) stays unavailable.",
      metrics: definitions.map(([name, left, right, unit]) => ({ name, baseline: left, candidate: right, delta: left === null || right === null ? null : right - left, unit })),
    };
  }
  if (baseline.module_id !== "agent-evaluation") return { compatible: false, reason: "This module has no reviewed saved-run comparison metric yet; the artifacts remain available for read-only inspection.", metrics: [] };
  const before = baseline.payload.result as Record<string, unknown>;
  const after = candidate.payload.result as Record<string, unknown>;
  if (before.suiteVersion !== after.suiteVersion) return { compatible: false, reason: "Evaluation suite versions differ.", metrics: [] };
  const derive = (result: Record<string, unknown>) => {
    const cases = result.cases as Array<Record<string, unknown>>;
    const completed = cases.filter((item) => item.checks !== null);
    const rate = (pick: (item: Record<string, unknown>) => boolean | null) => completed.length ? completed.filter((item) => pick(item) === true).length / completed.length : null;
    const mean = (values: number[]) => values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    return {
      coverage: completed.length / cases.length,
      taskExactMatchRate: rate((item) => { const checks = item.checks as Record<string, unknown> | null; return checks?.workflowSucceeded === true ? checks.evidenceExactMatch === true : false; }),
      traceConformanceRate: rate((item) => (item.checks as Record<string, unknown> | null)?.traceSequenceMatches === true),
      toolSelectionRate: rate((item) => (item.checks as Record<string, unknown> | null)?.toolSelectionMatches === true),
      meanSteps: mean(completed.map((item) => item.stepCount as number)),
      meanTraceDepth: mean(completed.map((item) => item.maxTraceDepth as number)),
      meanDurationMs: mean(completed.flatMap((item) => isFiniteNumber(item.durationMs) ? [item.durationMs] : [])),
    };
  };
  const beforeSummary = derive(before);
  const afterSummary = derive(after);
  const defs = [
    ["coverage", "fraction"], ["taskExactMatchRate", "fraction"], ["traceConformanceRate", "fraction"],
    ["toolSelectionRate", "fraction"], ["meanSteps", "steps"], ["meanTraceDepth", "levels"],
  ] as const;
  return { compatible: true, reason: "Same fixed suite version; metrics are derived from recorded case values. Imported artifacts are unsigned and do not authenticate their producer.", metrics: defs.map(([name, unit]) => {
    const baselineValue = isFiniteNumber(beforeSummary[name]) ? beforeSummary[name] as number : null;
    const candidateValue = isFiniteNumber(afterSummary[name]) ? afterSummary[name] as number : null;
    return { name, baseline: baselineValue, candidate: candidateValue, delta: baselineValue === null || candidateValue === null ? null : candidateValue - baselineValue, unit };
  }) };
}
