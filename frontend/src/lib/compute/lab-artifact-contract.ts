import { unwrapRunArtifactEnvelope, type RunArtifactEnvelope } from "./run-artifact-envelope";

export const GUEST_LAB_ARTIFACT_MODULES = [
  "generative-diffusion", "reinforcement-learning", "agent-workflow", "agent-evaluation", "neural-network",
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
const keysAre = (value: Record<string, unknown>, allowed: string[], required: string[] = allowed) =>
  Object.keys(value).every((key) => allowed.includes(key)) && required.every((key) => Object.hasOwn(value, key));
const boundedText = (value: unknown, max: number) => typeof value === "string" && value.length <= max;
const finiteArray = (value: unknown, min: number, max: number): value is number[] => Array.isArray(value) && value.length >= min && value.length <= max && value.every(isFiniteNumber);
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
    && Array.isArray(config.obstacles) && config.obstacles.length <= 96 && config.obstacles.every((cell) => Number.isInteger(cell) && cell >= 0 && cell < cells && cell !== config.start && cell !== config.goal)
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
    || summary.totalCases !== 4 || ![summary.completedCases, summary.failedCases, summary.cancelledCases, summary.skippedCases].every((count) => Number.isInteger(count) && count >= 0 && count <= 4)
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
    && Number.isInteger(item.stepCount) && item.stepCount >= 0 && item.stepCount <= 8 && Number.isInteger(item.maxTraceDepth) && item.maxTraceDepth >= 0 && item.maxTraceDepth <= 4
    && (item.durationMs === null || (isFiniteNumber(item.durationMs) && item.durationMs >= 0))
    && Array.isArray(item.actualToolCalls) && item.actualToolCalls.length <= 4 && item.actualToolCalls.every((tool) => tool === "curated-knowledge-lookup")
    && (item.checks === null || (isRecord(item.checks) && keysAre(item.checks, ["workflowSucceeded", "evidenceExactMatch", "traceSequenceMatches", "toolSelectionMatches"]) && Object.values(item.checks).every((value) => typeof value === "boolean")))
    && ((item.status === "passed" || item.status === "failed") ? item.checks !== null : item.checks === null)
    && Array.isArray(item.trace) && item.trace.length <= 8 && item.trace.every(validateTraceSpan));
}

function validateReinforcement(payload: Record<string, unknown>): boolean {
  if (!keysAre(payload, ["config", "operation", "algorithm", "options", "result"], ["config", "operation", "options", "result"]) || !validateGridConfig(payload.config)
    || !["train", "compare"].includes(String(payload.operation)) || !isRecord(payload.options) || !isRecord(payload.result) && !Array.isArray(payload.result)) return false;
  if (payload.operation === "train") {
    if (!Object.hasOwn(payload, "algorithm") || !keysAre(payload.options, ["seed", "interactionBudget", "alpha", "epsilon", "maxEpisodeSteps"])
      || !isFiniteNumber(payload.options.alpha) || payload.options.alpha < 0 || payload.options.alpha > 1
      || !isFiniteNumber(payload.options.epsilon) || payload.options.epsilon < 0 || payload.options.epsilon > 1
      || !Number.isInteger(payload.options.seed) || !Number.isInteger(payload.options.interactionBudget) || Number(payload.options.interactionBudget) < 1 || Number(payload.options.interactionBudget) > 5000
      || payload.options.maxEpisodeSteps !== 100) return false;
    const result = payload.result as Record<string, unknown>;
    return keysAre(result, ["algorithm", "seed", "interactionBudget", "interactions", "q", "episodes", "finalEpisodeTrace", "completedEpisodes"])
      && ["q-learning", "sarsa"].includes(String(result.algorithm)) && result.algorithm === payload.algorithm
      && result.seed === payload.options.seed && result.interactionBudget === payload.options.interactionBudget
      && Number.isInteger(result.seed) && Number.isInteger(result.interactionBudget) && Number(result.interactionBudget) <= 5000
      && Number.isInteger(result.interactions) && Number(result.interactions) >= 0 && Number(result.interactions) <= Number(result.interactionBudget)
      && result.completedEpisodes === (Array.isArray(result.episodes) ? result.episodes.length : -1)
      && Array.isArray(result.q) && result.q.length === Number(payload.config.width) * Number(payload.config.height)
      && result.q.every((row) => finiteArray(row, 4, 4)) && Array.isArray(result.episodes) && result.episodes.length <= 50000
      && result.episodes.every((episode) => isRecord(episode) && keysAre(episode, ["steps", "shapedReturn", "success"]) && Number.isInteger(episode.steps) && episode.steps >= 0 && episode.steps <= 100 && isFiniteNumber(episode.shapedReturn) && typeof episode.success === "boolean")
      && Array.isArray(result.finalEpisodeTrace) && result.finalEpisodeTrace.length <= 100 && result.finalEpisodeTrace.every((step) => isRecord(step)
        && keysAre(step, ["state", "action", "reward", "cumulativeReturn", "nextState", "terminated"]) && Number.isInteger(step.state) && step.state >= 0
        && Number.isInteger(step.nextState) && step.nextState >= 0 && ["up", "right", "down", "left"].includes(String(step.action))
        && isFiniteNumber(step.reward) && isFiniteNumber(step.cumulativeReturn) && typeof step.terminated === "boolean");
  }
  if (Object.hasOwn(payload, "algorithm") || !keysAre(payload.options, ["seeds", "interactionBudget", "alpha", "epsilon", "evaluationEpisodes", "maxEpisodeSteps"])
    || !Array.isArray(payload.options.seeds) || payload.options.seeds.length !== 4 || payload.options.seeds.some((seed) => !Number.isInteger(seed))
    || !Number.isInteger(payload.options.interactionBudget) || Number(payload.options.interactionBudget) < 1 || Number(payload.options.interactionBudget) > 5000
    || !isFiniteNumber(payload.options.alpha) || payload.options.alpha < 0 || payload.options.alpha > 1
    || !isFiniteNumber(payload.options.epsilon) || payload.options.epsilon < 0 || payload.options.epsilon > 1
    || payload.options.evaluationEpisodes !== 30 || payload.options.maxEpisodeSteps !== 100) return false;
  const result = payload.result;
  const expectedSeeds = payload.options.seeds as number[];
  return Array.isArray(result) && result.length === 8 && result.every((row) => isRecord(row) && keysAre(row, ["algorithm", "seed", "training", "evaluation"])
    && ["q-learning", "sarsa"].includes(String(row.algorithm)) && Number.isInteger(row.seed)
    && expectedSeeds.includes(row.seed as number) && isRecord(row.training) && keysAre(row.training, ["interactions"]) && Number.isInteger(row.training.interactions)
    && Number(row.training.interactions) >= 0 && Number(row.training.interactions) <= Number(payload.options.interactionBudget)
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
        && tensor.shape.length >= 1 && tensor.shape.length <= 4 && tensor.shape.every((dimension) => Number.isInteger(dimension) && dimension > 0 && dimension <= 4096)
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

/** Validate both the generic checksum envelope and the selected lab's closed payload contract. */
export async function validateGuestLabRunArtifact(value: unknown): Promise<RunArtifactEnvelope> {
  const { envelope, payload } = await unwrapRunArtifactEnvelope(value);
  if (!(GUEST_LAB_ARTIFACT_MODULES as readonly string[]).includes(envelope.module_id)) throw new Error("This lab module is not supported by the local run library yet.");
  const valid = envelope.module_id === "generative-diffusion"
    ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "configuration" && validateDiffusionPayload(payload, envelope)
    : envelope.module_id === "reinforcement-learning"
      ? envelope.engine_id === "JavaScriptEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateReinforcement(payload)
      : envelope.module_id === "agent-workflow"
        ? envelope.engine_id === "SandboxAgentEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateAgentWorkflow(payload, envelope)
        : envelope.module_id === "agent-evaluation"
          ? envelope.engine_id === "SandboxAgentEngine" && envelope.execution_mode === "deterministic-simulation" && envelope.config_field === "config" && validateAgentEvaluation(payload)
          : envelope.engine_id === "TensorFlowEngine" && envelope.execution_mode === "live-local" && envelope.config_field === "config" && validateNeural(payload);
  if (!valid) throw new Error("The run artifact payload does not match its module's supported recorded-result contract.");
  return envelope;
}

export function compareGuestLabRunArtifacts(baseline: RunArtifactEnvelope, candidate: RunArtifactEnvelope): GuestLabArtifactComparison {
  if (baseline.module_id !== candidate.module_id) return { compatible: false, reason: "Only artifacts from the same lab module can be compared.", metrics: [] };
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
