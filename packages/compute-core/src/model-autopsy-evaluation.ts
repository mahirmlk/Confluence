import type { ModelAutopsyArtifactPayload } from "./model-autopsy-artifact.ts";
import { validateModelAutopsyArtifactEnvelope, validateModelAutopsyArtifactPayload } from "./model-autopsy-artifact.ts";
import type { RunArtifactEnvelope } from "../../schemas/src/run-artifact-envelope.ts";
import {
  createEvaluationRun,
  createEvaluationSuite,
  compareEvaluationRuns,
  deriveEvaluationSummary,
  type EvaluationRunComparison,
} from "../../evaluation-core/src/evaluation-suite.ts";

export type ModelAutopsyEvaluation =
  | {
      available: true;
      suite: ReturnType<typeof createEvaluationSuite>;
      run: ReturnType<typeof createEvaluationRun>;
      summary: ReturnType<typeof deriveEvaluationSummary>;
    }
  | { available: false; reason: string };

export type ModelAutopsyEvaluationReference = Readonly<{
  envelope: RunArtifactEnvelope;
}>;

function incompatibleComparison(
  reason: string,
  baseline?: ModelAutopsyEvaluation,
  candidate?: ModelAutopsyEvaluation,
): EvaluationRunComparison {
  return {
    compatible: false,
    comparable: false,
    reason,
    baseline_coverage: baseline?.available ? baseline.summary.coverage : null,
    candidate_coverage: candidate?.available ? candidate.summary.coverage : null,
    baseline_measured_cases: baseline?.available ? baseline.summary.evaluated_cases : 0,
    candidate_measured_cases: candidate?.available ? candidate.summary.evaluated_cases : 0,
    paired_measured_cases: 0,
    metrics: [],
  };
}

/** Adapt validated Autopsy holdout outcomes without including any feature values. */
export function adaptModelAutopsyEvaluation(payload: ModelAutopsyArtifactPayload, runId: string): ModelAutopsyEvaluation {
  if (!validateModelAutopsyArtifactPayload(payload)) return { available: false, reason: "Model Autopsy payload is not valid saved evidence." };
  if (!/^[A-Za-z0-9._:-]{1,96}$/u.test(runId)) return { available: false, reason: "Model Autopsy envelope run ID is invalid." };
  const { source } = payload.config;
  const cases = payload.result.cases;
  if (!Array.isArray(cases) || cases.length !== source.holdoutRowIds.length
    || cases.length !== payload.result.split.holdout_sample_ids.length) {
    return { available: false, reason: "This Model Autopsy artifact has no complete ordered holdout case ledger; aggregate metrics cannot be adapted into case-level evaluation." };
  }

  try {
    const suite = createEvaluationSuite({
      schema_version: 1,
      suite_id: `model-autopsy:${source.fingerprint}`,
      suite_version: 1,
      task: "classification",
      evaluator_version: "classification-macro-zero-v1",
      dataset_version: `source-sha256:${source.fingerprint}`,
      class_labels: source.classNames,
      metrics: ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
      cases: cases.map((item, index) => ({
        case_id: source.holdoutRowIds[index],
        expected: source.classNames[item.expected_class],
      })),
    });
    const run = createEvaluationRun(suite, {
      suite_id: suite.suite_id,
      suite_version: suite.suite_version,
      evaluator_version: suite.evaluator_version,
      run_id: runId,
      cases: cases.map((item, index) => ({
        case_id: source.holdoutRowIds[index],
        status: "evaluated",
        actual: source.classNames[item.predicted_class],
      })),
    });
    return { available: true, suite, run, summary: deriveEvaluationSummary(suite, run) };
  } catch (cause) {
    return {
      available: false,
      reason: cause instanceof Error ? `Model Autopsy case ledger could not be adapted: ${cause.message}` : "Model Autopsy case ledger could not be adapted.",
    };
  }
}

/** Compare two adapted Autopsy ledgers using the shared evaluator's suite checks. */
export function compareModelAutopsyEvaluations(
  baseline: ModelAutopsyEvaluationReference,
  candidate: ModelAutopsyEvaluationReference,
): EvaluationRunComparison {
  if (!validateModelAutopsyArtifactEnvelope(baseline.envelope) || !validateModelAutopsyArtifactEnvelope(candidate.envelope)) {
    return incompatibleComparison("Both files must contain valid Model Autopsy envelopes whose evaluator IDs match their saved runtime provenance.");
  }
  const baselinePayload = baseline.envelope.payload as unknown as ModelAutopsyArtifactPayload;
  const candidatePayload = candidate.envelope.payload as unknown as ModelAutopsyArtifactPayload;
  const baselineConfig = baselinePayload.config;
  const candidateConfig = candidatePayload.config;
  if (baselineConfig && candidateConfig
    && (baselineConfig.evaluatorId !== candidateConfig.evaluatorId
      || baselineConfig.artifactVersion !== candidateConfig.artifactVersion)) {
    return incompatibleComparison("Model Autopsy artifacts use different prediction evaluator runtimes or artifact schema versions.");
  }
  const before = adaptModelAutopsyEvaluation(baselinePayload, baseline.envelope.run_id);
  if (!before.available) return incompatibleComparison(`Baseline evaluation unavailable: ${before.reason}`, before);
  const after = adaptModelAutopsyEvaluation(candidatePayload, candidate.envelope.run_id);
  if (!after.available) return incompatibleComparison(`Candidate evaluation unavailable: ${after.reason}`, before, after);
  if (baselinePayload.config.role !== "baseline" || candidatePayload.config.role !== "candidate") {
    return incompatibleComparison("Model Autopsy comparison requires a baseline artifact followed by a candidate artifact.", before, after);
  }
  if (candidatePayload.config.parentRunId !== baseline.envelope.run_id) {
    return incompatibleComparison("The Model Autopsy candidate is not explicitly linked to this baseline run.", before, after);
  }
  if (before.suite.suite_id !== after.suite.suite_id
    || before.suite.dataset_version !== after.suite.dataset_version
    || before.suite.suite_version !== after.suite.suite_version
    || baselinePayload.config.source.kind !== candidatePayload.config.source.kind
    || baselinePayload.config.source.label !== candidatePayload.config.source.label
    || baselinePayload.config.source.rowCount !== candidatePayload.config.source.rowCount
    || JSON.stringify(baselinePayload.config.source.featureNames) !== JSON.stringify(candidatePayload.config.source.featureNames)
    || JSON.stringify(baselinePayload.config.source.classNames) !== JSON.stringify(candidatePayload.config.source.classNames)
    || JSON.stringify(baselinePayload.config.source.holdoutRowIds) !== JSON.stringify(candidatePayload.config.source.holdoutRowIds)
    || JSON.stringify(baselinePayload.result.split.train_sample_ids) !== JSON.stringify(candidatePayload.result.split.train_sample_ids)
    || JSON.stringify(baselinePayload.result.split.holdout_sample_ids) !== JSON.stringify(candidatePayload.result.split.holdout_sample_ids)
    || baselinePayload.result.config.test_fraction !== candidatePayload.result.config.test_fraction
    || baselinePayload.result.config.random_state !== candidatePayload.result.config.random_state
    || baselinePayload.result.config.dataset_name !== candidatePayload.result.config.dataset_name) {
    return incompatibleComparison("Model Autopsy evaluations require the exact same source fingerprint, ordered train/holdout split, and split configuration.", before, after);
  }
  return compareEvaluationRuns(before.suite, before.run, after.suite, after.run);
}
