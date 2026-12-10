export const PIPELINE_EVALUATOR_VERSION = "binary-classification-v1" as const;
export type PipelineEvaluationCase = {
  row_id: string;
  status: "evaluated" | "failed" | "unsupported" | "unevaluated";
  expected_class?: number;
  predicted_class?: number;
  class_scores?: [number, number];
  reason?: string;
};

export type PipelineEvaluation = {
  evaluator_version: typeof PIPELINE_EVALUATOR_VERSION;
  source_sha256: string;
  /** Absent only on historical CSV artifacts saved before source formats were recorded. */
  source_format?: "csv" | "tsv" | "txt" | "json";
  feature_names: string[];
  target_name: string;
  class_names: [string, string];
  source_row_count: number;
  included_row_count: number;
  excluded_row_count: number;
  /** Added in the nullable-feature pipeline revision; absent on older local artifacts. */
  excluded_blank_target_count?: number;
  excluded_invalid_feature_row_count?: number;
  missing_feature_cell_count?: number;
  split: {
    strategy: string;
    test_fraction: number;
    random_state: number;
    holdout_row_ids: string[];
  };
  positive_class_id: 1;
  score_order: [0, 1];
  cases: PipelineEvaluationCase[];
};

export type MetricValue = { value: number | null; unsupported_reason: string | null };
export type PipelineEvaluationSummary = {
  status: "complete" | "partial" | "insufficient-data";
  total_cases: number;
  evaluated_cases: number;
  failed_cases: number;
  unsupported_cases: number;
  unevaluated_cases: number;
  coverage: number | null;
  accuracy: MetricValue;
  balanced_accuracy: MetricValue;
  confusion_matrix: [[number, number], [number, number]] | null;
  per_class: Array<{ class_id: 0 | 1; precision: MetricValue; recall: MetricValue; f1: MetricValue }>;
  roc_auc: MetricValue;
  average_precision: MetricValue;
};

const unavailable = (unsupported_reason: string): MetricValue => ({ value: null, unsupported_reason });
const metric = (value: number): MetricValue => ({ value, unsupported_reason: null });

export function hasValidHoldoutOutcomes(input: {
  evaluator_version: string | null | undefined;
  source_sha256: string;
  source_row_count: number;
  included_row_count: number;
  excluded_row_count?: number;
  excluded_blank_target_count?: number;
  excluded_invalid_feature_row_count?: number;
  missing_feature_cell_count?: number;
  feature_names: string[];
  target_name: string;
  class_names: string[];
  test_row_ids?: string[];
  score_order?: [number, number] | null;
  positive_class_id?: number | null;
  cases?: PipelineEvaluationCase[] | null;
}): boolean {
  const ids = input.test_row_ids;
  const cases = input.cases;
  const auditCounters = [input.excluded_blank_target_count, input.excluded_invalid_feature_row_count, input.missing_feature_cell_count];
  if (auditCounters.some((count) => count !== undefined) && auditCounters.some((count) => count === undefined)) return false;
  if (input.evaluator_version !== PIPELINE_EVALUATOR_VERSION || !/^[a-f0-9]{64}$/.test(input.source_sha256)
    || !Number.isInteger(input.source_row_count) || !Number.isInteger(input.included_row_count)
    || input.source_row_count < 120 || input.source_row_count > 10_000
    || input.included_row_count < 120 || input.included_row_count > 1000 || input.included_row_count > input.source_row_count
    || (input.excluded_row_count !== undefined && input.source_row_count - input.included_row_count !== input.excluded_row_count)
    || (input.excluded_blank_target_count !== undefined && (!Number.isInteger(input.excluded_blank_target_count) || input.excluded_blank_target_count < 0))
    || (input.excluded_invalid_feature_row_count !== undefined && (!Number.isInteger(input.excluded_invalid_feature_row_count) || input.excluded_invalid_feature_row_count < 0))
    || (input.excluded_blank_target_count !== undefined && input.excluded_invalid_feature_row_count !== undefined
      && input.excluded_blank_target_count + input.excluded_invalid_feature_row_count !== input.source_row_count - input.included_row_count)
    || (input.missing_feature_cell_count !== undefined && (!Number.isInteger(input.missing_feature_cell_count) || input.missing_feature_cell_count < 0 || !Array.isArray(input.feature_names)
      || input.missing_feature_cell_count > input.included_row_count * input.feature_names.length))
    || !Array.isArray(input.feature_names) || input.feature_names.length < 2 || input.feature_names.length > 10
    || input.feature_names.some((name) => typeof name !== "string" || name.length < 1 || name.length > 128)
    || new Set(input.feature_names).size !== input.feature_names.length
    || typeof input.target_name !== "string" || input.target_name.length < 1 || input.target_name.length > 128
    || input.feature_names.includes(input.target_name)
    || !Array.isArray(input.class_names) || input.class_names.length !== 2
    || input.class_names.some((name) => typeof name !== "string" || name.length < 1 || name.length > 128)
    || new Set(input.class_names).size !== 2 || input.class_names[0] >= input.class_names[1]
    || JSON.stringify(input.score_order) !== "[0,1]" || input.positive_class_id !== 1
    || !Array.isArray(ids) || !Array.isArray(cases) || ids.length !== cases.length || ids.length < 30 || ids.length > 250) return false;
  const prefix = `${input.source_sha256}:`;
  if (ids.some((id) => typeof id !== "string" || !id.startsWith(prefix) || !/^\d+$/.test(id.slice(prefix.length))
    || String(Number(id.slice(prefix.length))) !== id.slice(prefix.length) || Number(id.slice(prefix.length)) >= input.source_row_count)
    || new Set(ids).size !== ids.length) return false;
  return cases.every((item, index) => item.row_id === ids[index] && item.status === "evaluated"
    && Number.isInteger(item.expected_class) && [0, 1].includes(item.expected_class as number)
    && Number.isInteger(item.predicted_class) && [0, 1].includes(item.predicted_class as number)
    && Array.isArray(item.class_scores) && item.class_scores.length === 2
    && item.class_scores.every((score) => Number.isFinite(score) && score >= 0 && score <= 1)
    && Math.abs(item.class_scores[0] + item.class_scores[1] - 1) <= 1e-8
    && item.predicted_class === (item.class_scores[1] > item.class_scores[0] ? 1 : 0));
}

function rankAuc(cases: PipelineEvaluationCase[]): number | null {
  const positives = cases.filter((item) => item.expected_class === 1);
  const negatives = cases.filter((item) => item.expected_class === 0);
  if (!positives.length || !negatives.length) return null;
  let wins = 0;
  for (const positive of positives) for (const negative of negatives) {
    const positiveScore = positive.class_scores![1];
    const negativeScore = negative.class_scores![1];
    wins += positiveScore > negativeScore ? 1 : positiveScore === negativeScore ? 0.5 : 0;
  }
  return wins / (positives.length * negatives.length);
}

function averagePrecision(cases: PipelineEvaluationCase[]): number | null {
  const positiveCount = cases.filter((item) => item.expected_class === 1).length;
  if (!positiveCount) return null;
  const groups = new Map<number, PipelineEvaluationCase[]>();
  for (const item of cases) {
    const score = item.class_scores![1];
    groups.set(score, [...(groups.get(score) ?? []), item]);
  }
  let seen = 0;
  let truePositive = 0;
  let previousRecall = 0;
  let area = 0;
  for (const score of [...groups.keys()].sort((left, right) => right - left)) {
    const group = groups.get(score)!;
    seen += group.length;
    truePositive += group.filter((item) => item.expected_class === 1).length;
    const recall = truePositive / positiveCount;
    area += (recall - previousRecall) * (truePositive / seen);
    previousRecall = recall;
  }
  return area;
}

export function derivePipelineEvaluation(evaluation: PipelineEvaluation): PipelineEvaluationSummary {
  const declaredEvaluated = evaluation.cases.filter((item) => item.status === "evaluated");
  const evaluated = declaredEvaluated.filter((item) =>
    (item.expected_class === 0 || item.expected_class === 1)
    && (item.predicted_class === 0 || item.predicted_class === 1)
    && Array.isArray(item.class_scores) && item.class_scores.length === 2
    && item.class_scores.every((score) => Number.isFinite(score) && score >= 0 && score <= 1));
  const failedCases = evaluation.cases.filter((item) => item.status === "failed").length + declaredEvaluated.length - evaluated.length;
  const unsupportedCases = evaluation.cases.filter((item) => item.status === "unsupported").length;
  const unevaluatedCases = evaluation.cases.filter((item) => item.status === "unevaluated").length;
  const total = evaluation.cases.length;
  const coverage = total ? evaluated.length / total : null;
  const confusion = [[0, 0], [0, 0]] as [[number, number], [number, number]];
  for (const item of evaluated) confusion[item.expected_class!][item.predicted_class!]++;
  const accuracy = evaluated.length
    ? metric((confusion[0][0] + confusion[1][1]) / evaluated.length)
    : unavailable("No cases have valid expected labels, predictions, and class scores.");
  const perClass = ([0, 1] as const).map((classId) => {
    const truePositive = confusion[classId][classId];
    const falsePositive = confusion[1 - classId][classId];
    const falseNegative = confusion[classId][1 - classId];
    const precision = truePositive + falsePositive
      ? metric(truePositive / (truePositive + falsePositive))
      : unavailable("No evaluated cases were predicted as this class.");
    const recall = truePositive + falseNegative
      ? metric(truePositive / (truePositive + falseNegative))
      : unavailable("No evaluated cases have this observed class.");
    const f1Denominator = 2 * truePositive + falsePositive + falseNegative;
    const f1 = f1Denominator > 0
      ? metric(2 * truePositive / f1Denominator)
      : unavailable("F1 is undefined because there are no true positives, false positives, or false negatives for this class.");
    return { class_id: classId, precision, recall, f1 };
  });
  const balancedRecall = perClass.map((item) => item.recall.value);
  const balancedAccuracy = balancedRecall.every((value): value is number => value !== null)
    ? metric((balancedRecall[0] + balancedRecall[1]) / 2)
    : unavailable("Balanced accuracy requires evaluated examples from both classes.");
  const scoreCases = evaluated.filter((item) => item.class_scores);
  const auc = rankAuc(scoreCases);
  const ap = averagePrecision(scoreCases);
  const status = total === 0 || evaluated.length === 0
    ? "insufficient-data"
    : failedCases + unsupportedCases + unevaluatedCases > 0 ? "partial" : "complete";
  return {
    status, total_cases: total, evaluated_cases: evaluated.length, failed_cases: failedCases,
    unsupported_cases: unsupportedCases, unevaluated_cases: unevaluatedCases, coverage,
    accuracy, balanced_accuracy: balancedAccuracy,
    confusion_matrix: evaluated.length ? confusion : null,
    per_class: perClass,
    roc_auc: auc === null ? unavailable("ROC-AUC requires evaluated cases from both classes with valid scores.") : metric(auc),
    average_precision: ap === null ? unavailable("Average precision requires at least one evaluated positive case with valid scores.") : metric(ap),
  };
}

/** A stable comparison key: model parameters are intentionally excluded. */
export function pipelineEvaluationCompatibilityKey(evaluation: PipelineEvaluation): string {
  return JSON.stringify({
    evaluator_version: evaluation.evaluator_version,
    source_sha256: evaluation.source_sha256,
    source_format: evaluation.source_format ?? "csv",
    feature_names: evaluation.feature_names,
    target_name: evaluation.target_name,
    class_names: evaluation.class_names,
    source_row_count: evaluation.source_row_count,
    included_row_count: evaluation.included_row_count,
    excluded_row_count: evaluation.excluded_row_count,
    excluded_blank_target_count: evaluation.excluded_blank_target_count,
    excluded_invalid_feature_row_count: evaluation.excluded_invalid_feature_row_count,
    missing_feature_cell_count: evaluation.missing_feature_cell_count,
    split: evaluation.split,
    positive_class_id: evaluation.positive_class_id,
    score_order: evaluation.score_order,
  });
}
