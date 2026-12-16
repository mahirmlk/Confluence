/**
 * Small, immutable evaluation contract for deterministic local classification.
 * It deliberately does not claim to evaluate regression, retrieval, language,
 * agent, or stochastic tasks; those require task-specific metrics/evaluators.
 */
export const EVALUATION_SUITE_SCHEMA_VERSION = 1 as const;
/** Macro precision uses zero_division=0; recall/F1 are unavailable when a class has no evaluated support. */
export const CLASSIFICATION_EVALUATOR_VERSION = "classification-macro-zero-v1" as const;
export const EVALUATION_SUITE_CASE_LIMIT = 1_000;

export const CLASSIFICATION_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"] as const;
export type ClassificationMetric = (typeof CLASSIFICATION_METRICS)[number];

export type EvaluationSuiteCase = Readonly<{
  case_id: string;
  expected: string;
}>;

export type EvaluationSuite = Readonly<{
  schema_version: typeof EVALUATION_SUITE_SCHEMA_VERSION;
  suite_id: string;
  suite_version: number;
  task: "classification";
  evaluator_version: typeof CLASSIFICATION_EVALUATOR_VERSION;
  dataset_version: string;
  class_labels: readonly string[];
  metrics: readonly ClassificationMetric[];
  cases: readonly EvaluationSuiteCase[];
}>;

export type EvaluationCaseStatus = "evaluated" | "failed" | "skipped" | "unsupported" | "unevaluated";
export type EvaluationRunCase = Readonly<{
  case_id: string;
  status: EvaluationCaseStatus;
  actual?: string;
  reason?: string;
}>;

export type EvaluationRun = Readonly<{
  suite_id: string;
  suite_version: number;
  evaluator_version: typeof CLASSIFICATION_EVALUATOR_VERSION;
  run_id: string;
  cases: readonly EvaluationRunCase[];
}>;

export type EvaluationMetricValue = Readonly<{ value: number | null; unavailable_reason: string | null }>;
export type EvaluationSummary = Readonly<{
  status: "complete" | "partial" | "insufficient-data";
  total_cases: number;
  evaluated_cases: number;
  failed_cases: number;
  skipped_cases: number;
  unsupported_cases: number;
  unevaluated_cases: number;
  coverage: number | null;
  metrics: Readonly<Record<ClassificationMetric, EvaluationMetricValue>>;
  confusion_matrix: readonly (readonly number[])[] | null;
}>;

export type EvaluationRunComparison = Readonly<{
  /** The run results use the same immutable suite contract, independent of measured coverage. */
  compatible: boolean;
  /** Metric deltas are meaningful only when both runs measured the same case IDs. */
  comparable: boolean;
  reason: string | null;
  baseline_coverage: number | null;
  candidate_coverage: number | null;
  baseline_measured_cases: number;
  candidate_measured_cases: number;
  paired_measured_cases: number;
  metrics: readonly Readonly<{
    name: ClassificationMetric;
    baseline: number | null;
    candidate: number | null;
    delta: number | null;
  }>[];
}>;

export type RegressionGate = Readonly<{
  metric: ClassificationMetric;
  direction: "higher-is-better" | "lower-is-better";
  maximum_regression: number;
  minimum_coverage: number;
}>;

export type RegressionGateResult = Readonly<{
  status: "pass" | "fail" | "insufficient-data";
  reason: string;
  metric: ClassificationMetric;
  baseline_value: number | null;
  candidate_value: number | null;
  delta: number | null;
  regression: number | null;
  baseline_coverage: number | null;
  candidate_coverage: number | null;
}>;

const isRecord = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value);
const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const isBoundedString = (value: unknown, maximum: number): value is string => typeof value === "string" && value.length > 0 && value.length <= maximum;
const unique = <T>(values: readonly T[]) => new Set(values).size === values.length;
const isMetric = (value: unknown): value is ClassificationMetric => CLASSIFICATION_METRICS.includes(value as ClassificationMetric);
const freezeDeep = <T>(value: T): T => {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value as Record<string, unknown>)) freezeDeep(child);
  }
  return value;
};

function hasExactKeys(value: Record<string, unknown>, keys: readonly string[]) {
  const actual = Object.keys(value).sort();
  const expected = [...keys].sort();
  return actual.length === expected.length && actual.every((key, index) => key === expected[index]);
}

/** Validate, copy and deeply freeze a versioned classification suite. */
export function createEvaluationSuite(input: unknown): EvaluationSuite {
  if (!isRecord(input) || !hasExactKeys(input, ["schema_version", "suite_id", "suite_version", "task", "evaluator_version", "dataset_version", "class_labels", "metrics", "cases"])
    || input.schema_version !== EVALUATION_SUITE_SCHEMA_VERSION
    || !isBoundedString(input.suite_id, 128)
    || !Number.isSafeInteger(input.suite_version) || (input.suite_version as number) < 1
    || input.task !== "classification"
    || input.evaluator_version !== CLASSIFICATION_EVALUATOR_VERSION
    || !isBoundedString(input.dataset_version, 128)
    || !Array.isArray(input.class_labels) || input.class_labels.length < 2 || input.class_labels.length > 32
    || input.class_labels.some((label) => !isBoundedString(label, 128))
    || !unique(input.class_labels as string[])
    || !Array.isArray(input.metrics) || input.metrics.length < 1 || input.metrics.length > CLASSIFICATION_METRICS.length
    || input.metrics.some((metric) => !isMetric(metric)) || !unique(input.metrics as ClassificationMetric[])
    || !Array.isArray(input.cases) || input.cases.length < 1 || input.cases.length > EVALUATION_SUITE_CASE_LIMIT) {
    throw new Error("Evaluation suite does not match the bounded classification suite schema.");
  }
  const classes = input.class_labels as string[];
  const cases = input.cases.map((item): EvaluationSuiteCase => {
    if (!isRecord(item) || !hasExactKeys(item, ["case_id", "expected"]) || !isBoundedString(item.case_id, 256)
      || !isBoundedString(item.expected, 128) || !classes.includes(item.expected)) {
      throw new Error("Evaluation suite case has an invalid ID or expected class.");
    }
    return { case_id: item.case_id, expected: item.expected };
  });
  if (!unique(cases.map((item) => item.case_id))) throw new Error("Evaluation suite case IDs must be unique and ordered exactly once.");
  return freezeDeep({
    schema_version: EVALUATION_SUITE_SCHEMA_VERSION,
    suite_id: input.suite_id,
    suite_version: input.suite_version as number,
    task: "classification",
    evaluator_version: CLASSIFICATION_EVALUATOR_VERSION,
    dataset_version: input.dataset_version,
    class_labels: [...classes],
    metrics: [...input.metrics] as ClassificationMetric[],
    cases,
  });
}

/** Validate, copy and deeply freeze results in the suite's exact case order. */
export function createEvaluationRun(suite: EvaluationSuite, input: unknown): EvaluationRun {
  if (!isRecord(input) || !hasExactKeys(input, ["suite_id", "suite_version", "evaluator_version", "run_id", "cases"])
    || input.suite_id !== suite.suite_id || input.suite_version !== suite.suite_version
    || input.evaluator_version !== suite.evaluator_version || !isBoundedString(input.run_id, 128)
    || !Array.isArray(input.cases) || input.cases.length !== suite.cases.length) {
    throw new Error("Evaluation run does not match its suite identity or case count.");
  }
  const cases = input.cases.map((item, index): EvaluationRunCase => {
    if (!isRecord(item) || !["case_id", "status"].every((key) => key in item)
      || Object.keys(item).some((key) => !["case_id", "status", "actual", "reason"].includes(key))
      || item.case_id !== suite.cases[index].case_id
      || !["evaluated", "failed", "skipped", "unsupported", "unevaluated"].includes(String(item.status))) {
      throw new Error("Evaluation run cases must preserve the suite's exact ordered case IDs and known statuses.");
    }
    const status = item.status as EvaluationCaseStatus;
    if (status === "evaluated") {
      if (!isBoundedString(item.actual, 128) || !suite.class_labels.includes(item.actual)) throw new Error("Evaluated cases require a known actual class label.");
      if (item.reason !== undefined) throw new Error("Evaluated cases cannot contain an unavailable reason.");
      return { case_id: item.case_id as string, status, actual: item.actual };
    }
    if (item.actual !== undefined || !isBoundedString(item.reason, 500)) throw new Error("Non-evaluated cases require a reason and cannot contain an actual class.");
    return { case_id: item.case_id as string, status, reason: item.reason };
  });
  return freezeDeep({ suite_id: suite.suite_id, suite_version: suite.suite_version, evaluator_version: suite.evaluator_version, run_id: input.run_id, cases });
}

export function evaluationSuiteCompatibilityKey(suite: EvaluationSuite): string {
  return JSON.stringify({
    schema_version: suite.schema_version,
    suite_id: suite.suite_id,
    suite_version: suite.suite_version,
    task: suite.task,
    evaluator_version: suite.evaluator_version,
    dataset_version: suite.dataset_version,
    class_labels: suite.class_labels,
    metrics: suite.metrics,
    cases: suite.cases,
  });
}

export function deriveEvaluationSummary(suite: EvaluationSuite, run: EvaluationRun): EvaluationSummary {
  assertRunMatchesSuite(suite, run);
  const counts = { evaluated: 0, failed: 0, skipped: 0, unsupported: 0, unevaluated: 0 };
  const matrix = suite.class_labels.map(() => suite.class_labels.map(() => 0));
  const expectedById = new Map(suite.cases.map((item) => [item.case_id, item.expected]));
  for (const item of run.cases) {
    counts[item.status]++;
    if (item.status === "evaluated") matrix[suite.class_labels.indexOf(expectedById.get(item.case_id)!)] [suite.class_labels.indexOf(item.actual!)]++;
  }
  const n = counts.evaluated;
  const unavailable = (reason: string): EvaluationMetricValue => ({ value: null, unavailable_reason: reason });
  const measured = (value: number): EvaluationMetricValue => ({ value, unavailable_reason: null });
  const accuracy = n ? measured(matrix.reduce((sum, row, index) => sum + row[index], 0) / n) : unavailable("No cases have measured outcomes.");
  const classValues = suite.class_labels.map((_, index) => {
    const tp = matrix[index][index];
    const fp = matrix.reduce((sum, row, rowIndex) => sum + (rowIndex === index ? 0 : row[index]), 0);
    const fn = matrix[index].reduce((sum, value, colIndex) => sum + (colIndex === index ? 0 : value), 0);
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : null;
    const f1 = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : null;
    return { precision, recall, f1 };
  });
  const meanDefined = (select: (value: typeof classValues[number]) => number | null, name: string): EvaluationMetricValue => {
    const values = classValues.map(select);
    return values.every((value): value is number => value !== null)
      ? measured(values.reduce((sum, value) => sum + value, 0) / values.length)
      : unavailable(`Macro ${name} requires a defined value for every suite class in evaluated cases.`);
  };
  const allMetrics: Record<ClassificationMetric, EvaluationMetricValue> = {
    accuracy,
    macro_precision: meanDefined((value) => value.precision, "precision"),
    macro_recall: meanDefined((value) => value.recall, "recall"),
    macro_f1: meanDefined((value) => value.f1, "F1"),
  };
  const metrics = Object.fromEntries(CLASSIFICATION_METRICS.map((name) => [name, suite.metrics.includes(name) ? allMetrics[name] : unavailable("Metric was not requested by this suite.")])) as Record<ClassificationMetric, EvaluationMetricValue>;
  const total = run.cases.length;
  const status = n === 0 ? "insufficient-data" : n === total ? "complete" : "partial";
  return freezeDeep({
    status, total_cases: total, evaluated_cases: n,
    failed_cases: counts.failed, skipped_cases: counts.skipped, unsupported_cases: counts.unsupported, unevaluated_cases: counts.unevaluated,
    coverage: total ? n / total : null, metrics, confusion_matrix: n ? matrix : null,
  });
}

export function compareEvaluationRuns(baselineSuite: EvaluationSuite, baseline: EvaluationRun, candidateSuite: EvaluationSuite, candidate: EvaluationRun): EvaluationRunComparison {
  assertRunMatchesSuite(baselineSuite, baseline);
  assertRunMatchesSuite(candidateSuite, candidate);
  const beforeSummary = deriveEvaluationSummary(baselineSuite, baseline);
  const afterSummary = deriveEvaluationSummary(candidateSuite, candidate);
  const baselineMeasured = new Set(baseline.cases.filter(({ status }) => status === "evaluated").map(({ case_id }) => case_id));
  const candidateMeasured = new Set(candidate.cases.filter(({ status }) => status === "evaluated").map(({ case_id }) => case_id));
  if (evaluationSuiteCompatibilityKey(baselineSuite) !== evaluationSuiteCompatibilityKey(candidateSuite)
    || baseline.evaluator_version !== candidate.evaluator_version) {
    return {
      compatible: false, comparable: false,
      reason: "Evaluation suite version, evaluator, or exact ordered case IDs differ.",
      baseline_coverage: beforeSummary.coverage, candidate_coverage: afterSummary.coverage,
      baseline_measured_cases: baselineMeasured.size, candidate_measured_cases: candidateMeasured.size, paired_measured_cases: 0,
      metrics: [],
    };
  }
  const before = beforeSummary.metrics;
  const after = afterSummary.metrics;
  const pairedMeasured = [...baselineMeasured].filter((caseId) => candidateMeasured.has(caseId)).length;
  const sameMeasuredCases = baselineMeasured.size === candidateMeasured.size && pairedMeasured === baselineMeasured.size;
  const metrics = baselineSuite.metrics.map((name) => {
    const left = before[name].value;
    const right = after[name].value;
    return { name, baseline: left, candidate: right, delta: sameMeasuredCases && left !== null && right !== null ? right - left : null };
  });
  return {
    compatible: true,
    comparable: sameMeasuredCases,
    reason: sameMeasuredCases ? null : "Runs use the same suite but measured different case IDs; metric values are shown separately and deltas are unavailable.",
    baseline_coverage: beforeSummary.coverage,
    candidate_coverage: afterSummary.coverage,
    baseline_measured_cases: baselineMeasured.size,
    candidate_measured_cases: candidateMeasured.size,
    paired_measured_cases: pairedMeasured,
    metrics,
  };
}

export function evaluateRegressionGate(suite: EvaluationSuite, baseline: EvaluationRun, candidate: EvaluationRun, gate: RegressionGate): RegressionGateResult {
  if (!isMetric(gate.metric) || !suite.metrics.includes(gate.metric)
    || !["higher-is-better", "lower-is-better"].includes(gate.direction)
    || !isFiniteNumber(gate.maximum_regression) || gate.maximum_regression < 0
    || !isFiniteNumber(gate.minimum_coverage) || gate.minimum_coverage < 0 || gate.minimum_coverage > 1) {
    throw new Error("Regression gate settings are outside the supported metric and bound schema.");
  }
  assertRunMatchesSuite(suite, baseline);
  assertRunMatchesSuite(suite, candidate);
  const before = deriveEvaluationSummary(suite, baseline);
  const after = deriveEvaluationSummary(suite, candidate);
  const baselineValue = before.metrics[gate.metric].value;
  const candidateValue = after.metrics[gate.metric].value;
  const coverageEnough = before.coverage !== null && after.coverage !== null
    && before.coverage >= gate.minimum_coverage && after.coverage >= gate.minimum_coverage;
  const sameMeasuredCases = baseline.cases.every((item, index) =>
    (item.status === "evaluated") === (candidate.cases[index].status === "evaluated"));
  // Do not present a comparative delta as gate evidence when either run fails
  // the configured coverage threshold or the runs measured different rows.
  const comparable = coverageEnough && sameMeasuredCases;
  const delta = comparable && baselineValue !== null && candidateValue !== null ? candidateValue - baselineValue : null;
  const regression = delta === null ? null : gate.direction === "higher-is-better" ? -delta : delta;
  const enoughData = coverageEnough && regression !== null;
  return {
    status: !enoughData ? "insufficient-data" : regression! <= gate.maximum_regression ? "pass" : "fail",
    reason: !coverageEnough ? "Baseline and candidate must both meet the configured minimum measured-case coverage."
      : !sameMeasuredCases ? "Baseline and candidate must measure the same case IDs for a comparable regression gate."
      : regression === null ? "The requested metric is unavailable for baseline or candidate; missing values are not pass results."
        : regression <= gate.maximum_regression ? "Observed regression is within the configured tolerance." : "Observed regression exceeds the configured tolerance.",
    metric: gate.metric, baseline_value: baselineValue, candidate_value: candidateValue, delta, regression,
    baseline_coverage: before.coverage, candidate_coverage: after.coverage,
  };
}

function assertRunMatchesSuite(suite: EvaluationSuite, run: EvaluationRun) {
  if (suite.suite_id !== run.suite_id || suite.suite_version !== run.suite_version || suite.evaluator_version !== run.evaluator_version
    || suite.cases.length !== run.cases.length
    || suite.cases.some((item, index) => item.case_id !== run.cases[index]?.case_id)) {
    throw new Error("Evaluation run does not match this suite version and exact ordered case IDs.");
  }
}
