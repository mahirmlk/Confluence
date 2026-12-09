"use client";

import { validateModelAutopsyArtifactPayload, type ModelAutopsyArtifactPayload } from "@/lib/compute/model-autopsy-artifact";
import {
  CLASSIFICATION_EVALUATOR_VERSION,
  createEvaluationRun,
  createEvaluationSuite,
  deriveEvaluationSummary,
  type EvaluationSummary,
} from "@/lib/compute/evaluation-suite";

const RATE = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
const NUMBER = new Intl.NumberFormat("en-US", { maximumFractionDigits: 4 });

function rate(value: number) { return RATE.format(value); }
function numeric(value: number | null) { return value === null ? "unavailable" : NUMBER.format(value); }
type RecordedHoldoutCase = {
  sample_id: number;
  expected_class: number;
  predicted_class: number;
  probabilities: Array<{ class_label: number; probability: number }> | null;
};
function isRecordedHoldoutCase(value: unknown): value is RecordedHoldoutCase {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const item = value as Record<string, unknown>;
  return Number.isInteger(item.sample_id) && Number.isInteger(item.expected_class) && Number.isInteger(item.predicted_class)
    && (item.probabilities === null || (Array.isArray(item.probabilities) && item.probabilities.every((entry) => {
      if (typeof entry !== "object" || entry === null || Array.isArray(entry)) return false;
      const probability = entry as Record<string, unknown>;
      return Number.isInteger(probability.class_label) && typeof probability.probability === "number" && Number.isFinite(probability.probability);
    })));
}

/** Renders validated, saved Autopsy evidence. This view never invokes a compute engine. */
function deriveAutopsyEvaluation(payload: ModelAutopsyArtifactPayload, runId: string): EvaluationSummary {
  const { config, result } = payload;
  const ledger = result.cases;
  if (!ledger || ledger.length !== config.source.holdoutRowIds.length
    || ledger.some((item, index) => item.sample_id !== result.split.holdout_sample_ids[index])) {
    throw new Error("The saved case ledger is absent or does not match the ordered holdout split.");
  }
  const suite = createEvaluationSuite({
    schema_version: 1,
    suite_id: `model-autopsy:${config.source.fingerprint}`,
    suite_version: 1,
    task: "classification",
    evaluator_version: CLASSIFICATION_EVALUATOR_VERSION,
    dataset_version: config.source.fingerprint,
    class_labels: config.source.classNames,
    metrics: ["accuracy", "macro_precision", "macro_recall", "macro_f1"],
    cases: ledger.map((item, index) => ({
      case_id: config.source.holdoutRowIds[index],
      expected: config.source.classNames[item.expected_class],
    })),
  });
  const run = createEvaluationRun(suite, {
    suite_id: suite.suite_id,
    suite_version: suite.suite_version,
    evaluator_version: suite.evaluator_version,
    run_id: runId,
    cases: ledger.map((item, index) => ({
      case_id: suite.cases[index].case_id,
      status: "evaluated",
      actual: config.source.classNames[item.predicted_class],
    })),
  });
  return deriveEvaluationSummary(suite, run);
}

function formatCoverage(value: number | null) { return value === null ? "undefined" : RATE.format(value); }

export function SavedModelAutopsyReplay({ payload: value, runId }: { payload: unknown; runId: string }) {
  if (!validateModelAutopsyArtifactPayload(value)) {
    return <div className="mt-2 rounded border border-border p-2" role="alert">
      <p className="text-xs font-semibold">Model Autopsy replay unavailable</p>
      <p className="text-[10px] text-muted-foreground">This payload does not match the validated saved Autopsy contract. It was not executed.</p>
      <details className="mt-2"><summary className="cursor-pointer text-[10px]">Inspect raw payload</summary><pre className="mt-1 max-h-80 overflow-auto whitespace-pre-wrap break-words text-[10px] leading-4">{JSON.stringify(value, null, 2)}</pre></details>
    </div>;
  }

  const payload: ModelAutopsyArtifactPayload = value;
  const { config, result } = payload;
  const labels = config.source.classNames;
  const caseLedgerValue = (result as ModelAutopsyArtifactPayload["result"] & { cases?: unknown }).cases;
  const caseLedger = Array.isArray(caseLedgerValue) && caseLedgerValue.every(isRecordedHoldoutCase) ? caseLedgerValue : null;
  const className = (classId: number) => labels[classId] ?? `class ${classId}`;
  let evaluationSummary: EvaluationSummary | null = null;
  let evaluationError = "";
  if (caseLedgerValue !== undefined) {
    try { evaluationSummary = deriveAutopsyEvaluation(payload, runId); }
    catch (cause) { evaluationError = cause instanceof Error ? cause.message : "The recorded cases do not match the evaluation contract."; }
  }
  const summary = evaluationSummary;

  return <article className="mt-2 space-y-3 rounded border border-border p-2" aria-label="Recorded Model Autopsy replay">
    <div>
      <p className="text-[10px] font-semibold">Recorded Model Autopsy · no model inference ran</p>
      <p className="text-[10px] text-muted-foreground">Read-only evidence from {result.provenance.model_class} on {config.source.label}. This unsigned record is not recomputed from source rows; it does not authenticate its producer.</p>
      <p className="mt-1 text-[10px] text-muted-foreground">{config.role === "candidate" ? `Candidate linked to baseline run ${config.parentRunId}.` : "Baseline run."} Evaluator: <code>{config.evaluatorId}</code></p>
    </div>

    <section aria-labelledby="autopsy-replay-metrics" className="space-y-1">
      <h4 id="autopsy-replay-metrics" className="text-[10px] font-semibold">Recorded held-out metrics</h4>
      <p className="text-[10px]">Accuracy {rate(result.metrics.accuracy)} · balanced accuracy {rate(result.metrics.balanced_accuracy)} · errors {result.metrics.errors}/{result.metrics.total}</p>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-[10px]">
          <caption className="sr-only">Recorded confusion matrix; rows are actual classes and columns are predicted classes.</caption>
          <thead><tr><th scope="col" className="border border-border p-1">Actual ↓ / Predicted →</th>{labels.map((label, index) => <th scope="col" key={index} className="border border-border p-1">{label}</th>)}</tr></thead>
          <tbody>{result.metrics.confusion_matrix.map((row, rowIndex) => <tr key={rowIndex}><th scope="row" className="border border-border p-1">{labels[rowIndex]}</th>{row.map((count, columnIndex) => <td key={columnIndex} className="border border-border p-1">{count}</td>)}</tr>)}</tbody>
        </table>
      </div>
      <p className="text-[10px] text-muted-foreground">Per-class precision, recall, F1 and support are recorded values.</p>
      <ul className="grid gap-1 sm:grid-cols-2">{result.metrics.per_class.map((item, index) => <li key={index} className="rounded bg-muted/40 p-1.5 text-[10px]">{labels[index]} · precision {rate(item.precision)} · recall {rate(item.recall)} · F1 {rate(item.f1)} · support {item.support}</li>)}</ul>
      <p className="text-[10px] text-muted-foreground">Split: stratified random holdout · train {result.split.train_size} · holdout {result.split.test_size} · seed {result.split.random_state}. Ordered holdout IDs are retained in the artifact.</p>
    </section>

    <section className="space-y-2 rounded border border-border p-2" aria-label="Recorded Evaluation Studio summary">
      <div>
        <h4 className="text-[10px] font-semibold">Evaluation Studio summary · read-only</h4>
        <p className="text-[10px] text-muted-foreground">Derived from the saved source fingerprint, ordered holdout row IDs, class labels and recorded outcomes. No model inference ran; metric aggregation uses only the recorded labels.</p>
      </div>
      {caseLedgerValue === undefined
        ? <p className="text-[10px] text-muted-foreground">Case-level Evaluation Studio summary unavailable: this legacy v1 artifact has no full holdout ledger. The recorded Autopsy metrics above remain available.</p>
        : evaluationError
          ? <p role="alert" className="text-[10px] text-muted-foreground">Case-level Evaluation Studio summary unavailable: {evaluationError} The recorded Autopsy metrics above remain available.</p>
          : summary && <>
            <p className="text-[10px]">Status <strong>{summary.status}</strong> · coverage {formatCoverage(summary.coverage)} · evaluated {summary.evaluated_cases}/{summary.total_cases} · evaluation failures {summary.failed_cases}</p>
            {summary.status === "partial" && <p className="text-[10px] text-muted-foreground">Coverage is partial; metrics use evaluated cases only. Missing cases do not count as successes.</p>}
            {summary.status === "insufficient-data" && <p className="text-[10px] text-muted-foreground">No measured outcomes are available, so metrics are undefined.</p>}
            <p className="text-[10px] font-medium">Requested metrics</p>
            <ul className="grid gap-1 sm:grid-cols-2">{(["accuracy", "macro_precision", "macro_recall", "macro_f1"] as const).map((metric) => {
              const value = summary.metrics[metric];
              return <li key={metric} className="rounded bg-muted/40 p-1.5 text-[10px]"><span className="font-medium">{metric.replaceAll("_", " ")}</span>: {value.value === null ? `undefined · ${value.unavailable_reason ?? "no measured value"}` : rate(value.value)}</li>;
            })}</ul>
            {summary.confusion_matrix
              ? <div className="overflow-x-auto"><table className="w-full border-collapse text-left text-[10px]"><caption className="sr-only">Evaluation summary confusion matrix derived from recorded outcomes; rows are expected classes and columns are predicted classes.</caption><thead><tr><th scope="col" className="border border-border p-1">Expected ↓ / Predicted →</th>{labels.map((label, index) => <th scope="col" key={index} className="border border-border p-1">{label}</th>)}</tr></thead><tbody>{summary.confusion_matrix.map((row, rowIndex) => <tr key={rowIndex}><th scope="row" className="border border-border p-1">{labels[rowIndex]}</th>{row.map((count, columnIndex) => <td key={columnIndex} className="border border-border p-1">{count}</td>)}</tr>)}</tbody></table></div>
              : <p className="text-[10px] text-muted-foreground">Evaluation confusion matrix undefined: no cases have measured outcomes.</p>}
          </>}
    </section>

    {caseLedger && <details className="rounded border border-border p-2">
      <summary className="cursor-pointer text-[10px] font-semibold">Full recorded holdout case ledger · {caseLedger.length} cases · no recomputation</summary>
      <p className="mt-1 text-[10px] text-muted-foreground">Ordered outcomes from the saved holdout; no model inference ran. Sample IDs and statuses are recorded; class probabilities are omitted here when the estimator did not provide them. No feature rows are stored in this ledger.</p>
      <ol className="mt-2 space-y-1">{caseLedger.map((item, index) => {
        const correct = item.expected_class === item.predicted_class;
        return <li key={`${item.sample_id}-${index}`} className="rounded bg-muted/40 p-1.5 text-[10px]">
          <span className="font-medium">Sample {item.sample_id} · {correct ? "correct" : "misclassified"}</span> · expected {className(item.expected_class)} · predicted {className(item.predicted_class)}
          {item.probabilities === null ? <p className="text-muted-foreground">Class probabilities unavailable from this estimator.</p> : <ul className="pl-3 text-muted-foreground">{item.probabilities.map((entry) => <li key={entry.class_label}>{className(entry.class_label)} probability {rate(entry.probability)}</li>)}</ul>}
        </li>;
      })}</ol>
    </details>}

    <section aria-labelledby="autopsy-replay-failures" className="space-y-2">
      <h4 id="autopsy-replay-failures" className="text-[10px] font-semibold">Recorded failure cases · {result.returned_failure_count} shown of {result.failure_count}{result.truncated ? " (truncated)" : ""}</h4>
      {result.failures.length === 0 ? <p className="text-[10px] text-muted-foreground">No misclassified holdout cases were recorded.</p> : result.failures.map((failure) => <section key={failure.sample_id} className="space-y-2 rounded bg-muted/30 p-2" aria-label={`Failure case ${failure.sample_id}`}>
        <p className="text-[10px] font-medium">Holdout sample {failure.sample_id}{"source_row_id" in failure && failure.source_row_id ? ` · source row ${failure.source_row_id}` : ""} · expected {labels[failure.expected_class]} · predicted {labels[failure.predicted_class]}</p>
        <p className="text-[10px] text-muted-foreground">Predicted probability {numeric(failure.predicted_probability)} · true-class probability {numeric(failure.true_class_probability)} · margin {numeric(failure.margin)}. Raw feature values were omitted from this local artifact.</p>
        <div className="grid gap-2 sm:grid-cols-2">
          <div><p className="text-[10px] font-semibold">Recorded feature range checks</p><ul className="text-[10px]">{failure.features.map((feature) => <li key={feature.name}>{feature.name}: training range [{numeric(feature.train_min)}, {numeric(feature.train_max)}] · {feature.inside_train_range ? "within" : "outside"}</li>)}</ul></div>
          <div><p className="text-[10px] font-semibold">Recorded class probabilities</p>{failure.probabilities.length ? <ul className="text-[10px]">{failure.probabilities.map((item) => <li key={item.class_label}>{labels[item.class_label]}: {rate(item.probability)}</li>)}</ul> : <p className="text-[10px] text-muted-foreground">Unavailable for this estimator.</p>}</div>
        </div>
        <p className="text-[10px] text-muted-foreground">Nearest examples: {failure.neighbors.length ? failure.neighbors.map((neighbor) => `sample ${neighbor.sample_id} (${labels[neighbor.label]}, distance ${numeric(neighbor.distance)})`).join("; ") : "none recorded"}. {failure.neighbor_distance_space}</p>
        {failure.evidence.length > 0 && <div><p className="text-[10px] font-semibold">Recorded evidence</p>{failure.evidence.map((item, index) => <div key={index} className="text-[10px]"><p>{item.title}</p><ul className="list-disc pl-4">{item.items.map((text, itemIndex) => <li key={itemIndex}>{text}</li>)}</ul><p className="text-muted-foreground">{item.note}</p></div>)}</div>}
        <div><p className="text-[10px] font-semibold">Measured observations</p>{failure.observations.length ? <ul className="list-disc pl-4 text-[10px]">{failure.observations.map((item, index) => <li key={index}><span className="font-medium">{item.label}:</span> {item.detail}</li>)}</ul> : <p className="text-[10px] text-muted-foreground">None recorded.</p>}</div>
        <div><p className="text-[10px] font-semibold">Hypotheses · possible explanations, not causal findings</p>{failure.hypotheses.length ? <ul className="list-disc pl-4 text-[10px]">{failure.hypotheses.map((item, index) => <li key={index}>{item.statement} <span className="text-muted-foreground">Basis: {item.basis}</span>{item.evidence.length > 0 && <ul className="list-[circle] pl-4">{item.evidence.map((evidence, evidenceIndex) => <li key={evidenceIndex}>{evidence}</li>)}</ul>}</li>)}</ul> : <p className="text-[10px] text-muted-foreground">None recorded.</p>}</div>
        <div><p className="text-[10px] font-semibold">Proposed test · not run</p>{failure.proposed_test ? <div className="text-[10px]"><p>{failure.proposed_test.description}</p><p>{failure.proposed_test.parameter}: {numeric(failure.proposed_test.baseline_value)} → {numeric(failure.proposed_test.candidate_value)}</p><p className="text-muted-foreground">Rationale: {failure.proposed_test.rationale}</p>{failure.proposed_test.limitations.length > 0 && <p className="text-muted-foreground">Limitations: {failure.proposed_test.limitations.join("; ")}</p>}</div> : <p className="text-[10px] text-muted-foreground">{failure.proposed_test_unavailable_reason ?? "No proposed test was recorded."}</p>}</div>
      </section>)}
    </section>

    {result.limitations.length > 0 && <section><h4 className="text-[10px] font-semibold">Recorded limitations</h4><ul className="list-disc pl-4 text-[10px]">{result.limitations.map((item, index) => <li key={index}>{item}</li>)}</ul></section>}
    <details><summary className="cursor-pointer text-[10px]">Inspect raw saved payload</summary><pre className="mt-1 max-h-80 overflow-auto whitespace-pre-wrap break-words text-[10px] leading-4">{JSON.stringify(payload, null, 2)}</pre></details>
  </article>;
}
