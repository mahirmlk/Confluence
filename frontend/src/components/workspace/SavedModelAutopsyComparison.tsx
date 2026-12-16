"use client";

import {
  adaptModelAutopsyEvaluation,
  compareModelAutopsyEvaluations,
  type ModelAutopsyEvaluation,
} from "@confluence/compute-core/model-autopsy-evaluation";
import { validateModelAutopsyArtifactPayload } from "@confluence/compute-core/model-autopsy-artifact";
import type { RunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";

type SavedAutopsyReference = { envelope: RunArtifactEnvelope; title: string };
const PERCENT = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1, signDisplay: "always" });

function formatMetric(value: number | null) { return value === null ? "undefined" : new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 }).format(value); }
function formatDelta(value: number | null) { return value === null ? "undefined" : PERCENT.format(value); }
function formatCoverage(value: number | null) { return value === null ? "undefined" : new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 }).format(value); }

function adapt(reference: SavedAutopsyReference): ModelAutopsyEvaluation {
  const payload = reference.envelope.payload;
  if (!validateModelAutopsyArtifactPayload(payload)) {
    return { available: false, reason: "The selected artifact does not match the validated Model Autopsy payload contract." };
  }
  return adaptModelAutopsyEvaluation(payload, reference.envelope.run_id);
}

/** Compare recorded holdout outcomes only; this view never runs inference or reads feature rows. */
export function SavedModelAutopsyComparison({ baseline, candidate }: { baseline: SavedAutopsyReference; candidate: SavedAutopsyReference }) {
  const before = adapt(baseline);
  const after = adapt(candidate);
  const comparison = before.available && after.available
    ? compareModelAutopsyEvaluations(
      { envelope: baseline.envelope },
      { envelope: candidate.envelope },
    )
    : {
      compatible: false,
      comparable: false,
      reason: !before.available ? `Baseline: ${before.reason}` : `Candidate: ${after.available ? "evaluation unavailable" : after.reason}`,
      baseline_coverage: null,
      candidate_coverage: null,
      baseline_measured_cases: 0,
      candidate_measured_cases: 0,
      paired_measured_cases: 0,
      metrics: [],
    };

  return <section className="mt-3 rounded border border-border p-2" aria-label="Saved Model Autopsy case comparison">
    <h3 className="text-xs font-semibold">Evaluation case comparison</h3>
    <p className="mt-1 text-[10px] text-muted-foreground">This adds ordered case details beneath the aggregate metrics above. Saved baseline and candidate outcomes use the same classification evaluator. No inference ran, and this view does not include feature rows.</p>
    {!comparison.compatible || !before.available || !after.available
      ? <p className="mt-2 text-[10px] text-muted-foreground">Comparison unavailable: {comparison.reason ?? "The saved evaluations are incompatible."}</p>
      : <>
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {[{ title: `Baseline · ${baseline.title}`, evaluation: before }, { title: `Candidate · ${candidate.title}`, evaluation: after }].map(({ title, evaluation }) => evaluation.available && <div key={title} className="rounded bg-muted/40 p-2 text-[10px]">
            <p className="font-medium">{title}</p>
            <p>Status {evaluation.summary.status} · coverage {evaluation.summary.coverage === null ? "undefined" : formatMetric(evaluation.summary.coverage)} · evaluated {evaluation.summary.evaluated_cases}/{evaluation.summary.total_cases} · evaluation failures {evaluation.summary.failed_cases}</p>
          </div>)}
        </div>
        {comparison.compatible && !comparison.comparable && <p className="mt-2 rounded bg-muted/40 p-2 text-[10px] text-muted-foreground" role="status">
          {comparison.reason} Paired evaluated cases: {comparison.paired_measured_cases}. Baseline measured {comparison.baseline_measured_cases}/{before.summary.total_cases} ({formatCoverage(comparison.baseline_coverage)} coverage); candidate measured {comparison.candidate_measured_cases}/{after.summary.total_cases} ({formatCoverage(comparison.candidate_coverage)} coverage). Aggregate values remain separate; no Δ is reported for unpaired cases.
        </p>}
        {(before.summary.status === "partial" || after.summary.status === "partial") && <p className="mt-2 text-[10px] text-muted-foreground">Coverage is partial; each metric uses evaluated cases only. Missing outcomes are not counted as successes.</p>}
        <div className="mt-2">
          <h4 className="text-[10px] font-semibold">Same-suite Evaluation Studio metric deltas</h4>
          <div className="mt-1 grid gap-1 sm:grid-cols-2">{comparison.metrics.map((metric) => <p key={metric.name} className="rounded bg-muted/40 p-1.5 text-[10px]">
            <span className="font-medium">{metric.name.replaceAll("_", " ")}</span><br />Baseline {formatMetric(metric.baseline)} → candidate {formatMetric(metric.candidate)} · Δ {comparison.comparable ? formatDelta(metric.delta) : "withheld / not comparable"}
            {(metric.baseline === null || metric.candidate === null) && <span className="block text-muted-foreground">Undefined metrics stay unavailable; no missing value is treated as zero.</span>}
          </p>)}</div>
        </div>
        <details className="mt-2">
          <summary className="cursor-pointer text-[10px] font-semibold">Compare ordered cases · {before.suite.cases.length} source holdout rows</summary>
          <p className="mt-1 text-[10px] text-muted-foreground">Exact source row IDs and recorded labels are shown. “Outcome changed” means the predicted class differs between these two saved runs; this is descriptive, not a significance claim.</p>
          <div className="mt-1 max-h-80 overflow-auto">
            <table className="w-full border-collapse text-left text-[10px]">
              <caption className="sr-only">Comparison of saved expected and predicted classes for each exact source holdout row ID.</caption>
              <thead><tr><th scope="col" className="border border-border p-1">Source holdout row ID</th><th scope="col" className="border border-border p-1">Expected</th><th scope="col" className="border border-border p-1">Baseline prediction</th><th scope="col" className="border border-border p-1">Candidate prediction</th><th scope="col" className="border border-border p-1">Outcome changed</th></tr></thead>
              <tbody>{before.suite.cases.map((item, index) => {
                const left = before.run.cases[index];
                const right = after.run.cases[index];
                const leftPrediction = left.status === "evaluated" ? left.actual : "unavailable";
                const rightPrediction = right.status === "evaluated" ? right.actual : "unavailable";
                return <tr key={item.case_id}>
                  <th scope="row" className="border border-border p-1 font-mono">{item.case_id}</th>
                  <td className="border border-border p-1">{item.expected}</td>
                  <td className="border border-border p-1">{leftPrediction}</td>
                  <td className="border border-border p-1">{rightPrediction}</td>
                  <td className="border border-border p-1">{leftPrediction === rightPrediction ? "No" : "Yes"}</td>
                </tr>;
              })}</tbody>
            </table>
          </div>
        </details>
      </>}
  </section>;
}
