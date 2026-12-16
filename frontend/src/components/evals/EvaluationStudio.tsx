"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  listGuestLabArtifacts,
  type GuestLabArtifactRecord,
} from "@confluence/storage-core/guest-runs";
import type { ModelAutopsyArtifactPayload } from "@confluence/compute-core/model-autopsy-artifact";
import {
  adaptModelAutopsyEvaluation,
  compareModelAutopsyEvaluations,
  type ModelAutopsyEvaluation,
} from "@confluence/compute-core/model-autopsy-evaluation";
import {
  evaluateRegressionGate,
  type ClassificationMetric,
  type RegressionGateResult,
} from "@confluence/evaluation-core";

type AutopsyEntry = {
  record: GuestLabArtifactRecord;
  evaluation: ModelAutopsyEvaluation;
};

const METRICS: ClassificationMetric[] = ["accuracy", "macro_precision", "macro_recall", "macro_f1"];

export function EvaluationStudio() {
  const [artifacts, setArtifacts] = useState<GuestLabArtifactRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [baselineId, setBaselineId] = useState("");
  const [candidateId, setCandidateId] = useState("");
  const [gateMetric, setGateMetric] = useState<ClassificationMetric>("macro_f1");
  const [maxRegression, setMaxRegression] = useState(0.02);
  const [minCoverage, setMinCoverage] = useState(0.9);

  const reload = useCallback(async () => {
    setLoading(true);
    try {
      const loaded = await listGuestLabArtifacts();
      setArtifacts(loaded);
      setError("");
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Could not read saved lab artifacts from this browser.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void reload(); }, [reload]);

  const autopsyEntries = useMemo<AutopsyEntry[]>(() => artifacts
    .filter((record) => record.module_id === "model-autopsy")
    .map((record) => ({
      record,
      evaluation: adaptModelAutopsyEvaluation(
        record.envelope.payload as unknown as ModelAutopsyArtifactPayload,
        record.envelope.run_id,
      ),
    })), [artifacts]);

  const otherArtifacts = useMemo(
    () => artifacts.filter((record) => record.module_id !== "model-autopsy"),
    [artifacts],
  );

  const selected = autopsyEntries.find((entry) => entry.record.id === selectedId)
    ?? autopsyEntries.find((entry) => entry.evaluation.available)
    ?? autopsyEntries[0]
    ?? null;

  const baselineEntry = autopsyEntries.find((entry) => entry.record.id === baselineId) ?? null;
  const candidateEntry = autopsyEntries.find((entry) => entry.record.id === candidateId) ?? null;

  const comparison = useMemo(() => {
    if (!baselineEntry || !candidateEntry || baselineEntry.record.id === candidateEntry.record.id) return null;
    return compareModelAutopsyEvaluations(
      { envelope: baselineEntry.record.envelope },
      { envelope: candidateEntry.record.envelope },
    );
  }, [baselineEntry, candidateEntry]);

  const gateResult = useMemo<RegressionGateResult | string | null>(() => {
    if (!baselineEntry || !candidateEntry) return null;
    if (!baselineEntry.evaluation.available || !candidateEntry.evaluation.available) {
      return "Both artifacts must adapt to complete case ledgers before a regression gate can run.";
    }
    try {
      return evaluateRegressionGate(
        baselineEntry.evaluation.suite,
        baselineEntry.evaluation.run,
        candidateEntry.evaluation.run,
        {
          metric: gateMetric,
          direction: "higher-is-better",
          maximum_regression: maxRegression,
          minimum_coverage: minCoverage,
        },
      );
    } catch (gateError) {
      return gateError instanceof Error ? gateError.message : "Regression gate could not be evaluated for these runs.";
    }
  }, [baselineEntry, candidateEntry, gateMetric, maxRegression, minCoverage]);

  const failedCases = useMemo(() => {
    if (!selected?.evaluation.available) return [];
    const runById = new Map(selected.evaluation.run.cases.map((item) => [item.case_id, item]));
    return selected.evaluation.suite.cases
      .flatMap((suiteCase) => {
        const runCase = runById.get(suiteCase.case_id);
        if (!runCase || runCase.status !== "evaluated" || runCase.actual === suiteCase.expected) return [];
        return [{ caseId: suiteCase.case_id, expected: suiteCase.expected, actual: runCase.actual }];
      })
      .slice(0, 100);
  }, [selected]);

  return (
    <div className="mx-auto max-w-6xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Evaluation Studio · EVAL-01</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Evidence first, leaderboards never</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Saved Model Autopsy artifacts adapt into versioned classification suites with per-case outcomes. Inspect coverage and macro metrics, drill into failing cases, and gate a candidate against its linked baseline — missing or incomparable evidence is reported as insufficient, never as a pass.
        </p>
        <p className="mt-3">
          <Link href="/app" className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">Open ML lab to save an autopsy</Link>
        </p>
      </header>

      {error && <p className="mt-4 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      <section className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="suites-title">
        <h2 id="suites-title" className="text-xl font-semibold">Saved autopsy evaluations</h2>
        {loading ? (
          <p className="mt-3 text-sm text-muted-foreground" role="status">Reading saved artifacts…</p>
        ) : autopsyEntries.length === 0 ? (
          <p className="mt-3 rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground" role="status">
            No Model Autopsy artifacts saved yet. Run a local classification in the <Link href="/app" className="underline underline-offset-4">ML lab</Link>, open Model Autopsy, and save the baseline/candidate artifacts — they appear here as adapted suites.
          </p>
        ) : (
          <>
            <label className="mt-4 block max-w-md text-sm">
              <span className="text-muted-foreground">Inspect artifact</span>
              <select aria-label="Inspect evaluation artifact" value={selected?.record.id ?? ""} onChange={(event) => setSelectedId(event.target.value)} className="mt-1 w-full rounded-md border border-border bg-background px-2 py-1.5">
                {autopsyEntries.map((entry) => (
                  <option key={entry.record.id} value={entry.record.id}>
                    {entry.record.title} · {new Date(entry.record.created_at).toLocaleDateString()} · {entry.evaluation.available ? "adapted" : "not adaptable"}
                  </option>
                ))}
              </select>
            </label>

            {selected && !selected.evaluation.available && (
              <p className="mt-4 rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-sm" role="alert">
                This artifact cannot be adapted into case-level evaluation: {selected.evaluation.reason} Aggregate-only artifacts are not silently upgraded.
              </p>
            )}

            {selected?.evaluation.available && (
              <div className="mt-5 space-y-4">
                <p className="text-sm text-muted-foreground">
                  Suite <span className="font-mono">{selected.evaluation.suite.suite_id}</span> · evaluator {selected.evaluation.suite.evaluator_version} · status {selected.evaluation.summary.status} · coverage {selected.evaluation.summary.coverage === null ? "unavailable" : `${(selected.evaluation.summary.coverage * 100).toFixed(1)}%`} · {selected.evaluation.summary.evaluated_cases}/{selected.evaluation.summary.total_cases} evaluated · {selected.evaluation.summary.failed_cases} failed
                </p>
                <dl className="grid gap-2 text-sm sm:grid-cols-4">
                  {METRICS.map((metric) => {
                    const value = selected.evaluation.available ? selected.evaluation.summary.metrics[metric] : null;
                    return (
                      <div key={metric} className="rounded-lg border border-border bg-background p-3">
                        <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{metric}</dt>
                        <dd className="mt-1 font-mono text-lg">{value?.value === null || value === null || value === undefined ? "unavailable" : value.value.toFixed(4)}</dd>
                        {value?.unavailable_reason && <dd className="mt-1 text-[11px] text-muted-foreground">{value.unavailable_reason}</dd>}
                      </div>
                    );
                  })}
                </dl>

                <div>
                  <h3 className="text-sm font-semibold">Failing cases ({failedCases.length} shown{selected.evaluation.summary.failed_cases > failedCases.length ? ` of ${selected.evaluation.summary.failed_cases}` : ""})</h3>
                  {failedCases.length === 0 ? (
                    <p className="mt-2 text-sm text-muted-foreground" role="status">No failed evaluated cases in this ledger.</p>
                  ) : (
                    <div className="mt-2 overflow-x-auto rounded-lg border border-border">
                      <table className="w-full min-w-[520px] text-left text-sm">
                        <caption className="sr-only">Failing holdout cases from the selected evaluation</caption>
                        <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Case</th><th className="px-3 py-2">Expected</th><th className="px-3 py-2">Actual</th><th className="px-3 py-2">Inspect</th></tr></thead>
                        <tbody className="divide-y divide-border">
                          {failedCases.map((entry) => (
                            <tr key={entry.caseId}>
                              <th scope="row" className="px-3 py-2 font-mono font-medium">{entry.caseId}</th>
                              <td className="px-3 py-2 font-mono">{entry.expected}</td>
                              <td className="px-3 py-2 font-mono">{entry.actual}</td>
                              <td className="px-3 py-2"><Link href="/app" className="underline underline-offset-4 hover:text-foreground">Open in ML lab →</Link></td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </>
        )}
      </section>

      <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="gate-title">
        <h2 id="gate-title" className="text-xl font-semibold">Regression gate</h2>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          Compare a baseline artifact with its explicitly linked candidate (same source, split and evaluator). The gate passes only with enough measured coverage and a regression within your tolerance — missing metrics are insufficient-data, never passes.
        </p>
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <label className="text-sm">
            <span className="text-muted-foreground">Baseline artifact</span>
            <select aria-label="Gate baseline artifact" value={baselineId} onChange={(event) => setBaselineId(event.target.value)} className="mt-1 block max-w-xs rounded-md border border-border bg-background px-2 py-1.5">
              <option value="">Select baseline</option>
              {autopsyEntries.map((entry) => <option key={entry.record.id} value={entry.record.id}>{entry.record.title}</option>)}
            </select>
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Candidate artifact</span>
            <select aria-label="Gate candidate artifact" value={candidateId} onChange={(event) => setCandidateId(event.target.value)} className="mt-1 block max-w-xs rounded-md border border-border bg-background px-2 py-1.5">
              <option value="">Select candidate</option>
              {autopsyEntries.map((entry) => <option key={entry.record.id} value={entry.record.id}>{entry.record.title}</option>)}
            </select>
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Metric</span>
            <select aria-label="Gate metric" value={gateMetric} onChange={(event) => setGateMetric(event.target.value as ClassificationMetric)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              {METRICS.map((metric) => <option key={metric} value={metric}>{metric}</option>)}
            </select>
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Max regression</span><output className="font-mono">{maxRegression.toFixed(2)}</output></span>
            <input aria-label="Maximum allowed regression" type="range" min={0} max={0.25} step={0.01} value={maxRegression} onChange={(event) => setMaxRegression(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Min coverage</span><output className="font-mono">{Math.round(minCoverage * 100)}%</output></span>
            <input aria-label="Minimum measured coverage" type="range" min={0} max={1} step={0.05} value={minCoverage} onChange={(event) => setMinCoverage(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
          </label>
        </div>

        {comparison && (
          <div className="mt-4 space-y-3" role="status">
            <p className="text-sm">
              {comparison.compatible
                ? `Compatible · ${comparison.paired_measured_cases} paired measured cases · baseline coverage ${comparison.baseline_coverage === null ? "unavailable" : `${(comparison.baseline_coverage * 100).toFixed(1)}%`} → candidate ${comparison.candidate_coverage === null ? "unavailable" : `${(comparison.candidate_coverage * 100).toFixed(1)}%`}`
                : (comparison.reason ?? "Incompatible runs.")}
            </p>
            {comparison.metrics.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[520px] text-left text-sm">
                  <caption className="sr-only">Baseline versus candidate metric deltas</caption>
                  <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Metric</th><th className="px-3 py-2">Baseline</th><th className="px-3 py-2">Candidate</th><th className="px-3 py-2">Delta</th></tr></thead>
                  <tbody className="divide-y divide-border">
                    {comparison.metrics.map((metric) => (
                      <tr key={metric.name}>
                        <th scope="row" className="px-3 py-2 font-medium">{metric.name}</th>
                        <td className="px-3 py-2 font-mono">{metric.baseline === null ? "unavailable" : metric.baseline.toFixed(4)}</td>
                        <td className="px-3 py-2 font-mono">{metric.candidate === null ? "unavailable" : metric.candidate.toFixed(4)}</td>
                        <td className="px-3 py-2 font-mono">{metric.delta === null ? "unavailable" : metric.delta.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {typeof gateResult === "string" && <p className="mt-4 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{gateResult}</p>}
        {gateResult && typeof gateResult === "object" && (
          <p className={`mt-4 rounded border px-3 py-2 text-sm ${gateResult.status === "pass" ? "border-emerald-700/40 bg-emerald-500/10" : gateResult.status === "fail" ? "border-destructive/40 bg-destructive/5" : "border-border bg-secondary/50"}`} role="status">
            <strong>{gateResult.status.toUpperCase()}</strong> · {gateResult.metric}: baseline {gateResult.baseline_value === null ? "unavailable" : gateResult.baseline_value.toFixed(4)} → candidate {gateResult.candidate_value === null ? "unavailable" : gateResult.candidate_value.toFixed(4)} · regression {gateResult.regression === null ? "unavailable" : gateResult.regression.toFixed(4)} (tolerance {maxRegression.toFixed(2)}). {gateResult.reason}
          </p>
        )}
      </section>

      {otherArtifacts.length > 0 && (
        <section className="mt-6 rounded-2xl border border-border bg-card p-5 md:p-7" aria-labelledby="other-title">
          <h2 id="other-title" className="text-lg font-semibold">Other saved lab runs</h2>
          <p className="mt-2 text-sm text-muted-foreground">These modules have no classification suite adapter yet; they are listed for provenance, without fabricated metrics.</p>
          <ul className="mt-3 space-y-2">
            {otherArtifacts.map((record) => (
              <li key={record.id} className="flex flex-wrap justify-between gap-2 rounded-lg border border-border bg-background p-3 text-sm">
                <span><span className="font-medium">{record.title}</span> <span className="text-muted-foreground">· {record.module_id} · {new Date(record.created_at).toLocaleString()}</span></span>
                <span className="font-mono text-xs text-muted-foreground">{record.id.slice(0, 8)}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
