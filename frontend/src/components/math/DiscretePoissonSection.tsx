"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import {
  POISSON_LIMITS,
  type PoissonInspection,
} from "@confluence/math-core/poisson-core";

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPoissonInspection(value: unknown, lambda: number, k: number): value is PoissonInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["lambda", "k", "pmf", "cdfThroughK", "tailAtLeastK", "probabilityExactlyK", "expectedCountPerThousand", "mean", "variance", "stdDev", "modes"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.lambda !== lambda || result.k !== k) return false;
  if (!Array.isArray(result.pmf) || result.pmf.length < k + 1 || !result.pmf.every((entry) => isFiniteNumber(entry) && entry >= 0)) return false;
  const pmf = result.pmf as number[];
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!close(pmf.reduce((sum, entry) => sum + entry, 0), 1)) return false;
  if (!close(result.cdfThroughK, pmf.slice(0, k + 1).reduce((sum, entry) => sum + entry, 0))) return false;
  if (!close(result.tailAtLeastK, Math.max(0, 1 - pmf.slice(0, k).reduce((sum, entry) => sum + entry, 0)))) return false;
  if (!close(result.mean, lambda) || !close(result.variance, lambda)) return false;
  if (!close(result.probabilityExactlyK, pmf[k])) return false;
  return Array.isArray(result.modes) && result.modes.every((mode) => Number.isInteger(mode) && mode >= 0);
}

function NumberMetric({ label, value, description }: { label: string; value: string; description: string }) {
  return (
    <div className="rounded-lg border border-border bg-background p-3">
      <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{label}</dt>
      <dd className="mt-1 font-mono text-lg tabular-nums text-foreground">{value}</dd>
      <p className="mt-1 text-xs leading-5 text-muted-foreground">{description}</p>
    </div>
  );
}

const POISSON_PMF_TEX = "P(X=j) = \\dfrac{e^{-\\lambda}\\,\\lambda^{j}}{j!}";
const POISSON_RECUR_TEX = "\\dfrac{P(X=j+1)}{P(X=j)} = \\dfrac{\\lambda}{j+1}";
const POISSON_MOMENTS_TEX = "\\mathbb{E}[X] = \\lambda,\\qquad \\operatorname{Var}(X) = \\lambda";

type BarGroup = "exact" | "cdf" | "tail";

function PoissonBars({ result, activeGroup, onToggleGroup }: {
  result: PoissonInspection;
  activeGroup: BarGroup | null;
  onToggleGroup: (group: BarGroup) => void;
}) {
  const max = Math.max(...result.pmf);
  const groupOf = (j: number): BarGroup => (j === result.k ? "exact" : j < result.k ? "cdf" : "tail");
  const opacityFor = (group: BarGroup) => (activeGroup === null || activeGroup === group ? 1 : 0.2);
  return (
    <figure aria-labelledby="poisson-pmf-caption">
      <div className="flex h-40 items-end gap-1 rounded-lg border border-border bg-background p-3" role="img" aria-label={`Poisson probability mass function for lambda=${result.lambda}`}>
        {result.pmf.map((probability, j) => (
          <div key={j} className="flex flex-1 flex-col items-center justify-end gap-1" style={{ height: "100%", opacity: opacityFor(groupOf(j)) }}>
            <span className="font-mono text-[9px] tabular-nums text-muted-foreground">{probability >= 0.01 ? probability.toFixed(2) : ""}</span>
            <div
              className={`w-full rounded-t ${j === result.k ? "bg-blue-600" : j < result.k ? "bg-blue-300" : "bg-slate-300 dark:bg-slate-600"}`}
              style={{ height: `${Math.max(probability === 0 ? 2 : 5, (probability / max) * 104)}px` }}
            />
            <span className="text-[10px] text-muted-foreground">{j}</span>
          </div>
        ))}
      </div>
      <figcaption id="poisson-pmf-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>Exact PMF for X ~ Poisson({result.lambda}).</span>
        <button type="button" aria-pressed={activeGroup === "exact"} onClick={() => onToggleGroup("exact")} className={`inline-flex items-center rounded px-1 ${activeGroup === "exact" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />P(X = {result.k})</button>
        <button type="button" aria-pressed={activeGroup === "cdf"} onClick={() => onToggleGroup("cdf")} className={`inline-flex items-center rounded px-1 ${activeGroup === "cdf" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-300" /> ≤ k (CDF)</button>
        <button type="button" aria-pressed={activeGroup === "tail"} onClick={() => onToggleGroup("tail")} className={`inline-flex items-center rounded px-1 ${activeGroup === "tail" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-slate-400" /> &gt; k tail</button>
      </figcaption>
    </figure>
  );
}

export function DiscretePoissonSection() {
  const [lambda, setLambda] = useState(3);
  const [k, setK] = useState(5);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<BarGroup | null>(null);
  const [prediction, setPrediction] = useState<"above" | "below" | "equal" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleGroup = (group: BarGroup) => setActiveGroup((current) => (current === group ? null : group));
  const equationHtml = useMemo(() => ({
    pmf: katex.renderToString(POISSON_PMF_TEX, { throwOnError: false }),
    recur: katex.renderToString(POISSON_RECUR_TEX, { throwOnError: false }),
    moments: katex.renderToString(POISSON_MOMENTS_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<PoissonInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "discrete-poisson": () => new Worker(new URL("./poisson.worker.ts", import.meta.url), { type: "module", name: "confluence-poisson" }),
  });
  const result = computedResult && computedResult.lambda === lambda && computedResult.k === k ? computedResult : null;

  const requestKey = `${lambda}|${k}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [lambdaPart, kPart] = requestKey.split("|").map(Number);
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<PoissonInspection>("discrete-poisson", { lambda: lambdaPart, k: kPart }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "discrete-poisson" || !isPoissonInspection(returned, lambdaPart, kPart)) {
          throw new Error("The local Poisson worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local Poisson calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const challengePassed = Boolean(result && result.tailAtLeastK >= 0.8);
  const actualTailSide: "above" | "below" | "equal" | null = !result ? null
    : result.tailAtLeastK > 0.5 ? "above" : result.tailAtLeastK < 0.5 ? "below" : "equal";
  const predictionPassed = prediction !== null && actualTailSide !== null && prediction === actualTailSide;
  const touch = () => { setChallengeChecked(false); setPredictionChecked(false); };
  const downloadText = (filename: string, text: string, type: string) => {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const exportPython = () => {
    if (!result) return;
    downloadText("poisson-recompute.py", [
      "# Recompute the current Poisson distribution with the standard library and compare.",
      "import math",
      "",
      `lam, k = ${result.lambda}, ${result.k}`,
      "pmf_at = lambda j: math.exp(-lam + j * math.log(lam) - math.lgamma(j + 1))",
      "tail = 1.0 - sum(pmf_at(j) for j in range(k))",
      `print(f"P(X=k)={pmf_at(k):.4f} (lesson computed: ${result.probabilityExactlyK.toFixed(4)})")`,
      `print(f"P(X>=k)={tail:.4f} (lesson computed: ${result.tailAtLeastK.toFixed(4)})")`,
      `print(f"mean={lam:.4f} (lesson computed: {result.mean.toFixed(4)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-4 sm:px-6 lg:px-8">
      <section aria-labelledby="poisson-title">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · counting events</p>
        <h2 id="poisson-title" className="mt-2 text-3xl font-semibold tracking-tight">Poisson: how many events arrive per interval?</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          When events occur independently at a constant average rate λ per interval — calls per hour, arrivals per minute, defects per batch — the count per interval follows the Poisson distribution. The binomial above counts successes in a fixed number of trials; Poisson lets the interval itself define the count, with no upper bound on events.
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="poisson-predict-title">
        <h3 id="poisson-predict-title" className="font-semibold">Predict before you drag</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current settings (λ = {lambda.toFixed(1)}, k = {k}), predict whether the upper tail P(X ≥ k) lies above or below 1/2 — then check against the exact computed value. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Poisson upper tail prediction">
          {(["above", "below", "equal"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "equal" ? "exactly 1/2" : `${option} 1/2`}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualTailSide && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} is ${actualTailSide} 1/2 for λ=${result.lambda}.`
            : `Not this time: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} (${actualTailSide} 1/2). Compare k with the mean λ = ${result.mean.toFixed(2)} first — thresholds beyond the mean lose tail mass fast.`}</p>
        )}
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="poisson-experiment-title">
          <div><h3 id="poisson-experiment-title" className="text-xl font-semibold">Change λ and k</h3><p className="mt-1 text-sm text-muted-foreground">Exact probabilities recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
          <div className="mt-5 space-y-4">
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Average events per interval λ</span><output>{lambda.toFixed(1)}</output></span>
              <input aria-label="Average events per interval lambda" type="range" min={0.1} max={12} step={0.1} value={lambda} onChange={(event) => { setLambda(Number(Number(event.target.value).toFixed(1))); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Threshold k</span><output>{k}</output></span>
              <input aria-label="Threshold k" type="range" min={0} max={24} step={1} value={k} onChange={(event) => { setK(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>
          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h4 className="font-semibold">What to notice</h4>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."
                : `Mean and variance are both λ = ${result.mean.toFixed(2)}, and the most likely count is ${result.modes.join(" or ")}. P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)}: in 1,000 intervals you would expect about ${Math.round(result.tailAtLeastK * 1000)} intervals at or above the threshold (expected value, not a sampled outcome).`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="poisson-evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h3 id="poisson-evidence-title" className="text-xl font-semibold">Exact probabilities</h3>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · recurrence probabilities, no random sampling.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><PoissonBars result={result} activeGroup={activeGroup} onToggleGroup={toggleGroup} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label={`P(X = ${result.k})`} value={result.probabilityExactlyK.toFixed(4)} description={`Expected ${result.expectedCountPerThousand.toFixed(1)} times per 1,000 intervals.`} />
              <NumberMetric label={`P(X ≤ ${result.k})`} value={result.cdfThroughK.toFixed(4)} description="Cumulative probability up to and including k." />
              <NumberMetric label={`P(X ≥ ${result.k})`} value={result.tailAtLeastK.toFixed(4)} description="Upper tail: at least k events in one interval." />
              <NumberMetric label="Mean λ" value={result.mean.toFixed(4)} description="Average events per interval." />
              <NumberMetric label="Variance λ" value={result.variance.toFixed(4)} description={`Standard deviation ${result.stdDev.toFixed(4)} events.`} />
              <NumberMetric label="Mode(s)" value={result.modes.join(" and ")} description="Most likely count(s); two values when λ is an integer." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[520px] text-left text-sm">
                <caption className="sr-only">Full Poisson probability mass function over the displayed support</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Events j</th><th className="px-3 py-2">e<sup>−λ</sup>λʲ/j!</th><th className="px-3 py-2">Cumulative ≤ j</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {result.pmf.map((probability, j) => {
                    const cumulative = result.pmf.slice(0, j + 1).reduce((sum, value) => sum + value, 0);
                    return (
                      <tr key={j} className={j === result.k ? "bg-secondary/70" : undefined}>
                        <th scope="row" className="px-3 py-2 font-medium">{j}</th>
                        <td className="px-3 py-2 font-mono">{probability.toFixed(6)}</td>
                        <td className="px-3 py-2 font-mono">{cumulative.toFixed(6)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Poisson probability" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "discrete-poisson",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "discrete-poisson" },
              config_field: "config",
              payload: { config: { lambda: result.lambda, k: result.k }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="poisson-challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h3 id="poisson-challenge-title" className="mt-1 text-lg font-semibold">Make the upper tail at least 80%</h3>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Starting from λ = 3, k = 5 (tail ≈ 18%), adjust the controls until P(X ≥ k) reaches at least 0.80. Raising λ shifts the whole distribution; lowering k trades rarity for frequency.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} for λ=${result.lambda} (mean ${result.mean.toFixed(2)}).` : `Not yet: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)}. Lower k or raise λ — then check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="Poisson PMF" dangerouslySetInnerHTML={{ __html: equationHtml.pmf }} />, computed by the recurrence <span role="math" aria-label="Poisson PMF recurrence" dangerouslySetInnerHTML={{ __html: equationHtml.recur }} /> starting from e<sup>−λ</sup>, which avoids large factorials. Moments and mode: <span role="math" aria-label="Poisson mean variance and mode" dangerouslySetInnerHTML={{ __html: equationHtml.moments }} /> (two modes when λ is a positive integer).</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): the recurrence, the mean, and the mode</summary>
                <p className="mt-2 text-xs leading-5">
                  The ratio P(X=j+1)/P(X=j) cancels e<sup>−λ</sup> and leaves λ/(j+1) — exact and overflow-friendly. Summing j·P(X=j) and reindexing (j·λʲ/j! = λ·λʲ⁻¹/(j−1)!) gives E[X] = λ, and the same reindexing twice gives Var(X) = λ: for Poisson, spread grows with the mean itself. The PMF rises exactly while the ratio exceeds 1, i.e. while j &lt; λ, so the mode sits at ⌊λ⌋ — with a tie for the neighbouring count when λ is itself an integer.
                </p>
              </details>
              <p>Assumptions: events arrive independently at a constant average rate, and intervals do not overlap in a way that correlates counts. Burstiness, trends, or a rate that changes with time break the Poisson numbers even though the arithmetic is exact — check the setup before quoting a tail probability.</p>
              <p>The support is truncated once terms fall below 10<sup>−15</sup> (λ capped at {POISSON_LIMITS.maxLambda} here so the full table stays readable). Expected counts per 1,000 intervals are expectations, not sampled outcomes.</p>
            </div>
          </details>
        </section>
      </div>
    </div>
  );
}
