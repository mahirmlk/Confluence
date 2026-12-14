"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import {
  BINOMIAL_LIMITS,
  type BinomialInspection,
} from "@confluence/math-core/binomial-core";

type Preset = "binomial-default" | "fair-coin" | "rare-event";

const PRESETS: Record<Preset, { n: number; p: number; k: number }> = {
  "binomial-default": { n: 10, p: 0.3, k: 5 },
  "fair-coin": { n: 12, p: 0.5, k: 6 },
  "rare-event": { n: 20, p: 0.05, k: 2 },
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isBinomialInspection(value: unknown, n: number, p: number, k: number): value is BinomialInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["n", "p", "k", "pmf", "cdfThroughK", "tailAtLeastK", "probabilityExactlyK", "expectedCountPerThousand", "mean", "variance", "stdDev", "modes"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.n !== n || result.p !== p || result.k !== k) return false;
  if (!Array.isArray(result.pmf) || result.pmf.length !== n + 1 || !result.pmf.every(isFiniteNumber)) return false;
  const pmf = result.pmf as number[];
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!close(pmf.reduce((sum, value) => sum + value, 0), 1)) return false;
  if (!close(result.cdfThroughK, pmf.slice(0, k + 1).reduce((sum, value) => sum + value, 0))) return false;
  if (!close(result.tailAtLeastK, pmf.slice(k).reduce((sum, value) => sum + value, 0))) return false;
  if (!close(result.mean, n * p) || !close(result.variance, n * p * (1 - p))) return false;
  if (!close(result.probabilityExactlyK, pmf[k])) return false;
  return true;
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

const PMF_TEX = "P(X=j) = \\binom{n}{j}\\, p^{j}(1-p)^{\\,n-j}";
const RECUR_TEX = "\\dfrac{P(X=j+1)}{P(X=j)} = \\dfrac{n-j}{j+1}\\cdot\\dfrac{p}{1-p}";
const MOMENTS_TEX = "\\mathbb{E}[X] = np,\\qquad \\operatorname{Var}(X) = np(1-p),\\qquad \\text{mode} = \\lfloor (n+1)p \\rfloor";

type BarGroup = "exact" | "cdf" | "tail";

function PmfBars({ result, activeGroup, onToggleGroup }: {
  result: BinomialInspection;
  activeGroup: BarGroup | null;
  onToggleGroup: (group: BarGroup) => void;
}) {
  const max = Math.max(...result.pmf);
  const groupOf = (j: number): BarGroup => (j === result.k ? "exact" : j < result.k ? "cdf" : "tail");
  const opacityFor = (group: BarGroup) => (activeGroup === null || activeGroup === group ? 1 : 0.2);
  return (
    <figure aria-labelledby="pmf-caption">
      <div className="flex h-40 items-end gap-1 rounded-lg border border-border bg-background p-3" role="img" aria-label={`Binomial probability mass function for n=${result.n}, p=${result.p}`}>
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
      <figcaption id="pmf-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>Exact PMF for X ~ Binomial({result.n}, {result.p}).</span>
        <button type="button" aria-pressed={activeGroup === "exact"} onClick={() => onToggleGroup("exact")} className={`inline-flex items-center rounded px-1 ${activeGroup === "exact" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />P(X = {result.k})</button>
        <button type="button" aria-pressed={activeGroup === "cdf"} onClick={() => onToggleGroup("cdf")} className={`inline-flex items-center rounded px-1 ${activeGroup === "cdf" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-300" /> ≤ k (CDF)</button>
        <button type="button" aria-pressed={activeGroup === "tail"} onClick={() => onToggleGroup("tail")} className={`inline-flex items-center rounded px-1 ${activeGroup === "tail" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-slate-400" /> &gt; k tail</button>
      </figcaption>
    </figure>
  );
}

export function DiscreteProbabilityLesson() {
  const [n, setN] = useState(PRESETS["binomial-default"].n);
  const [p, setP] = useState(PRESETS["binomial-default"].p);
  const [k, setK] = useState(PRESETS["binomial-default"].k);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<BarGroup | null>(null);
  const [prediction, setPrediction] = useState<"above" | "below" | "equal" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleGroup = (group: BarGroup) => setActiveGroup((current) => (current === group ? null : group));
  const equationHtml = useMemo(() => ({
    pmf: katex.renderToString(PMF_TEX, { throwOnError: false }),
    recur: katex.renderToString(RECUR_TEX, { throwOnError: false }),
    moments: katex.renderToString(MOMENTS_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<BinomialInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "discrete-probability": () => new Worker(new URL("./binomial.worker.ts", import.meta.url), { type: "module", name: "confluence-binomial" }),
  });
  const result = computedResult && computedResult.n === n && computedResult.p === p && computedResult.k === k ? computedResult : null;

  const requestKey = `${n}|${p}|${k}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [nPart, pPart, kPart] = requestKey.split("|").map(Number);
    const safeK = Math.min(kPart, nPart);
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<BinomialInspection>("discrete-probability", { n: nPart, p: pPart, k: safeK }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "discrete-probability" || !isBinomialInspection(returned, nPart, pPart, safeK)) {
          throw new Error("The local binomial worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local binomial calculation failed.");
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
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setN(next.n); setP(next.p); setK(next.k);
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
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
    downloadText("binomial-recompute.py", [
      "# Recompute the current lesson distribution with the standard library and compare.",
      "import math",
      "",
      `n, p, k = ${result.n}, ${result.p}, ${result.k}`,
      "pmf = [math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(n+1)]",
      "tail = sum(pmf[k:])",
      `print(f"P(X=k)={pmf[k]:.4f} (lesson computed: ${result.probabilityExactlyK.toFixed(4)})")`,
      `print(f"P(X>=k)={tail:.4f} (lesson computed: ${result.tailAtLeastK.toFixed(4)})")`,
      `print(f"mean={n*p:.4f} (lesson computed: ${result.mean.toFixed(4)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · discrete probability</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Counting successes: the binomial distribution</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Flip a biased coin n times and count the heads. The binomial distribution gives the exact probability of every count — no simulation, no sampling error. It is the backbone of A/B testing, quality control and every &quot;at least k successes&quot; claim in statistics.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Each outcome splits into independent trials: the probability of exactly k successes is (ways to choose which trials succeed) × pᵏ(1−p)ⁿ⁻ᵏ. Raising n spreads the distribution out (standard deviation grows like √n), while the mean n·p slides right. Bernoulli is the n = 1 special case. Predict first: with n = 10 and p = 0.3, is the most likely count 3, 5, or 10?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current settings (n = {n}, p = {p.toFixed(2)}, k = {Math.min(k, n)}), predict whether the upper tail P(X ≥ k) lies above or below 1/2 — then check against the exact computed value. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Upper tail prediction">
          {(["above", "below", "equal"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "equal" ? "exactly 1/2" : `${option} 1/2`}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualTailSide && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} is ${actualTailSide} 1/2 for n=${result.n}, p=${result.p}.`
            : `Not this time: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} (${actualTailSide} 1/2). Compare k with the mean np = ${result.mean.toFixed(2)} first — tails past the mean shrink fast.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set n, p, k</strong> — drag the sliders or pick a starting pattern; exact probabilities recompute in the worker.</li>
          <li><strong className="text-foreground">2. Read the mass</strong> — PMF bars, CDF, upper tail, mean and modes update together in the table.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then push the upper tail above 80% below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change n, p and k</h2><p className="mt-1 text-sm text-muted-foreground">Exact probabilities recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("binomial-default")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("binomial-default")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">n=10, p=0.3</button>
              <button type="button" onClick={() => choosePreset("fair-coin")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Fair coin</button>
              <button type="button" onClick={() => choosePreset("rare-event")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Rare event</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Trials n</span><output>{n}</output></span>
              <input aria-label="Number of trials n" type="range" min={1} max={BINOMIAL_LIMITS.maxTrials} step={1} value={n} onChange={(event) => { const next = Number(event.target.value); setN(next); setK((current) => Math.min(current, next)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Success probability p</span><output>{p.toFixed(2)}</output></span>
              <input aria-label="Success probability p" type="range" min={0.01} max={0.99} step={0.01} value={p} onChange={(event) => { setP(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Threshold k</span><output>{Math.min(k, n)}</output></span>
              <input aria-label="Threshold k" type="range" min={0} max={n} step={1} value={Math.min(k, n)} onChange={(event) => { setK(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."
                : `The mean is ${result.mean.toFixed(2)} successes and the most likely count is ${result.modes.join(" or ")}. P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)}: in 1,000 repetitions of this experiment you would expect about ${Math.round(result.tailAtLeastK * 1000)} runs at or above the threshold (expected value, not a sampled outcome).`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Exact probabilities</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · recurrence probabilities, no random sampling.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><PmfBars result={result} activeGroup={activeGroup} onToggleGroup={toggleGroup} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label={`P(X = ${result.k})`} value={result.probabilityExactlyK.toFixed(4)} description={`Expected ${count(result.expectedCountPerThousand)} times per 1,000 repetitions.`} />
              <NumberMetric label={`P(X ≤ ${result.k})`} value={result.cdfThroughK.toFixed(4)} description="Cumulative probability up to and including k." />
              <NumberMetric label={`P(X ≥ ${result.k})`} value={result.tailAtLeastK.toFixed(4)} description="Upper tail: at least k successes." />
              <NumberMetric label="Mean np" value={result.mean.toFixed(4)} description={`${result.n} × ${result.p}.`} />
              <NumberMetric label="Variance np(1−p)" value={result.variance.toFixed(4)} description={`Standard deviation ${result.stdDev.toFixed(4)} successes.`} />
              <NumberMetric label="Mode(s)" value={result.modes.join(" and ")} description="Most likely count(s); two values when (n+1)p is an integer." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[520px] text-left text-sm">
                <caption className="sr-only">Full probability mass function</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Successes j</th><th className="px-3 py-2">C(n, j)·pʲ·(1−p)ⁿ⁻ʲ</th><th className="px-3 py-2">Cumulative ≤ j</th></tr></thead>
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
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Binomial probability" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "discrete-probability",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "discrete-probability" },
              config_field: "config",
              payload: { config: { n: result.n, p: result.p, k: result.k }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this distribution in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Make the upper tail at least 80%</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Starting from n = 10, p = 0.3, k = 5 (tail ≈ 15%), adjust any controls until P(X ≥ k) reaches at least 0.80. Notice which lever gets you there most efficiently — and what it costs the mean.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)} for n=${result.n}, p=${result.p} (mean ${result.mean.toFixed(2)}).` : `Not yet: P(X ≥ ${result.k}) = ${result.tailAtLeastK.toFixed(4)}. Lower k, raise p, or raise n — then check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="binomial PMF" dangerouslySetInnerHTML={{ __html: equationHtml.pmf }} />, computed by the recurrence <span role="math" aria-label="PMF recurrence" dangerouslySetInnerHTML={{ __html: equationHtml.recur }} /> starting from (1−p)ⁿ, which avoids large factorials. Moments and mode: <span role="math" aria-label="mean variance and mode" dangerouslySetInnerHTML={{ __html: equationHtml.moments }} /> (two modes when (n+1)p is an integer).</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): the recurrence, the mean, and the mode</summary>
                <p className="mt-2 text-xs leading-5">
                  The ratio P(X=j+1)/P(X=j) simplifies the factorials: C(n,j+1)/C(n,j) = (n−j)/(j+1) and the p-power ratio contributes p/(1−p), giving the recurrence above — exact and overflow-friendly. Writing X as a sum of n independent indicators Iᵢ (each 1 with probability p) gives E[X] = ΣE[Iᵢ] = np by linearity, and independence makes variances add: Var(X) = ΣVar(Iᵢ) = np(1−p). Finally, the PMF rises exactly while the ratio exceeds 1, i.e. while j &lt; (n+1)p − 1, so the mode sits at ⌊(n+1)p⌋ — with a tie for the neighbouring count when (n+1)p is itself an integer.
                </p>
              </details>
              <p>Assumptions: fixed n, independent trials, constant p. When trials are dependent or p drifts, the binomial numbers are wrong even though the arithmetic is exact — check the setup before quoting a tail probability.</p>
              <p>Bernoulli is n = 1. n is capped at 30 so the full PMF table stays readable; for large n the normal approximation with continuity correction replaces exact tables in practice. Expected counts per 1,000 are expectations, not sampled outcomes.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html" target="_blank" rel="noreferrer">SciPy binomial reference</a> — PMF/CDF conventions used here.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html" target="_blank" rel="noreferrer">SciPy entropy reference</a> — companion quantities from the information-theory lesson.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, tail prediction, step strip, expandable recurrence/moments derivation, bar highlighting, Python export) · exact computation only; no random sampling occurs on this page. Next: sampling distributions explain why sample means concentrate — the bridge from these probabilities to confidence intervals.</p>
        <p>
          <Link href="/labs/foundations/bayes" className="underline underline-offset-4 hover:text-foreground">← Conditional probability and Bayes</Link>
          {" · "}
          <Link href="/labs/foundations/information-theory" className="underline underline-offset-4 hover:text-foreground">Revisit: information theory →</Link>
        </p>
      </footer>
    </div>
  );
}

function count(value: number): string {
  return Math.round(value).toLocaleString("en-US");
}
