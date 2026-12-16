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
  SAMPLING_LIMITS,
  type SamplingInspection,
} from "@confluence/math-core/sampling-core";

type Preset = "classroom" | "tiny-sample" | "precise";

const PRESETS: Record<Preset, { mean: number; stdDev: number; sampleSize: number; seed: number }> = {
  classroom: { mean: 0, stdDev: 2, sampleSize: 25, seed: 42 },
  "tiny-sample": { mean: 0, stdDev: 2, sampleSize: 4, seed: 42 },
  precise: { mean: 0, stdDev: 2, sampleSize: 100, seed: 42 },
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isSamplingInspection(
  value: unknown,
  request: { mean: number; stdDev: number; sampleSize: number; seed: number },
): value is SamplingInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["mean", "stdDev", "sampleSize", "seed", "replicates", "replicateMeans", "theoreticalSe", "ciHalfWidth", "empiricalMean", "empiricalStd", "coverage", "minimum", "maximum", "seCurve"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.mean !== request.mean || result.stdDev !== request.stdDev || result.sampleSize !== request.sampleSize || result.seed !== request.seed) return false;
  if (!Array.isArray(result.replicateMeans) || result.replicateMeans.length !== SAMPLING_LIMITS.replicates || !result.replicateMeans.every(isFiniteNumber)) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  const theoreticalSe = request.stdDev / Math.sqrt(request.sampleSize);
  if (!close(result.theoreticalSe, theoreticalSe)) return false;
  if (!close(result.ciHalfWidth, 1.96 * theoreticalSe)) return false;
  const means = result.replicateMeans as number[];
  const halfWidth = result.ciHalfWidth as number;
  const coverage = means.filter((value) => value - halfWidth <= request.mean && request.mean <= value + halfWidth).length / means.length;
  if (!close(result.coverage, coverage)) return false;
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

const SE_TEX = "\\operatorname{SE}(\\bar{X}) = \\dfrac{\\sigma}{\\sqrt{n}}";
const CI_TEX = "\\bar{X} \\pm 1.96\\,\\dfrac{\\sigma}{\\sqrt{n}}";
const VAR_TEX = "\\operatorname{Var}(\\bar{X}) = \\dfrac{\\sigma^2}{n}";

type HistElement = "distribution" | "true-mean";

function Histogram({ result, activeElement, onToggleElement }: {
  result: SamplingInspection;
  activeElement: HistElement | null;
  onToggleElement: (element: HistElement) => void;
}) {
  const opacityFor = (element: HistElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const bins = 20;
  const min = result.minimum;
  const max = result.maximum;
  const width = Math.max(max - min, 1e-12);
  const counts = new Array(bins).fill(0);
  for (const value of result.replicateMeans) {
    const index = Math.min(bins - 1, Math.floor(((value - min) / width) * bins));
    counts[index] += 1;
  }
  const maxCount = Math.max(...counts, 1);
  const truePosition = ((result.mean - min) / width) * 100;
  return (
    <figure aria-labelledby="hist-caption">
      <div className="relative">
        <div className="flex h-40 items-end gap-[2px] rounded-lg border border-border bg-background p-3" role="img" aria-label={`Histogram of ${result.replicates} sample means; true mean marked`}>
          {counts.map((countValue, index) => (
            <div key={index} className="flex-1 rounded-t bg-blue-600" style={{ height: `${(countValue / maxCount) * 100}%`, opacity: opacityFor("distribution") }} />
          ))}
        </div>
        {truePosition >= 0 && truePosition <= 100 && (
          <div aria-hidden="true" className="absolute inset-y-3 w-0.5 bg-green-700" style={{ left: `calc(0.75rem + ${truePosition}% * (100% - 1.5rem) / 100)`, opacity: opacityFor("true-mean") }} />
        )}
      </div>
      <figcaption id="hist-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "distribution"} onClick={() => onToggleElement("distribution")} className={`inline-flex items-center rounded px-1 ${activeElement === "distribution" ? "bg-primary/10" : ""}`}>200 simulated sample means (n = {result.sampleSize})</button>
        <button type="button" aria-pressed={activeElement === "true-mean"} onClick={() => onToggleElement("true-mean")} className={`inline-flex items-center rounded px-1 ${activeElement === "true-mean" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-green-700" />true mean {result.mean}</button>
        <span>Range [{result.minimum.toFixed(2)}, {result.maximum.toFixed(2)}].</span>
      </figcaption>
    </figure>
  );
}

export function SamplingLesson() {
  const [mean, setMean] = useState(PRESETS.classroom.mean);
  const [stdDev, setStdDev] = useState(PRESETS.classroom.stdDev);
  const [sampleSize, setSampleSize] = useState(PRESETS.classroom.sampleSize);
  const [seed, setSeed] = useState(PRESETS.classroom.seed);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<HistElement | null>(null);
  const [prediction, setPrediction] = useState<"double" | "quadruple" | "tenfold" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: HistElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    se: katex.renderToString(SE_TEX, { throwOnError: false }),
    ci: katex.renderToString(CI_TEX, { throwOnError: false }),
    varTex: katex.renderToString(VAR_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<SamplingInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "sampling-statistics": () => new Worker(new URL("./sampling.worker.ts", import.meta.url), { type: "module", name: "confluence-sampling" }),
  });
  const result = computedResult
    && computedResult.mean === mean && computedResult.stdDev === stdDev
    && computedResult.sampleSize === sampleSize && computedResult.seed === seed
    ? computedResult
    : null;

  const requestKey = `${mean}|${stdDev}|${sampleSize}|${seed}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [meanPart, stdPart, nPart, seedPart] = requestKey.split("|").map(Number);
    const request = { mean: meanPart, stdDev: stdPart, sampleSize: nPart, seed: seedPart };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<SamplingInspection>("sampling-statistics", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "sampling-statistics" || provenance.seed !== seedPart || !isSamplingInspection(returned, request)) {
          throw new Error("The local sampling worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local sampling calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const relativeSeError = result && result.theoreticalSe > 0
    ? Math.abs(result.empiricalStd - result.theoreticalSe) / result.theoreticalSe
    : null;
  const challengePassed = Boolean(result && sampleSize >= 100 && result.coverage >= 0.9 && result.coverage <= 0.99 && relativeSeError !== null && relativeSeError <= 0.15);
  const actualFactor = 4;
  const predictionPassed = prediction !== null && prediction === "quadruple";
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setMean(next.mean); setStdDev(next.stdDev); setSampleSize(next.sampleSize); setSeed(next.seed);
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
    downloadText("sampling-recompute.py", [
      "# Recompute the sampling theory with NumPy and compare with the lesson readouts.",
      "# Theoretical values are exact; a fresh Monte Carlo draw will differ from the lesson's",
      "# seeded stream by Monte Carlo error (~1.5pp on coverage at 200 replicates).",
      "import numpy as np",
      "",
      `mu, sigma, n, seed = ${result.mean}, ${result.stdDev}, ${result.sampleSize}, ${result.seed}`,
      "se = sigma / np.sqrt(n)",
      "half_width = 1.96 * se",
      "rng = np.random.default_rng(seed)",
      "means = rng.normal(mu, sigma, size=(200, n)).mean(axis=1)",
      "coverage = float(np.mean(np.abs(means - mu) <= half_width))",
      `print(f"SE={se:.4f} (lesson computed: ${result.theoreticalSe.toFixed(4)})")`,
      `print(f"coverage={coverage:.3f} (lesson computed: ${result.coverage.toFixed(3)} from its own seeded stream)")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · statistics and sampling</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Averages concentrate: the sampling distribution</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Repeat an experiment many times and the sample means themselves form a distribution — narrower than the original data by exactly √n. That concentration is why confidence intervals work, and why quadrupling a sample only halves your uncertainty. This lesson simulates 200 genuine experiments and checks the simulation against the theory.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          One sample mean is a guess with error; 200 of them reveal the error distribution. Its spread — the standard error σ/√n — shrinks slowly: precision is bought at quadratic cost in sample size. Predict first: to halve the standard error from n = 25, do you need n = 50 or n = 100?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          The standard error is σ/√n. Starting from the current sample size n = {sampleSize}, by what factor must n grow to halve the standard error — double it, quadruple it, or tenfold it? Predict, then check against the σ/√n law and the SE curve table below. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Halving factor prediction">
          {(["double", "quadruple", "tenfold"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "double" ? "2× the sample" : option === "quadruple" ? "4× the sample" : "10× the sample"}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: SE = σ/√n halves exactly when n quadruples (current SE ${result.theoreticalSe.toFixed(4)} at n=${result.sampleSize}; at n=${result.sampleSize * actualFactor} it is ${(result.theoreticalSe / 2).toFixed(4)}).`
            : `Not this time: halving needs a ${actualFactor}× sample — SE shrinks with √n, so from n=${result.sampleSize} (SE ${result.theoreticalSe.toFixed(4)}) you need n=${result.sampleSize * actualFactor} (SE ${(result.theoreticalSe / 2).toFixed(4)}). See the SE curve table below.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the population and n</strong> — drag μ, σ, n or seed; 200 seeded experiments recompute in the worker.</li>
          <li><strong className="text-foreground">2. Compare simulation to theory</strong> — empirical spread and coverage against σ/√n and the 1.96 band.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then earn precision the √n way below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the population and sample size</h2><p className="mt-1 text-sm text-muted-foreground">200 seeded experiments run in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("classroom")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("classroom")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Classroom n=25</button>
              <button type="button" onClick={() => choosePreset("tiny-sample")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Tiny sample n=4</button>
              <button type="button" onClick={() => choosePreset("precise")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Precise n=100</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>True mean μ</span><output>{mean.toFixed(2)}</output></span>
              <input aria-label="True population mean" type="range" min={-3} max={3} step={0.25} value={mean} onChange={(event) => { setMean(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Population std σ</span><output>{stdDev.toFixed(1)}</output></span>
              <input aria-label="Population standard deviation" type="range" min={0.2} max={5} step={0.1} value={stdDev} onChange={(event) => { setStdDev(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Sample size n</span><output>{sampleSize}</output></span>
              <input aria-label="Sample size n" type="range" min={2} max={SAMPLING_LIMITS.maxSampleSize} step={1} value={sampleSize} onChange={(event) => { setSampleSize(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Seed</span><output>{seed}</output></span>
              <input aria-label="Simulation seed" type="range" min={0} max={999} step={1} value={seed} onChange={(event) => { setSeed(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Running 200 seeded experiments in a local browser worker…" : computeError || "Waiting for a local result."
                : `Theory predicts SE = ${result.theoreticalSe.toFixed(4)}; the simulated means spread with std ${result.empiricalStd.toFixed(4)} (${relativeSeError !== null ? (relativeSeError * 100).toFixed(1) : "—"}% off). The z-based 95% intervals covered the true mean in ${(result.coverage * 100).toFixed(1)}% of experiments — close to, but not exactly, the nominal 95% because 200 replicates is itself a sample.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Simulated sampling distribution vs theory</h2>
            <p className="mt-1 text-sm text-muted-foreground">Seeded simulation (200 experiments) checked against exact theory · intervals use known σ (z-based).</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt} · seed {result.seed}</p>}
            {result ? <>
            <div className="mt-4"><Histogram result={result} activeElement={activeElement} onToggleElement={toggleElement} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="Theoretical SE = σ/√n" value={result.theoreticalSe.toFixed(4)} description={`${result.stdDev} / √${result.sampleSize}.`} />
              <NumberMetric label="Empirical std of means" value={result.empiricalStd.toFixed(4)} description={relativeSeError !== null ? `${(relativeSeError * 100).toFixed(1)}% from theory (Monte Carlo error).` : "—"} />
              <NumberMetric label="95% CI half-width" value={`±${result.ciHalfWidth.toFixed(4)}`} description="1.96 × SE, using known σ (z-interval)." />
              <NumberMetric label="Empirical coverage" value={`${(result.coverage * 100).toFixed(1)}%`} description="Fraction of 200 intervals containing the true mean μ." />
              <NumberMetric label="Mean of sample means" value={result.empiricalMean.toFixed(4)} description={`True μ = ${result.mean}; unbiasedness in action.`} />
              <NumberMetric label="SE at n = 4× current" value={(result.theoreticalSe / 2).toFixed(4)} description="Quadrupling n halves SE — the √n law." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[420px] text-left text-sm">
                <caption className="sr-only">Theoretical standard error versus sample size at current sigma</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">n</th><th className="px-3 py-2">SE = σ/√n</th><th className="px-3 py-2">95% half-width</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {result.seCurve.map(([nValue, se]) => (
                    <tr key={nValue} className={nValue === result.sampleSize ? "bg-secondary/70" : undefined}>
                      <th scope="row" className="px-3 py-2 font-medium">{nValue}</th>
                      <td className="px-3 py-2 font-mono">{se.toFixed(4)}</td>
                      <td className="px-3 py-2 font-mono">{(1.96 * se).toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Sampling statistics" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "sampling-statistics",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "sampling-statistics", seed: result.seed },
              config_field: "config",
              payload: { config: { mean: result.mean, stdDev: result.stdDev, sampleSize: result.sampleSize, seed: result.seed }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Running 200 seeded experiments in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Earn precision the √n way</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Raise n to at least 100 (keep σ and seed) until the empirical coverage lands between 90% and 99% and the empirical SE is within 15% of theory — at the default seed this is achievable; other seeds may need a retry, which is itself the lesson about Monte Carlo error.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: n=${result.sampleSize}, coverage ${(result.coverage * 100).toFixed(1)}%, empirical SE within ${((relativeSeError ?? 0) * 100).toFixed(1)}% of theory.` : `Not yet: n=${result.sampleSize}, coverage ${(result.coverage * 100).toFixed(1)}%, SE error ${relativeSeError !== null ? `${(relativeSeError * 100).toFixed(1)}%` : "—"}. Raise n toward 100 (seed 42 works) and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Standard error of the mean: <span role="math" aria-label="standard error" dangerouslySetInnerHTML={{ __html: equationHtml.se }} />. The z-based 95% interval is <span role="math" aria-label="confidence interval" dangerouslySetInnerHTML={{ __html: equationHtml.ci }} /> using the known population σ here; with estimated σ, t-intervals widen slightly for small n — a deliberate simplification, labeled on the page.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why Var(mean) = σ²/n</summary>
                <p className="mt-2 text-xs leading-5">
                  The sample mean averages n independent copies: X̄ = (X₁+…+Xₙ)/n. Variances of independent variables add, and scaling by 1/n scales variance by 1/n²: <span role="math" aria-label="variance of the mean" dangerouslySetInnerHTML={{ __html: equationHtml.varTex }} />. Taking the square root gives SE = σ/√n — hence quadrupling n halves the error, and precision beyond that is bought quadratically. Standardizing, (X̄−μ)/(σ/√n) is standard normal (exactly here; approximately for any population by the central limit theorem), so P(|X̄−μ| ≤ 1.96·SE) = 0.95 — the coverage the simulation checks, up to its own Monte Carlo error ≈ √(0.95·0.05/200) ≈ 1.5 points.
                </p>
              </details>
              <p>Simulation: 200 experiments × n Box–Muller normals from the seeded generator (same family as the diffusion lab), averaged per experiment. Coverage is therefore itself an estimate with Monte Carlo error ≈ √(0.95·0.05/200) ≈ 1.5 percentage points.</p>
              <p>Assumptions: independent draws from a normal population. The CLT is what lets the mean be near-normal even for non-normal populations at larger n; skewed populations at tiny n are where real intervals need care (bootstrap, transforms) beyond this lesson.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.sem.html" target="_blank" rel="noreferrer">SciPy standard-error reference</a> — SE conventions used here.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html" target="_blank" rel="noreferrer">SciPy t-distribution reference</a> — the estimated-σ correction noted in the assumptions.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, halving-factor prediction, step strip, expandable Var(mean) derivation, histogram highlighting, Python export) · deterministic seeded simulation plus exact theory; changing the seed replays a different Monte Carlo draw. Next: optimization contours show where these gradients actually take you.</p>
        <p>
          <Link href="/labs/foundations/discrete-probability" className="underline underline-offset-4 hover:text-foreground">← Discrete probability</Link>
          {" · "}
          <Link href="/labs/forecasting" className="underline underline-offset-4 hover:text-foreground">Next: uncertainty in forecasting intervals →</Link>
        </p>
      </footer>
    </div>
  );
}
