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
import type { BayesInspection } from "@confluence/math-core/bayes-core";

type Preset = "screening" | "common" | "perfect-specificity";

const PRESETS: Record<Preset, { prevalence: number; sensitivity: number; specificity: number }> = {
  screening: { prevalence: 0.01, sensitivity: 0.99, specificity: 0.95 },
  common: { prevalence: 0.3, sensitivity: 0.9, specificity: 0.9 },
  "perfect-specificity": { prevalence: 0.05, sensitivity: 0.95, specificity: 1 },
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isBayesInspection(
  value: unknown,
  prevalence: number,
  sensitivity: number,
  specificity: number,
): value is BayesInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["prevalence", "sensitivity", "specificity", "pPositive", "pNegative", "ppv", "npv", "priorOdds", "likelihoodRatioPositive", "likelihoodRatioNegative", "posteriorOddsPositive", "frequencyTable"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.prevalence !== prevalence || result.sensitivity !== sensitivity || result.specificity !== specificity) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(expected));
  const pPositive = sensitivity * prevalence + (1 - specificity) * (1 - prevalence);
  if (!close(result.pPositive, pPositive)) return false;
  const expectedPpv = pPositive > 0 ? (sensitivity * prevalence) / pPositive : null;
  if (expectedPpv === null ? result.ppv !== null : !close(result.ppv, expectedPpv)) return false;
  const table = result.frequencyTable as Record<string, unknown> | null;
  if (!table || typeof table !== "object") return false;
  const tableTotal = [table.truePositives, table.falsePositives, table.falseNegatives, table.trueNegatives]
    .reduce<number>((sum, entry) => sum + (isFiniteNumber(entry) ? entry : NaN), 0);
  if (!close(tableTotal, 10000)) return false;
  if (!close(table.truePositives, 10000 * sensitivity * prevalence)) return false;
  if (!close(table.falsePositives, 10000 * (1 - specificity) * (1 - prevalence))) return false;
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

const PPV_TEX = "P(D\\mid +) = \\dfrac{\\text{sens}\\cdot\\pi}{\\text{sens}\\cdot\\pi + (1-\\text{spec})(1-\\pi)}";
const ODDS_TEX = "\\underbrace{\\dfrac{P(D\\mid +)}{P(\\neg D\\mid +)}}_{\\text{posterior odds}} = \\underbrace{\\dfrac{\\pi}{1-\\pi}}_{\\text{prior odds}} \\times \\underbrace{\\dfrac{\\text{sens}}{1-\\text{spec}}}_{LR^+}";

type BarSegment = "true" | "false";

const percent = (value: number | null) => (value === null ? "undefined" : `${(value * 100).toFixed(2)}%`);
const count = (value: number) => Math.round(value).toLocaleString("en-US");

export function BayesLesson() {
  const [prevalence, setPrevalence] = useState(PRESETS.screening.prevalence);
  const [sensitivity, setSensitivity] = useState(PRESETS.screening.sensitivity);
  const [specificity, setSpecificity] = useState(PRESETS.screening.specificity);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeSegment, setActiveSegment] = useState<BarSegment | null>(null);
  const [prediction, setPrediction] = useState<"under10" | "10to50" | "over50" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleSegment = (segment: BarSegment) => setActiveSegment((current) => (current === segment ? null : segment));
  const segmentOpacity = (segment: BarSegment) => (activeSegment === null || activeSegment === segment ? 1 : 0.2);
  const equationHtml = useMemo(() => ({
    ppv: katex.renderToString(PPV_TEX, { throwOnError: false }),
    odds: katex.renderToString(ODDS_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<BayesInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    bayes: () => new Worker(new URL("./bayes.worker.ts", import.meta.url), { type: "module", name: "confluence-bayes" }),
  });
  const result = computedResult
    && computedResult.prevalence === prevalence
    && computedResult.sensitivity === sensitivity
    && computedResult.specificity === specificity
    ? computedResult
    : null;

  const requestKey = `${prevalence}|${sensitivity}|${specificity}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [pPart, sePart, spPart] = requestKey.split("|").map(Number);
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<BayesInspection>("bayes", { prevalence: pPart, sensitivity: sePart, specificity: spPart }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "bayes" || !isBayesInspection(returned, pPart, sePart, spPart)) {
          throw new Error("The local Bayes worker returned a result that does not match these probabilities.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local Bayes calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const challengePassed = Boolean(result && result.ppv !== null && result.ppv >= 0.8 && sensitivity >= 0.99 && specificity >= 0.95);
  const actualPpvBand: "under10" | "10to50" | "over50" | null = result?.ppv == null ? null
    : result.ppv < 0.1 ? "under10" : result.ppv <= 0.5 ? "10to50" : "over50";
  const predictionPassed = prediction !== null && actualPpvBand !== null && prediction === actualPpvBand;
  const choosePreset = (preset: Preset) => {
    setPrevalence(PRESETS[preset].prevalence);
    setSensitivity(PRESETS[preset].sensitivity);
    setSpecificity(PRESETS[preset].specificity);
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
    downloadText("bayes-recompute.py", [
      "# Recompute the current lesson posteriors in plain Python and compare with the lesson readouts.",
      `pi, sens, spec = ${prevalence}, ${sensitivity}, ${specificity}`,
      "p_pos = sens * pi + (1 - spec) * (1 - pi)",
      "ppv = sens * pi / p_pos if p_pos > 0 else None",
      "lr_plus = sens / (1 - spec) if spec < 1 else float('inf')",
      `print(f"P(+)={p_pos:.4f} (lesson computed: ${result.pPositive.toFixed(4)})")`,
      `print(f"P(D|+)={ppv} (lesson computed: ${percent(result.ppv)})")`,
      `print(f"LR+={lr_plus} (lesson computed: ${result.likelihoodRatioPositive === null ? "infinite" : result.likelihoodRatioPositive.toFixed(2)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const positiveShare = result && result.pPositive > 0 ? (result.frequencyTable.truePositives / (result.frequencyTable.truePositives + result.frequencyTable.falsePositives)) * 100 : 0;

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · conditional probability and Bayes</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">A positive test can still mostly be wrong</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Bayes&apos; rule turns a test&apos;s accuracy into what you actually want: the probability of the condition given a positive result. When the condition is rare, even an excellent test produces mostly false alarms — the base rate does the damage. This is the same inversion behind Naive Bayes classifiers and every posterior probability in machine learning.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Imagine 10,000 people. With 1% prevalence only 100 have the condition, so a 99%-sensitive test finds about 99 of them — but 5% of the 9,900 healthy people also test positive, producing about 495 false alarms. A positive result is therefore right only about 99 times in 594. Predict first: if you double sensitivity to a perfect 100%, by how much does that credibility improve — and what actually fixes it?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current settings (prevalence {percent(prevalence)}, sensitivity {percent(sensitivity)}, specificity {percent(specificity)}), predict where P(condition | +) falls — then check against the computed posterior. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="PPV band prediction">
          {(["under10", "10to50", "over50"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "under10" ? "under 10%" : option === "10to50" ? "10–50%" : "over 50%"}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result || result.ppv === null} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && result.ppv !== null && actualPpvBand && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: PPV is ${percent(result.ppv)} at prevalence ${percent(prevalence)} — the base rate, not the test headline, sets credibility.`
            : `Not this time: PPV is ${percent(result.ppv)}. Weigh the numerator (sens×π = ${(sensitivity * prevalence).toFixed(4)}) against the false-alarm term ((1−spec)(1−π) = ${((1 - specificity) * (1 - prevalence)).toFixed(4)}) before checking next time.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set prevalence and test</strong> — drag the three probabilities; the worker recomputes posteriors and the frequency table.</li>
          <li><strong className="text-foreground">2. Split the positives</strong> — the bar shows true vs false positives among everyone who tests positive.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then earn an 80% credible positive below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the test and the population</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("screening")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("screening")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Rare-condition screening</button>
              <button type="button" onClick={() => choosePreset("common")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Common condition</button>
              <button type="button" onClick={() => choosePreset("perfect-specificity")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Perfect specificity</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Prevalence P(condition)</span><output>{percent(prevalence)}</output></span>
              <input aria-label="Prevalence" type="range" min={0.01} max={0.99} step={0.01} value={prevalence} onChange={(event) => { setPrevalence(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Sensitivity P(+ | condition)</span><output>{percent(sensitivity)}</output></span>
              <input aria-label="Sensitivity" type="range" min={0} max={1} step={0.01} value={sensitivity} onChange={(event) => { setSensitivity(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Specificity P(− | no condition)</span><output>{percent(specificity)}</output></span>
              <input aria-label="Specificity" type="range" min={0} max={1} step={0.01} value={specificity} onChange={(event) => { setSpecificity(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these posteriors in a local browser worker…" : computeError || "Waiting for a local result."
                : result.ppv === null
                  ? "A positive result is impossible under these settings (probability of + is 0), so the posterior given + is undefined rather than 0."
                  : `Of every 10,000 people, about ${count(result.frequencyTable.truePositives + result.frequencyTable.falsePositives)} test positive and only ${count(result.frequencyTable.truePositives)} of them have the condition. Raising prevalence raises credibility far faster than raising sensitivity — the prior is doing the heavy lifting.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed posteriors</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · frequency counts are expected values per 10,000 people, not sampled individuals.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4">
              <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Who is right among positive results?</p>
              <div className="mt-2 flex h-9 overflow-hidden rounded-lg border border-border" role="img" aria-label={`Among positive results, ${positiveShare.toFixed(1)} percent are true positives`}>
                <div className="flex items-center justify-center bg-blue-600 font-mono text-[11px] text-white" style={{ width: `${positiveShare}%`, opacity: segmentOpacity("true") }}>true + {positiveShare.toFixed(1)}%</div>
                <div className="flex items-center justify-center bg-violet-600 font-mono text-[11px] text-white" style={{ width: `${100 - positiveShare}%`, opacity: segmentOpacity("false") }}>false + {(100 - positiveShare).toFixed(1)}%</div>
              </div>
              <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" role="group" aria-label="Highlight a positive-results segment">
                <button type="button" aria-pressed={activeSegment === "true"} onClick={() => toggleSegment("true")} className={`inline-flex items-center rounded px-1 ${activeSegment === "true" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />true positives</button>
                <button type="button" aria-pressed={activeSegment === "false"} onClick={() => toggleSegment("false")} className={`inline-flex items-center rounded px-1 ${activeSegment === "false" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-violet-600" />false positives</button>
              </div>
            </div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="P(condition | +) — PPV" value={percent(result.ppv)} description="Probability the condition is present given a positive result." />
              <NumberMetric label="P(no condition | −) — NPV" value={percent(result.npv)} description="Probability the condition is absent given a negative result." />
              <NumberMetric label="P(+) overall" value={percent(result.pPositive)} description="Total positive rate: sensitivity×prevalence + false-positive rate×(1−prevalence)." />
              <NumberMetric label="LR+ (positive)" value={result.likelihoodRatioPositive === null ? "∞ (infinite)" : result.likelihoodRatioPositive.toFixed(2)} description="Sensitivity / false-positive rate; multiplies prior odds." />
              <NumberMetric label="LR− (negative)" value={result.likelihoodRatioNegative === null ? "undefined" : result.likelihoodRatioNegative.toFixed(4)} description="(1−sensitivity) / specificity; multiplies prior odds after a negative." />
              <NumberMetric label="Posterior odds after +" value={result.posteriorOddsPositive === null ? "∞ (infinite)" : result.posteriorOddsPositive.toFixed(3)} description="Prior odds × LR+; divide odds by (1+odds) to recover PPV." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Expected frequency table per 10,000 people</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Expected count per 10,000</th><th className="px-3 py-2">Test +</th><th className="px-3 py-2">Test −</th></tr></thead>
                <tbody className="divide-y divide-border">
                  <tr><th scope="row" className="px-3 py-2 font-medium">Condition present</th><td className="px-3 py-2 font-mono">{count(result.frequencyTable.truePositives)}</td><td className="px-3 py-2 font-mono">{count(result.frequencyTable.falseNegatives)}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">Condition absent</th><td className="px-3 py-2 font-mono">{count(result.frequencyTable.falsePositives)}</td><td className="px-3 py-2 font-mono">{count(result.frequencyTable.trueNegatives)}</td></tr>
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Bayes" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "bayes",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "bayes" },
              config_field: "config",
              payload: { config: { prevalence, sensitivity, specificity }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing these posteriors in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Earn an 80% credible positive</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Keep sensitivity at least 99% and specificity at least 95%, then raise prevalence until P(condition | +) reaches at least 80%. Notice how high the base rate must climb before the same test becomes convincing.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: at ${percent(prevalence)} prevalence with sensitivity ${percent(sensitivity)} and specificity ${percent(specificity)}, PPV is ${percent(result.ppv)}.` : `Not yet: PPV is ${percent(result.ppv)} at prevalence ${percent(prevalence)}. Raise prevalence (keeping sensitivity ≥ 99% and specificity ≥ 95%) and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="Bayes PPV formula" dangerouslySetInnerHTML={{ __html: equationHtml.ppv }} /> and symmetrically for NPV. In odds form: <span role="math" aria-label="posterior odds form" dangerouslySetInnerHTML={{ __html: equationHtml.odds }} />, where LR+ = sens/(1−spec) and LR− = (1−sens)/spec.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): from the definition of conditional probability</summary>
                <p className="mt-2 text-xs leading-5">
                  Start from P(D|+) = P(D∩+)/P(+). The numerator is P(+|D)P(D) = sens·π. The denominator splits over the two ways to test positive — with the condition (sens·π) or without it ((1−spec)(1−π)) — the law of total probability, giving the PPV formula above. Dividing numerator and denominator by P(¬D∩+) converts it to odds form: posterior odds = prior odds × LR+, so each positive result multiplies the odds by sens/(1−spec) — which is why specificity (shrinking the false-alarm term) buys credibility far faster than sensitivity when prevalence is tiny.
                </p>
              </details>
              <p>When specificity is exactly 1, LR+ is infinite and every positive is a true positive (PPV = 1) provided sensitivity and prevalence are positive; the lesson reports the infinite likelihood ratio as unavailable rather than a large number. When P(+) = 0 the posterior given + is undefined, not zero.</p>
              <p>Frequency counts are expected values per 10,000 (hence fractions before rounding in prose); sensitivity and specificity are treated as known constants, with no sampling uncertainty. Real screening decisions also weigh costs of each error type — PPV alone does not settle a policy.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://scikit-learn.org/stable/modules/model_evaluation.html" target="_blank" rel="noreferrer">scikit-learn model evaluation reference</a> — confusion-matrix quantities used in the frequency table.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html" target="_blank" rel="noreferrer">SciPy entropy reference</a> — companion to the information-theory lesson&apos;s divergence quantities.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, PPV-band prediction, step strip, expandable Bayes derivation, bar-segment highlighting, Python export) · live computation uses only the current browser page. Naive Bayes classifiers apply exactly this update independently per feature — the prior stops being a footnote and becomes a parameter.</p>
        <p>
          <Link href="/labs/foundations/information-theory" className="underline underline-offset-4 hover:text-foreground">← Information theory</Link>
          {" · "}
          <Link href="/labs/ml/classical" className="underline underline-offset-4 hover:text-foreground">Next: posteriors in the classical ML lab →</Link>
        </p>
      </footer>
    </div>
  );
}
