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
  INFO_THEORY_LIMITS,
  type InfoTheoryInspection,
} from "@confluence/math-core/info-theory-core";

type Preset = "asymmetric" | "identical" | "peaked-vs-flat" | "disjoint";

const PRESETS: Record<Preset, { p: number[]; q: number[] }> = {
  asymmetric: { p: [6, 2, 1, 1], q: [1, 2, 3, 4] },
  identical: { p: [2, 1, 1, 2], q: [2, 1, 1, 2] },
  "peaked-vs-flat": { p: [10, 0.5, 0.5, 0.5], q: [1, 1, 1, 1] },
  disjoint: { p: [4, 4, 0, 0], q: [0, 0, 4, 4] },
};

const OUTCOME_LABELS = ["outcome 1", "outcome 2", "outcome 3", "outcome 4"];

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isInfoTheoryInspection(value: unknown, pWeights: number[], qWeights: number[]): value is InfoTheoryInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["pWeights", "qWeights", "p", "q", "entropyP", "entropyQ", "entropyPBits", "entropyQBits", "crossEntropyPQ", "crossEntropyQP", "klPQ", "klQP", "jsDivergence", "maxEntropy"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (JSON.stringify(result.pWeights) !== JSON.stringify(pWeights) || JSON.stringify(result.qWeights) !== JSON.stringify(qWeights)) return false;
  const isQuad = (candidate: unknown): candidate is number[] => Array.isArray(candidate) && candidate.length === 4 && candidate.every(isFiniteNumber);
  if (!isQuad(result.p) || !isQuad(result.q)) return false;
  const normalize = (weights: number[]) => {
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return weights.map((weight) => weight / total);
  };
  const expectedP = normalize(pWeights);
  const expectedQ = normalize(qWeights);
  const close = (actual: number, expected: number) => Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(expected));
  if (!result.p.every((value, index) => close(value, expectedP[index])) || !result.q.every((value, index) => close(value, expectedQ[index]))) return false;
  const entropy = (probs: number[]) => probs.reduce((sum, p) => (p > 0 ? sum - p * Math.log(p) : sum), 0);
  if (!isFiniteNumber(result.entropyP) || !close(result.entropyP, entropy(expectedP))) return false;
  if (!isFiniteNumber(result.entropyQ) || !close(result.entropyQ, entropy(expectedQ))) return false;
  const mismatchPQ = expectedP.some((p, index) => p > 0 && expectedQ[index] === 0);
  const mismatchQP = expectedQ.some((q, index) => q > 0 && expectedP[index] === 0);
  if (mismatchPQ ? result.klPQ !== null || result.crossEntropyPQ !== null : !isFiniteNumber(result.klPQ)) return false;
  if (mismatchQP ? result.klQP !== null || result.crossEntropyQP !== null : !isFiniteNumber(result.klQP)) return false;
  if (!isFiniteNumber(result.klPQ) && !mismatchPQ && result.klPQ !== null) return false;
  if (!isFiniteNumber(result.jsDivergence) || result.jsDivergence < -1e-12 || result.jsDivergence > Math.log(2) + 1e-12) return false;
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

const ENTROPY_TEX = "H(p) = -\\sum_i p_i \\ln p_i,\\qquad H(p,q) = -\\sum_i p_i \\ln q_i";
const KL_TEX = "D(p\\parallel q) = \\sum_i p_i \\ln\\dfrac{p_i}{q_i} = H(p,q) - H(p) \\ge 0";

type DistElement = "p" | "q";

function DistributionBars({ label, probabilities, colorClass, dimmed }: { label: string; probabilities: number[]; colorClass: string; dimmed: boolean }) {
  const max = Math.max(...probabilities, 1e-12);
  return (
    <figure aria-labelledby={`${label}-caption`} style={{ opacity: dimmed ? 0.2 : 1 }}>
      <div className="flex h-36 items-end gap-3 rounded-lg border border-border bg-background p-3" role="img" aria-label={`${label} bar chart`}>
        {probabilities.map((probability, index) => (
          <div key={index} className="flex flex-1 flex-col items-center gap-1">
            <span className="font-mono text-[11px] tabular-nums">{probability.toFixed(3)}</span>
            <div
              className={`w-full rounded-t ${colorClass}`}
              style={{ height: `${Math.max(probability === 0 ? 2 : 4, (probability / max) * 88)}px` }}
            />
            <span className="text-[11px] text-muted-foreground">{index + 1}</span>
          </div>
        ))}
      </div>
      <figcaption id={`${label}-caption`} className="mt-2 text-xs text-muted-foreground">{label}: normalized probabilities over 4 outcomes.</figcaption>
    </figure>
  );
}

const formatNats = (value: number | null) => (value === null ? "∞ (infinite)" : value.toFixed(4));

export function InfoTheoryLesson() {
  const [pWeights, setPWeights] = useState<number[]>(PRESETS.asymmetric.p);
  const [qWeights, setQWeights] = useState<number[]>(PRESETS.asymmetric.q);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeDist, setActiveDist] = useState<DistElement | null>(null);
  const [prediction, setPrediction] = useState<"pq-larger" | "qp-larger" | "equal" | "both-infinite" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleDist = (element: DistElement) => setActiveDist((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    entropy: katex.renderToString(ENTROPY_TEX, { throwOnError: false }),
    kl: katex.renderToString(KL_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<InfoTheoryInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "info-theory": () => new Worker(new URL("./info-theory.worker.ts", import.meta.url), { type: "module", name: "confluence-info-theory" }),
  });
  const result = computedResult
    && JSON.stringify(computedResult.pWeights) === JSON.stringify(pWeights)
    && JSON.stringify(computedResult.qWeights) === JSON.stringify(qWeights)
    ? computedResult
    : null;

  const weightsKey = `${pWeights.join(",")}|${qWeights.join(",")}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [pPart, qPart] = weightsKey.split("|");
    const requestP = pPart.split(",").map(Number);
    const requestQ = qPart.split(",").map(Number);
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<InfoTheoryInspection>("info-theory", { p: requestP, q: requestQ }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "info-theory" || !isInfoTheoryInspection(returned, requestP, requestQ)) {
          throw new Error("The local information-theory worker returned a result that does not match these weights.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local information-theory calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [weightsKey]);

  const challengePassed = Boolean(result && result.klPQ === null && result.klQP !== null);
  const actualKlRelation: "pq-larger" | "qp-larger" | "equal" | "both-infinite" | null = !result ? null
    : result.klPQ === null && result.klQP === null ? "both-infinite"
    : result.klPQ === null ? "pq-larger"
    : result.klQP === null ? "qp-larger"
    : Math.abs(result.klPQ - result.klQP) <= 1e-12 ? "equal"
    : result.klPQ > result.klQP ? "pq-larger" : "qp-larger";
  const predictionPassed = prediction !== null && actualKlRelation !== null && prediction === actualKlRelation;
  const setWeight = (which: "p" | "q", index: number, value: number) => {
    const normalized = Math.max(0, Math.min(INFO_THEORY_LIMITS.maxWeight, value));
    if (which === "p") setPWeights((current) => current.map((weight, i) => (i === index ? normalized : weight)));
    else setQWeights((current) => current.map((weight, i) => (i === index ? normalized : weight)));
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
  const choosePreset = (preset: Preset) => {
    setPWeights(PRESETS[preset].p);
    setQWeights(PRESETS[preset].q);
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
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
    downloadText("info-theory-recompute.py", [
      "# Recompute the current lesson quantities in plain Python and compare with the lesson readouts.",
      "import math",
      "",
      `p_w, q_w = [${pWeights.join(", ")}], [${qWeights.join(", ")}]`,
      "def normalize(w):",
      "    s = sum(w); return [x / s for x in w]",
      "def entropy(probs):",
      "    return -sum(p * math.log(p) for p in probs if p > 0)",
      "def kl(a, b):",
      "    return None if any(x > 0 and y == 0 for x, y in zip(a, b)) else sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)",
      "p, q = normalize(p_w), normalize(q_w)",
      `print(f"H(p)={entropy(p):.4f} nats (lesson computed: ${result.entropyP.toFixed(4)})")`,
      `print(f"D(p||q)={kl(p, q)} (lesson computed: ${formatNats(result.klPQ)})")`,
      `print(f"D(q||p)={kl(q, p)} (lesson computed: ${formatNats(result.klQP)})")`,
      "m = [(x + y) / 2 for x, y in zip(p, q)]",
      `print(f"JS divergence={0.5 * kl(p, m) + 0.5 * kl(q, m):.4f} (lesson computed: ${result.jsDivergence.toFixed(4)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · information theory</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Entropy measures surprise; KL measures mismatch</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Classification losses are built from these quantities: cross-entropy is what a model is asked to minimize, and KL divergence is the gap between its predictions and the truth. This experiment uses two editable distributions over four outcomes so you can see exactly when the gap is zero, finite, asymmetric — or infinite.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Entropy is expected surprise: a certain outcome (all mass on one symbol) has entropy 0, while four equally likely outcomes maximize it at 2 bits. KL divergence D(p‖q) is the extra surprise you pay when outcomes actually follow p but you bet using q — and the direction matters, because q assigning zero probability to something p expects makes the cost infinite, while the reverse may stay finite. Predict first: if q matches p everywhere except one outcome, which direction of KL explodes?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the distributions currently shown, predict how the two KL directions compare — D(p‖q) larger, D(q‖p) larger, exactly equal, or both infinite. The zero pattern decides infinities; magnitudes decide the rest. Changing any weight resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="KL direction prediction">
          {(["pq-larger", "qp-larger", "equal", "both-infinite"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "pq-larger" ? "D(p‖q) larger" : option === "qp-larger" ? "D(q‖p) larger" : option === "equal" ? "equal" : "both infinite"}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualKlRelation && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: D(p‖q) = ${formatNats(result.klPQ)}, D(q‖p) = ${formatNats(result.klQP)} nats — ${actualKlRelation === "both-infinite" ? "disjoint supports make both directions infinite" : "the asymmetry is real, not rounding"}.`
            : `Not this time: D(p‖q) = ${formatNats(result.klPQ)} vs D(q‖p) = ${formatNats(result.klQP)} (${actualKlRelation}). Check the zero pattern first — a zero where the other distribution is positive makes that direction infinite.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set both distributions</strong> — drag weights; normalization and all quantities recompute in the worker.</li>
          <li><strong className="text-foreground">2. Compare the two KL directions</strong> — per-outcome terms in the table show exactly where asymmetry (or infinity) comes from.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then make one direction infinite below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change both distributions</h2><p className="mt-1 text-sm text-muted-foreground">Raw weights are normalized to probabilities in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("asymmetric")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
              <button type="button" onClick={() => choosePreset("asymmetric")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Asymmetric</button>
              <button type="button" onClick={() => choosePreset("identical")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Identical</button>
              <button type="button" onClick={() => choosePreset("peaked-vs-flat")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Peaked vs flat</button>
              <button type="button" onClick={() => choosePreset("disjoint")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Disjoint</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {(["p", "q"] as const).map((which) => {
              const weights = which === "p" ? pWeights : qWeights;
              return (
                <fieldset key={which} className="rounded-lg border border-border p-3">
                  <legend className="px-1 text-sm font-medium">Distribution {which} (raw weights)</legend>
                  <div className="grid gap-3 sm:grid-cols-2">
                    {weights.map((value, index) => (
                      <label key={index} className="text-sm">
                        <span className="flex justify-between gap-3 text-muted-foreground"><span>{OUTCOME_LABELS[index]}</span><output>{value.toFixed(1)}</output></span>
                        <input
                          aria-label={`Distribution ${which} weight for ${OUTCOME_LABELS[index]}`}
                          type="range"
                          min={0}
                          max={INFO_THEORY_LIMITS.maxWeight}
                          step={0.5}
                          value={value}
                          onChange={(event) => setWeight(which, index, Number(event.target.value))}
                          className="mt-2 w-full accent-blue-600"
                        />
                      </label>
                    ))}
                  </div>
                </fieldset>
              );
            })}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these divergences in a local browser worker…" : computeError || "Waiting for a local result."
                : result.klPQ === null
                  ? `D(p‖q) is infinite: q assigns zero probability to an outcome p expects. The reverse D(q‖p) is ${formatNats(result.klQP)} — direction is not a technicality, it changes finite to infinite. JS divergence stays finite at ${result.jsDivergence.toFixed(4)} nats because it compares both sides to their mixture.`
                  : `D(p‖q) = ${result.klPQ.toFixed(4)} nats but D(q‖p) = ${formatNats(result.klQP)} — KL is asymmetric. Cross-entropy decomposes exactly as H(p) + D(p‖q) = ${result.crossEntropyPQ !== null ? result.crossEntropyPQ.toFixed(4) : "∞"}, which is why minimizing cross-entropy over q is the same optimization as minimizing KL.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed quantities</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · ∞ means mathematically infinite (support mismatch), never a capped large number.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" role="group" aria-label="Highlight a distribution">
              <button type="button" aria-pressed={activeDist === "p"} onClick={() => toggleDist("p")} className={`inline-flex items-center rounded px-1 ${activeDist === "p" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />distribution p</button>
              <button type="button" aria-pressed={activeDist === "q"} onClick={() => toggleDist("q")} className={`inline-flex items-center rounded px-1 ${activeDist === "q" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-violet-600" />distribution q</button>
            </div>
            <div className="mt-4 grid gap-5 sm:grid-cols-2">
              <DistributionBars label="Distribution p" probabilities={result.p} colorClass="bg-blue-600" dimmed={activeDist === "q"} />
              <DistributionBars label="Distribution q" probabilities={result.q} colorClass="bg-violet-600" dimmed={activeDist === "p"} />
            </div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="Entropy H(p)" value={`${result.entropyPBits.toFixed(4)} bits`} description={`${result.entropyP.toFixed(4)} nats. Maximum for 4 outcomes is 2 bits.`} />
              <NumberMetric label="Entropy H(q)" value={`${result.entropyQBits.toFixed(4)} bits`} description={`${result.entropyQ.toFixed(4)} nats.`} />
              <NumberMetric label="Cross-entropy H(p, q)" value={formatNats(result.crossEntropyPQ)} description="Expected surprise coding p with q; infinite if q(p-event) = 0." />
              <NumberMetric label="KL D(p‖q)" value={formatNats(result.klPQ)} description="Extra surprise when truth is p but you predict q (nats)." />
              <NumberMetric label="KL D(q‖p)" value={formatNats(result.klQP)} description="The reverse direction — generally a different number, possibly finite when D(p‖q) is not." />
              <NumberMetric label="JS divergence" value={`${result.jsDivergence.toFixed(4)} nats`} description="Symmetric, bounded by ln 2; saturates when supports are disjoint." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Normalized probabilities and per-outcome KL contributions</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Outcome</th><th className="px-3 py-2">p</th><th className="px-3 py-2">q</th><th className="px-3 py-2">p·ln(p/q)</th><th className="px-3 py-2">q·ln(q/p)</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {result.p.map((p, index) => {
                    const q = result.q[index];
                    const termPQ = p === 0 ? 0 : q === 0 ? "∞" : (p * Math.log(p / q)).toFixed(4);
                    const termQP = q === 0 ? 0 : p === 0 ? "∞" : (q * Math.log(q / p)).toFixed(4);
                    return (
                      <tr key={index}>
                        <th scope="row" className="px-3 py-2 font-medium">{OUTCOME_LABELS[index]}</th>
                        <td className="px-3 py-2 font-mono">{p.toFixed(4)}</td>
                        <td className="px-3 py-2 font-mono">{q.toFixed(4)}</td>
                        <td className="px-3 py-2 font-mono">{termPQ}</td>
                        <td className="px-3 py-2 font-mono">{termQP}</td>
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
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Information theory" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "info-theory",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "info-theory" },
              config_field: "config",
              payload: { config: { p: pWeights, q: qWeights }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing these divergences in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Make one direction infinite, the other finite</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Predict which distribution must hit zero, and where. Then set q&apos;s weight to exactly 0 on an outcome where p is positive — while keeping p positive everywhere q is. The check passes when D(p‖q) is infinite but D(q‖p) is finite.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current distributions</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: D(p‖q) is infinite while D(q‖p) = ${formatNats(result.klQP)} nats. This is why smoothing matters in language modelling — a single zero can make a loss infinite.` : `Not yet: D(p‖q) = ${formatNats(result.klPQ)}, D(q‖p) = ${formatNats(result.klQP)}. Zero out one q weight where p is positive, keeping p positive wherever q is, then check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Entropy and cross-entropy: <span role="math" aria-label="entropy and cross-entropy" dangerouslySetInnerHTML={{ __html: equationHtml.entropy }} /> (nats; divide by ln 2 for bits), with <span className="font-mono text-foreground">0·ln 0 = 0</span> by convention. KL divergence: <span role="math" aria-label="KL divergence" dangerouslySetInnerHTML={{ __html: equationHtml.kl }} />.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why D(p‖q) decomposes and is never negative</summary>
                <p className="mt-2 text-xs leading-5">
                  Term by term, −Σ pᵢ ln qᵢ = −Σ pᵢ ln pᵢ + Σ pᵢ ln(pᵢ/qᵢ): split ln qᵢ = ln pᵢ − ln(pᵢ/qᵢ) inside the cross-entropy sum and the KL divergence falls out as the excess over entropy — which is why minimizing cross-entropy over q is the same optimization as minimizing KL. Non-negativity is Jensen&apos;s inequality applied to the convex function −ln: D(p‖q) = Σpᵢ·(−ln(qᵢ/pᵢ)) ≥ −ln(Σpᵢ·qᵢ/pᵢ) = −ln 1 = 0, with equality only when q = p wherever p &gt; 0. JS divergence symmetrizes by comparing both sides to their mixture m = (p+q)/2, so it stays finite even on disjoint supports and saturates at ln 2 there.
                </p>
              </details>
              <p>KL is infinite exactly when some outcome has pᵢ &gt; 0 and qᵢ = 0. This lesson reports that as ∞ rather than clamping to a large finite number, because the distinction drives real modelling choices (smoothing, label smoothing, support coverage).</p>
              <p>JS divergence averages each distribution against their mixture m = (p+q)/2, so it is always finite and bounded by ln 2, saturating when supports are disjoint. Mutual information and continuous densities are deliberately out of scope here; the discrete formulas above are the ones cross-entropy losses sum over classes.</p>
              <p>Raw weights are finite numbers in [0, 10], normalized before any quantity is computed; each distribution needs at least one positive weight. Arithmetic is JavaScript double precision with the standard 0·ln 0 = 0 convention.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html" target="_blank" rel="noreferrer">SciPy entropy reference</a> — KL divergence and cross-entropy conventions used here.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Vaswani et al. (2017), Attention Is All You Need</a> — whose output distributions are trained with exactly this cross-entropy.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, KL-direction prediction, step strip, expandable decomposition derivation, distribution highlighting, Python export) · live computation uses only the current browser page. Next: watch these quantities become the logistic-regression loss in the classical ML lab.</p>
        <p>
          <Link href="/labs/foundations/svd" className="underline underline-offset-4 hover:text-foreground">← SVD and low-rank approximation</Link>
          {" · "}
          <Link href="/labs/ml/logistic-regression" className="underline underline-offset-4 hover:text-foreground">Next: cross-entropy as a training loss →</Link>
        </p>
      </footer>
    </div>
  );
}
