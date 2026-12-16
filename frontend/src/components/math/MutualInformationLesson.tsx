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
  MUTUAL_INFORMATION_LIMITS,
  type MutualInformationInspection,
} from "@confluence/math-core/mutual-information-core";

type Preset = "noisy" | "independent" | "perfect";

const PRESETS: Record<Preset, number[][]> = {
  noisy: [[6, 1, 0.5], [1, 6, 1], [0.5, 1, 6]],
  independent: [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
  perfect: [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isMutualInformationInspection(value: unknown, joint: number[][]): value is MutualInformationInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["jointWeights", "joint", "marginalX", "marginalY", "entropyX", "entropyY", "jointEntropy", "mutualInformation", "mutualInformationBits", "decompositionResidual", "conditionalEntropyXGivenY", "conditionalEntropyYGivenX", "normalizedMutualInformation", "conditionalYGivenX"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (JSON.stringify(result.jointWeights) !== JSON.stringify(joint)) return false;
  if (!isFiniteNumber(result.mutualInformation) || (result.mutualInformation as number) < -1e-12) return false;
  if (!isFiniteNumber(result.decompositionResidual) || (result.decompositionResidual as number) > 1e-9) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!isFiniteNumber(result.conditionalEntropyXGivenY) || (result.conditionalEntropyXGivenY as number) < -1e-12) return false;
  if (!close(result.conditionalEntropyXGivenY, (result.jointEntropy as number) - (result.entropyY as number))) return false;
  if (!Array.isArray(result.joint) || result.joint.length !== 3) return false;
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

const MI_TEX = "I(X;Y) = \\sum_{x,y} P(x,y)\\,\\ln\\dfrac{P(x,y)}{P(x)\\,P(y)}";
const DECOMP_TEX = "I(X;Y) = H(X) + H(Y) - H(X,Y) = H(X) - H(X\\mid Y)";

type HeatGroup = "joint" | "marginals";

function JointHeatmap({ result, activeGroup, onToggleGroup }: {
  result: MutualInformationInspection;
  activeGroup: HeatGroup | null;
  onToggleGroup: (group: HeatGroup) => void;
}) {
  const max = Math.max(...result.joint.flat(), 1e-12);
  const opacityFor = (group: HeatGroup) => (activeGroup === null || activeGroup === group ? 1 : 0.15);
  return (
    <figure aria-labelledby="joint-caption">
      <div className="grid grid-cols-4 gap-1 rounded-lg border border-border bg-background p-3" role="img" aria-label="Joint probability heatmap with row and column marginals">
        <div className="flex items-center justify-center font-mono text-xs text-muted-foreground">P(x,y)</div>
        {[0, 1, 2].map((j) => (
          <div key={`h-${j}`} className="flex items-center justify-center font-mono text-xs text-muted-foreground">y={j}</div>
        ))}
        {result.joint.map((row, i) => (
          <>
            <div key={`r-${i}`} className="flex items-center justify-center font-mono text-xs text-muted-foreground">x={i}</div>
            {row.map((probability, j) => (
              <div
                key={`${i}-${j}`}
                className="flex h-14 items-center justify-center rounded font-mono text-sm tabular-nums"
                style={{
                  backgroundColor: `rgba(37, 99, 235, ${(0.06 + (probability / max) * 0.8).toFixed(3)})`,
                  color: probability / max > 0.55 ? "#fff" : undefined,
                  opacity: opacityFor("joint"),
                }}
              >
                {probability.toFixed(3)}
              </div>
            ))}
          </>
        ))}
        <div className="flex items-center justify-center font-mono text-xs text-muted-foreground" style={{ opacity: opacityFor("marginals") }}>P(y)</div>
        {result.marginalY.map((value, j) => (
          <div key={`my-${j}`} className="flex items-center justify-center font-mono text-sm tabular-nums" style={{ opacity: opacityFor("marginals") }}>{value.toFixed(3)}</div>
        ))}
      </div>
      <figcaption id="joint-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span>Normalized joint P(x, y) (rows x, columns y); bottom row is the y marginal. Row marginal P(x) = [{result.marginalX.map((v) => v.toFixed(3)).join(", ")}].</span>
        <button type="button" aria-pressed={activeGroup === "joint"} onClick={() => onToggleGroup("joint")} className={`inline-flex items-center rounded px-1 ${activeGroup === "joint" ? "bg-primary/10" : ""}`}>joint cells</button>
        <button type="button" aria-pressed={activeGroup === "marginals"} onClick={() => onToggleGroup("marginals")} className={`inline-flex items-center rounded px-1 ${activeGroup === "marginals" ? "bg-primary/10" : ""}`}>y marginal row</button>
      </figcaption>
    </figure>
  );
}

export function MutualInformationLesson() {
  const [joint, setJoint] = useState<number[][]>(PRESETS.noisy);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<HeatGroup | null>(null);
  const [prediction, setPrediction] = useState<"zero" | "small" | "large" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleGroup = (group: HeatGroup) => setActiveGroup((current) => (current === group ? null : group));
  const equationHtml = useMemo(() => ({
    mi: katex.renderToString(MI_TEX, { throwOnError: false }),
    decomp: katex.renderToString(DECOMP_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<MutualInformationInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "mutual-information": () => new Worker(new URL("./mutual-information.worker.ts", import.meta.url), { type: "module", name: "confluence-mutual-information" }),
  });
  const result = computedResult && JSON.stringify(computedResult.jointWeights) === JSON.stringify(joint) ? computedResult : null;

  const jointKey = JSON.stringify(joint);
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const requestJoint = JSON.parse(jointKey) as number[][];
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<MutualInformationInspection>("mutual-information", { joint: requestJoint }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "mutual-information" || !isMutualInformationInspection(returned, requestJoint)) {
          throw new Error("The local mutual-information worker returned a result that does not match these weights.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local mutual-information calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [jointKey]);

  const challengePassed = Boolean(result && result.mutualInformation >= 1);
  const actualMiBand: "zero" | "small" | "large" | null = !result ? null
    : result.mutualInformation <= 1e-12 ? "zero" : result.mutualInformation < 0.5 ? "small" : "large";
  const predictionPassed = prediction !== null && actualMiBand !== null && prediction === actualMiBand;
  const choosePreset = (preset: Preset) => {
    setJoint(PRESETS[preset].map((row) => [...row]));
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
  const setWeight = (i: number, j: number, value: number) => {
    const normalized = Math.max(0, Math.min(MUTUAL_INFORMATION_LIMITS.maxWeight, value));
    setJoint((current) => current.map((row, ri) => row.map((weight, ci) => (ri === i && ci === j ? normalized : weight))));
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
    downloadText("mutual-information-recompute.py", [
      "# Recompute the current lesson joint distribution in plain Python and compare.",
      "import math",
      "",
      `weights = [${joint.map((row) => `[${row.join(", ")}]`).join(", ")}]`,
      "total = sum(sum(row) for row in weights)",
      "P = [[w / total for w in row] for row in weights]",
      "px = [sum(row) for row in P]",
      "py = [sum(P[i][j] for i in range(3)) for j in range(3)]",
      "mi = sum(P[i][j] * math.log(P[i][j] / (px[i] * py[j])) for i in range(3) for j in range(3) if P[i][j] > 0)",
      `print(f"I(X;Y)={mi:.4f} nats (lesson computed: ${result.mutualInformation.toFixed(4)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · information theory</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Mutual information: how much one variable tells you about another</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Edit a joint distribution over two three-outcome variables. When X and Y are independent the joint factors into its marginals and mutual information is exactly zero; when Y determines X it reaches the full entropy of either variable. MI is the quantity behind feature relevance, channel capacity and the information bottleneck.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Compare the joint P(x, y) against what independence would predict, P(x)·P(y). Where the joint concentrates beyond the product of its marginals, the variables are telling each other something — MI totals that surplus in nats. Equivalently, MI = H(X) − H(X|Y): the uncertainty about X that Y removes. Predict first: flattening every weight to 1 makes MI vanish — which single change restores the most information?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the joint distribution currently shown, predict how much mutual information it carries: zero (independent), under half a nat, or at least half a nat — then check against the computed I(X;Y). Changing any weight resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Mutual information prediction">
          {(["zero", "small", "large"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "zero" ? "zero (independent)" : option === "small" ? "under 0.5 nats" : "at least 0.5 nats"}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualMiBand && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: I(X;Y) = ${result.mutualInformation.toFixed(4)} nats (${actualMiBand === "zero" ? "the joint factors into its marginals" : "concentration beyond independence is carrying real information"}).`
            : `Not this time: I(X;Y) = ${result.mutualInformation.toFixed(4)} nats (${actualMiBand}). Compare each joint cell with P(x)·P(y) in the formula table — surplus concentration is exactly what MI totals.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the joint weights</strong> — drag cells or pick a starting pattern; normalization and all quantities recompute in the worker.</li>
          <li><strong className="text-foreground">2. Compare joint vs product of marginals</strong> — per-cell surplus terms show where the information lives.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then carry at least one nat below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the joint weights</h2><p className="mt-1 text-sm text-muted-foreground">Weights are normalized to probabilities in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("noisy")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("noisy")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Noisy channel</button>
              <button type="button" onClick={() => choosePreset("independent")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Independent</button>
              <button type="button" onClick={() => choosePreset("perfect")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Perfectly coupled</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-3">
            {joint.map((row, i) => (
              <div key={i} className="grid grid-cols-3 gap-3">
                {row.map((value, j) => (
                  <label key={j} className="text-sm">
                    <span className="flex justify-between gap-2 text-muted-foreground"><span>w(x={i}, y={j})</span><output>{value.toFixed(1)}</output></span>
                    <input
                      aria-label={`Joint weight x=${i} y=${j}`}
                      type="range"
                      min={0}
                      max={MUTUAL_INFORMATION_LIMITS.maxWeight}
                      step={0.5}
                      value={value}
                      onChange={(event) => setWeight(i, j, Number(event.target.value))}
                      className="mt-1 w-full accent-blue-600"
                    />
                  </label>
                ))}
              </div>
            ))}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these information quantities in a local browser worker…" : computeError || "Waiting for a local result."
                : result.mutualInformation <= 1e-12
                  ? "MI is zero: the joint equals the product of its marginals everywhere, so knowing Y tells you nothing about X. H(X|Y) = H(X) exactly."
                  : `Knowing Y removes ${result.mutualInformation.toFixed(4)} nats of uncertainty about X: H(X|Y) = ${result.conditionalEntropyXGivenY.toFixed(4)} vs H(X) = ${result.entropyX.toFixed(4)} unaided. The decomposition H(X)+H(Y)−H(X,Y) reproduces MI to ${result.decompositionResidual.toExponential(1)} — the identity, verified numerically.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed information quantities</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · all entropies in nats unless labeled bits.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><JointHeatmap result={result} activeGroup={activeGroup} onToggleGroup={toggleGroup} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="Mutual information I(X;Y)" value={`${result.mutualInformation.toFixed(4)} nats`} description={`${result.mutualInformationBits.toFixed(4)} bits. Zero iff independent.`} />
              <NumberMetric label="H(X)" value={result.entropyX.toFixed(4)} description="Marginal entropy of X (max ln 3 ≈ 1.0986)." />
              <NumberMetric label="H(Y)" value={result.entropyY.toFixed(4)} description="Marginal entropy of Y." />
              <NumberMetric label="H(X, Y)" value={result.jointEntropy.toFixed(4)} description="Joint entropy over all 9 cells." />
              <NumberMetric label="H(X | Y)" value={result.conditionalEntropyXGivenY.toFixed(4)} description="Remaining uncertainty about X after seeing Y." />
              <NumberMetric label="H(Y | X)" value={result.conditionalEntropyYGivenX.toFixed(4)} description="Remaining uncertainty about Y after seeing X." />
              <NumberMetric label="Normalized MI" value={result.normalizedMutualInformation === null ? "undefined" : result.normalizedMutualInformation.toFixed(4)} description="MI / min(H(X), H(Y)); 1 when one variable determines the other." />
              <NumberMetric label="Decomposition residual" value={result.decompositionResidual.toExponential(2)} description="|direct MI − (H(X)+H(Y)−H(X,Y))|; identity check." />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Conditional distributions P(y|x)</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Given X</th><th className="px-3 py-2">P(y=0|x)</th><th className="px-3 py-2">P(y=1|x)</th><th className="px-3 py-2">P(y=2|x)</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {result.conditionalYGivenX.map((row, i) => (
                    <tr key={i}>
                      <th scope="row" className="px-3 py-2 font-medium">x = {i}</th>
                      {row.map((value, j) => (
                        <td key={j} className="px-3 py-2 font-mono">{value.toFixed(3)}</td>
                      ))}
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
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Mutual information" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "mutual-information",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "mutual-information" },
              config_field: "config",
              payload: { config: { joint }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing these information quantities in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Carry at least one nat</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">From the independent preset (MI = 0), concentrate the joint weights onto a matching pattern until I(X;Y) reaches at least 1 nat. The perfectly-coupled preset shows the ceiling (ln 3 ≈ 1.099).</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current joint</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: I(X;Y) = ${result.mutualInformation.toFixed(4)} nats (${result.mutualInformationBits.toFixed(3)} bits).` : `Not yet: I(X;Y) = ${result.mutualInformation.toFixed(4)} nats. Concentrate mass where x and y agree (grow the diagonal, shrink off-diagonal) and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="mutual information definition" dangerouslySetInnerHTML={{ __html: equationHtml.mi }} /> nats, identically <span role="math" aria-label="entropy decomposition" dangerouslySetInnerHTML={{ __html: equationHtml.decomp }} />. The lesson computes the direct sum and reports its deviation from the decomposition as a built-in identity check.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): MI as the KL gap to independence</summary>
                <p className="mt-2 text-xs leading-5">
                  Expand the log in the definition: ln[P(x,y)/(P(x)P(y))] = ln P(x,y) − ln P(x) − ln P(y). Summing against the joint gives −H(X,Y) + H(X) + H(Y) — the decomposition identity, verified numerically on every run above. The same sum is exactly the KL divergence between the joint distribution and the product of its marginals: zero precisely when the joint factors (independence), positive whenever knowledge of one variable sharpens the other. Conditioning identity: H(X) − H(X|Y) rewrites each term as an average of pointwise KL gaps between P(x|y) and P(x), which is the uncertainty Y removes, term by term.
                </p>
              </details>
              <p>MI is zero exactly under independence and bounded above by min(H(X), H(Y)) ≤ ln 3 for three outcomes; normalized MI divides by that bound (undefined when an entropy is zero, e.g. a constant variable — reported, not defaulted).</p>
              <p>Weights are normalized before use (any positive scale works); zero cells are true zeros, contributing no terms. Continuous MI estimation from samples is a different, harder problem (density estimation) and is out of scope here — this lesson is exact discrete arithmetic.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html" target="_blank" rel="noreferrer">SciPy entropy reference</a> — entropy/KL conventions behind MI.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Vaswani et al. (2017), Attention Is All You Need</a> — attention can be read as learned information routing between tokens.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, MI-band prediction, step strip, expandable KL-to-independence derivation, heatmap highlighting, Python export) · live computation uses only the current browser page. Next: feature selection scores candidates by exactly this quantity against the label.</p>
        <p>
          <Link href="/labs/foundations/information-theory" className="underline underline-offset-4 hover:text-foreground">← Information theory</Link>
          {" · "}
          <Link href="/labs/ml/classical" className="underline underline-offset-4 hover:text-foreground">Next: information gain in decision trees →</Link>
        </p>
      </footer>
    </div>
  );
}
