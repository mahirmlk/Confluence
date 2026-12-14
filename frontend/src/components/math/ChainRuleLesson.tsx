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
  CHAIN_RULE_ACTIVATIONS,
  CHAIN_RULE_LIMITS,
  type ChainRuleInspection,
} from "@confluence/math-core/chain-rule-core";

type Preset = "identity-fit" | "sigmoid-fit" | "dead-relu";

const PRESETS: Record<Preset, { x: number; w: number; b: number; target: number; lr: number; activation: string }> = {
  "identity-fit": { x: 2, w: 3, b: 1, target: 4, lr: 0.1, activation: "identity" },
  "sigmoid-fit": { x: 1, w: 0, b: 0, target: 1, lr: 0.5, activation: "sigmoid" },
  "dead-relu": { x: 2, w: -1, b: 0.5, target: 1, lr: 0.5, activation: "relu" },
};

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isChainRuleInspection(
  value: unknown,
  request: { x: number; w: number; b: number; target: number; lr: number; activation: string },
): value is ChainRuleInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["x", "w", "b", "target", "lr", "activation", "preActivation", "z", "error", "loss", "localDerivatives", "gradients", "finiteDifferenceGradW", "finiteDifferenceDeviation", "gradientStep", "isDeadRelu"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.x !== request.x || result.w !== request.w || result.b !== request.b
    || result.target !== request.target || result.lr !== request.lr || result.activation !== request.activation) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!close(result.preActivation, request.w * request.x + request.b)) return false;
  if (!isFiniteNumber(result.z) || !isFiniteNumber(result.loss)) return false;
  if (!close(result.error, (result.z as number) - request.target)) return false;
  if (!close(result.loss, 0.5 * (result.error as number) ** 2)) return false;
  const derivatives = result.localDerivatives as Record<string, unknown> | null;
  const gradients = result.gradients as Record<string, unknown> | null;
  if (!derivatives || typeof derivatives !== "object" || !gradients || typeof gradients !== "object") return false;
  if (!close(derivatives.dLossDZ, Number(result.error))) return false;
  if (!close(gradients.dLdW, Number(derivatives.dPreDW) * Number(derivatives.dActivationDPre) * Number(derivatives.dLossDZ))) return false;
  if (!close(gradients.dLdB, Number(derivatives.dActivationDPre) * Number(derivatives.dLossDZ))) return false;
  if (!isFiniteNumber(result.finiteDifferenceDeviation) || (result.finiteDifferenceDeviation as number) > 1e-6) return false;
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

const FORWARD_TEX = "\\text{pre} = wx + b,\\qquad z = \\operatorname{act}(\\text{pre}),\\qquad L = \\tfrac{1}{2}(z-t)^2";
const BACKWARD_TEX = "\\frac{dL}{dw} = (z-t)\\cdot \\operatorname{act}'(\\text{pre})\\cdot x,\\qquad \\frac{dL}{db} = (z-t)\\cdot \\operatorname{act}'(\\text{pre}),\\qquad \\frac{dL}{dx} = (z-t)\\cdot \\operatorname{act}'(\\text{pre})\\cdot w";

type ChainNode = "input" | "preactivation" | "activation" | "loss";

function ChainDiagram({ result, activeNode, onToggleNode }: {
  result: ChainRuleInspection;
  activeNode: ChainNode | null;
  onToggleNode: (node: ChainNode) => void;
}) {
  const nodes: Array<{ id: ChainNode; label: string; value: number }> = [
    { id: "input", label: "x", value: result.x },
    { id: "preactivation", label: "w·x + b", value: result.preActivation },
    { id: "activation", label: result.activation, value: result.z },
    { id: "loss", label: "½(z−t)²", value: result.loss },
  ];
  const opacityFor = (node: ChainNode) => (activeNode === null || activeNode === node ? 1 : 0.2);
  return (
    <figure aria-labelledby="chain-caption">
      <div className="flex flex-wrap items-center gap-2" role="img" aria-label={`Forward chain: x ${result.x}, pre-activation ${result.preActivation.toFixed(3)}, output ${result.z.toFixed(3)}, loss ${result.loss.toFixed(3)}`}>
        {nodes.map((node, index) => (
          <div key={node.id} className="flex items-center gap-2" style={{ opacity: opacityFor(node.id) }}>
            <div className="rounded-lg border border-border bg-background px-3 py-2 text-center">
              <div className="font-mono text-xs text-muted-foreground">{node.label}</div>
              <div className="font-mono text-base tabular-nums">{node.value.toFixed(3)}</div>
            </div>
            {index < nodes.length - 1 && <span aria-hidden="true" className="text-muted-foreground">→</span>}
          </div>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" role="group" aria-label="Highlight a chain node">
        {nodes.map((node) => (
          <button key={node.id} type="button" aria-pressed={activeNode === node.id} onClick={() => onToggleNode(node.id)} className={`rounded px-1 font-mono ${activeNode === node.id ? "bg-primary/10" : ""}`}>{node.label}</button>
        ))}
      </div>
      <figcaption id="chain-caption" className="mt-2 text-xs text-muted-foreground">
        Forward pass left to right; gradients flow right to left, multiplying by each local derivative. w = {result.w}, b = {result.b}, target = {result.target}.
      </figcaption>
    </figure>
  );
}

export function ChainRuleLesson() {
  const [x, setX] = useState(PRESETS["identity-fit"].x);
  const [w, setW] = useState(PRESETS["identity-fit"].w);
  const [b, setB] = useState(PRESETS["identity-fit"].b);
  const [target, setTarget] = useState(PRESETS["identity-fit"].target);
  const [lr, setLr] = useState(PRESETS["identity-fit"].lr);
  const [activation, setActivation] = useState(PRESETS["identity-fit"].activation);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeNode, setActiveNode] = useState<ChainNode | null>(null);
  const [prediction, setPrediction] = useState<"positive" | "negative" | "zero" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleNode = (node: ChainNode) => setActiveNode((current) => (current === node ? null : node));
  const equationHtml = useMemo(() => ({
    forward: katex.renderToString(FORWARD_TEX, { throwOnError: false }),
    backward: katex.renderToString(BACKWARD_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<ChainRuleInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "chain-rule": () => new Worker(new URL("./chain-rule.worker.ts", import.meta.url), { type: "module", name: "confluence-chain-rule" }),
  });
  const result = computedResult
    && computedResult.x === x && computedResult.w === w && computedResult.b === b
    && computedResult.target === target && computedResult.lr === lr && computedResult.activation === activation
    ? computedResult
    : null;

  const requestKey = `${x}|${w}|${b}|${target}|${lr}|${activation}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [xPart, wPart, bPart, targetPart, lrPart] = requestKey.split("|").map(Number);
    const activationPart = requestKey.split("|")[5];
    const request = { x: xPart, w: wPart, b: bPart, target: targetPart, lr: lrPart, activation: activationPart };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<ChainRuleInspection>("chain-rule", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "chain-rule" || !isChainRuleInspection(returned, request)) {
          throw new Error("The local chain-rule worker returned a result that does not match these values.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local chain-rule calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const challengePassed = Boolean(result && activation === "relu" && Math.abs(result.gradients.dLdW) > 1e-9);
  const actualGradSign: "positive" | "negative" | "zero" | null = !result ? null
    : result.gradients.dLdW > 1e-9 ? "positive" : result.gradients.dLdW < -1e-9 ? "negative" : "zero";
  const predictionPassed = prediction !== null && actualGradSign !== null && prediction === actualGradSign;
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setX(next.x); setW(next.w); setB(next.b); setTarget(next.target); setLr(next.lr); setActivation(next.activation);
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
    downloadText("chain-rule-recompute.py", [
      "# Recompute the current lesson chain in plain Python and compare with the lesson readouts.",
      "import math",
      "",
      `x, w, b, t = ${x}, ${w}, ${b}, ${target}`,
      `activation = "${activation}"`,
      "pre = w * x + b",
      "z = {\"identity\": pre, \"relu\": max(pre, 0.0), \"sigmoid\": 1 / (1 + math.exp(-pre)), \"tanh\": math.tanh(pre)}[activation]",
      "dz_dpre = {\"identity\": 1.0, \"relu\": 1.0 if pre > 0 else 0.0, \"sigmoid\": z * (1 - z), \"tanh\": 1 - z * z}[activation]",
      "loss = 0.5 * (z - t) ** 2",
      "dLdW = (z - t) * dz_dpre * x",
      `print(f"loss={loss:.4f} (lesson computed: ${result.loss.toFixed(4)})")`,
      `print(f"dL/dw={dLdW:.4f} (lesson computed: ${result.gradients.dLdW.toFixed(4)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void) => (
    <label className="block text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output>{value.toFixed(2)}</output></span>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => { onChange(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
    </label>
  );

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · chain rule and automatic differentiation</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Backpropagation is the chain rule, scaled up</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Trainable systems are chains: inputs become pre-activations, activations become outputs, outputs become losses. The chain rule says the gradient for any early variable is the product of local derivatives along the path — and automatic differentiation is just that product computed node by node. This lesson makes every factor visible on a one-neuron chain, then checks the analytic gradient against finite differences.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Read the chain right to left. The loss complains about the output (dL/dz = z − target); the activation passes that complaint left scaled by its slope; the multiplication by x turns it into an instruction for w. If any local slope is zero — a dead ReLU, a saturated sigmoid — the whole product is zero and learning stops, no matter how wrong the answer is. Predict first: with the identity preset, if you double x while holding everything else, which gradients change?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the chain currently shown (activation {activation}, pre-activation {result?.preActivation.toFixed(2) ?? "…"}), predict the sign of dL/dw = (z−t)·act′(pre)·x, then check against the measured gradient. Changing any control resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Gradient sign prediction">
          {(["positive", "negative", "zero"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "zero" ? "zero (blocked)" : option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualGradSign && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: dL/dw = ${result.gradients.dLdW.toFixed(4)} is ${actualGradSign} — read it factor by factor: (${result.localDerivatives.dLossDZ.toFixed(3)}) × (${result.localDerivatives.dActivationDPre.toFixed(3)}) × (${result.localDerivatives.dPreDW.toFixed(3)}).`
            : `Not this time: dL/dw = ${result.gradients.dLdW.toFixed(4)} (${actualGradSign}) = (${result.localDerivatives.dLossDZ.toFixed(3)}) × (activation slope ${result.localDerivatives.dActivationDPre.toFixed(3)}) × (x = ${result.localDerivatives.dPreDW.toFixed(3)}). One zero factor blocks the whole product.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the chain</strong> — activation, scalars and learning rate; the worker recomputes forward + backward values.</li>
          <li><strong className="text-foreground">2. Read right to left</strong> — loss slope × activation slope × local factor; finite differences verify the product.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then revive the dead ReLU below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the chain</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("identity-fit")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("identity-fit")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Identity fit</button>
              <button type="button" onClick={() => choosePreset("sigmoid-fit")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Sigmoid at 0</button>
              <button type="button" onClick={() => choosePreset("dead-relu")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Dead ReLU</button>
            </div>
          </fieldset>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Activation</legend>
            <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label="Activation function">
              {CHAIN_RULE_ACTIVATIONS.map((candidate) => (
                <button
                  key={candidate}
                  type="button"
                  aria-pressed={activation === candidate}
                  onClick={() => { setActivation(candidate); touch(); }}
                  className={`rounded-lg border px-3 py-2 font-mono text-sm capitalize focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${activation === candidate ? "border-primary bg-secondary font-semibold" : "border-border hover:bg-secondary"}`}
                >
                  {candidate}
                </button>
              ))}
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {slider("Input x", x, -CHAIN_RULE_LIMITS.bound, CHAIN_RULE_LIMITS.bound, 0.25, setX)}
            {slider("Weight w", w, -CHAIN_RULE_LIMITS.bound, CHAIN_RULE_LIMITS.bound, 0.25, setW)}
            {slider("Bias b", b, -CHAIN_RULE_LIMITS.bound, CHAIN_RULE_LIMITS.bound, 0.25, setB)}
            {slider("Target t", target, -CHAIN_RULE_LIMITS.bound, CHAIN_RULE_LIMITS.bound, 0.25, setTarget)}
            {slider("Learning rate", lr, 0, CHAIN_RULE_LIMITS.maxLearningRate, 0.05, setLr)}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this chain in a local browser worker…" : computeError || "Waiting for a local result."
                : result.isDeadRelu
                  ? `The ReLU is dead: pre-activation ${result.preActivation.toFixed(2)} ≤ 0 gives slope 0, so every gradient is 0 even though the loss is ${result.loss.toFixed(3)}. Finite differences agree — this is a blocked path, not a converged one.`
                  : `dL/dw = ${result.gradients.dLdW.toFixed(4)} factors as (${result.localDerivatives.dLossDZ.toFixed(3)}) × (${result.localDerivatives.dActivationDPre.toFixed(3)}) × (${result.localDerivatives.dPreDW.toFixed(3)}). The finite-difference check matches to ${result.finiteDifferenceDeviation.toExponential(1)}, and one step at lr ${lr} moves the loss ${result.gradientStep.nextLoss < result.loss ? "down" : "up"} to ${result.gradientStep.nextLoss.toFixed(4)}.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Forward and backward values</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · gradients checked against central finite differences.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><ChainDiagram result={result} activeNode={activeNode} onToggleNode={toggleNode} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="Loss ½(z − t)²" value={result.loss.toFixed(4)} description={`Output ${result.z.toFixed(4)} vs target ${target.toFixed(2)} (error ${result.error.toFixed(4)}).`} />
              <NumberMetric label="dL/dw (analytic)" value={result.gradients.dLdW.toFixed(4)} description={`Finite-difference check ${result.finiteDifferenceGradW.toFixed(4)}; deviation ${result.finiteDifferenceDeviation.toExponential(1)}.`} />
              <NumberMetric label="dL/db" value={result.gradients.dLdB.toFixed(4)} description="Bias gradient: the chain without the ×x factor." />
              <NumberMetric label="dL/dx" value={result.gradients.dLdX.toFixed(4)} description="Gradient flowing back to the input (what earlier layers would receive)." />
              <NumberMetric label="Activation slope" value={result.localDerivatives.dActivationDPre.toFixed(4)} description={`${activation} derivative at pre-activation ${result.preActivation.toFixed(3)}.`} />
              <NumberMetric label="Loss after one step" value={result.gradientStep.nextLoss.toFixed(4)} description={`w′ = ${result.gradientStep.nextW.toFixed(3)}, b′ = ${result.gradientStep.nextB.toFixed(3)} at lr ${lr}.`} />
            </dl>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Local derivative factors in the backward product</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Factor</th><th className="px-3 py-2">Value</th><th className="px-3 py-2">Meaning</th></tr></thead>
                <tbody className="divide-y divide-border">
                  <tr><th scope="row" className="px-3 py-2 font-medium">dL/dz</th><td className="px-3 py-2 font-mono">{result.localDerivatives.dLossDZ.toFixed(4)}</td><td className="px-3 py-2">Loss slope at the output.</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">dz/dpre</th><td className="px-3 py-2 font-mono">{result.localDerivatives.dActivationDPre.toFixed(4)}</td><td className="px-3 py-2">Activation slope {result.isDeadRelu ? "(dead: blocks the chain)" : "at this pre-activation"}.</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">dpre/dw</th><td className="px-3 py-2 font-mono">{result.localDerivatives.dPreDW.toFixed(4)}</td><td className="px-3 py-2">Equals x by the multiplication rule.</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">dpre/db</th><td className="px-3 py-2 font-mono">{result.localDerivatives.dPreDB.toFixed(4)}</td><td className="px-3 py-2">Bias shifts pre-activation one-for-one.</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">dpre/dx</th><td className="px-3 py-2 font-mono">{result.localDerivatives.dPreDX.toFixed(4)}</td><td className="px-3 py-2">Equals w; the path back to earlier layers.</td></tr>
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Chain rule" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "chain-rule",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "chain-rule" },
              config_field: "config",
              payload: { config: { x, w, b, target, lr, activation }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this chain in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Revive the dead ReLU</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Load the Dead ReLU preset: every gradient is zero while the loss is large. Keeping the ReLU activation, move b (or w) until pre-activation is positive and dL/dw is genuinely nonzero — then check.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current chain</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: pre-activation is ${result.preActivation.toFixed(3)} and dL/dw = ${result.gradients.dLdW.toFixed(4)} — the path is open again.` : `Not yet: activation=${activation}, pre-activation=${result.preActivation.toFixed(3)}, dL/dw=${result.gradients.dLdW.toFixed(4)}. With ReLU selected, raise b past ${(-w * x).toFixed(2)} (or flip w) so w·x + b > 0.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Forward: <span role="math" aria-label="forward chain" dangerouslySetInnerHTML={{ __html: equationHtml.forward }} />. Backward: <span role="math" aria-label="backward products" dangerouslySetInnerHTML={{ __html: equationHtml.backward }} />.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): composing the local slopes</summary>
                <p className="mt-2 text-xs leading-5">
                  Each backward factor is one link of the chain: dL/dz = z − t (differentiating ½(z−t)²), dz/dpre = act′(pre) (the activation&apos;s own slope), dpre/dw = x and dpre/db = 1, dpre/dx = w (multiplication and shift rules from the derivatives lesson). The chain rule composes them by multiplication — the limit of ΔL/Δw factors through the intermediate increments Δz/Δpre · Δpre/Δw, and every factor stays visible here so a single zero (dead ReLU, saturated sigmoid) visibly blocks the whole product. Autodiff engines simply evaluate this same product node-by-node on larger graphs, accumulating contributions from every path.
                </p>
              </details>
              <p>Activations: identity (slope 1), sigmoid σ(pre) with σ′ = σ(1−σ) ≤ 0.25, tanh with slope 1 − tanh²(pre), ReLU with slope 1 above 0 and 0 at or below (the kink at 0 is assigned slope 0 by convention; finite differences near the kink are the one place analytic and numeric gradients legitimately disagree).</p>
              <p>The finite-difference check uses central differences with ε = 1e-6 on dL/dw and is reported as its deviation from the analytic gradient — agreement to ~1e-9 is the numerical proof the chain factors multiply correctly. One gradient step preview applies w′ = w − lr·dL/dw, b′ = b − lr·dL/db without committing anything.</p>
              <p>This is a single chain without branching; real autodiff graphs accumulate contributions from every path (the multivariate chain rule), and vector-Jacobian products generalize these scalar products. Scalars are bounded to [−5, 5] (lr to [0, 1]) so the arithmetic stays inspectable.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.pytorch.org/docs/stable/notes/extending.html" target="_blank" rel="noreferrer">PyTorch autograd reference</a> — how production frameworks implement this same chain at graph scale.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.gradient.html" target="_blank" rel="noreferrer">NumPy gradient reference</a> — finite-difference conventions behind the check above.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, gradient-sign prediction, step strip, expandable chain-rule derivation, diagram highlighting, Python export) · live computation uses only the current browser page. Next: watch this exact product rule train the XOR network in the neural lab, where the chain has layers.</p>
        <p>
          <Link href="/labs/foundations/matrices" className="underline underline-offset-4 hover:text-foreground">← Matrices and transformations</Link>
          {" · "}
          <Link href="/labs/neural" className="underline underline-offset-4 hover:text-foreground">Next: backpropagation training a real network →</Link>
        </p>
      </footer>
    </div>
  );
}
