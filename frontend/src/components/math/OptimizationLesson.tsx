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
  OPTIMIZATION_LIMITS,
  OPTIMIZATION_METHODS,
  type OptimizationInspection,
} from "@confluence/math-core/optimization-core";

type Preset = "ill-conditioned" | "round-bowl" | "gentle";

const PRESETS: Record<Preset, { a: number; b: number; startX: number; startY: number; method: string; lr: number; steps: number }> = {
  "ill-conditioned": { a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "gd", lr: 0.3, steps: 60 },
  "round-bowl": { a: 1, b: 1, startX: 2.5, startY: 2, method: "gd", lr: 0.2, steps: 40 },
  gentle: { a: 2, b: 1, startX: 1, startY: 2, method: "gd", lr: 0.2, steps: 30 },
};

const WIDTH = 440;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 3.2;
const SCALE = Math.min(CENTER_X, CENTER_Y) / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isOptimizationInspection(
  value: unknown,
  request: { a: number; b: number; startX: number; startY: number; method: string; lr: number; steps: number },
): value is OptimizationInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["a", "b", "startX", "startY", "method", "lr", "steps", "trajectory", "losses", "finalPoint", "finalValue", "finalGradientNorm", "diverged", "stepsExecuted", "conditionNumber"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.a !== request.a || result.b !== request.b || result.startX !== request.startX || result.startY !== request.startY
    || result.method !== request.method || result.lr !== request.lr || result.steps !== request.steps) return false;
  if (!Array.isArray(result.trajectory) || !Array.isArray(result.losses)) return false;
  if (result.trajectory.length !== result.losses.length) return false;
  if (!Number.isInteger(result.stepsExecuted) || result.stepsExecuted !== result.trajectory.length - 1) return false;
  const first = result.trajectory[0] as unknown[];
  if (!Array.isArray(first) || first[0] !== request.startX || first[1] !== request.startY) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!close(result.losses[0], 0.5 * (request.a * request.startX ** 2 + request.b * request.startY ** 2))) return false;
  if (!close(result.conditionNumber, Math.max(request.a, request.b) / Math.min(request.a, request.b))) return false;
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

const OBJ_TEX = "f(x,y) = \\tfrac{1}{2}(a x^2 + b y^2),\\qquad \\nabla f = (ax,\\, by)";
const GD_TEX = "p \\leftarrow p - \\eta\\,\\nabla f(p),\\qquad \\text{stable iff } \\eta < \\dfrac{2}{\\max(a,b)}";
const MOM_ADAM_TEX = "v \\leftarrow \\beta v - \\eta\\nabla f,\\quad p \\leftarrow p + v \\qquad\\text{(momentum)}";

type PlotElement = "contours" | "trajectory" | "start" | "optimum";

function ContourPlot({ result, activeElement, onToggleElement }: {
  result: OptimizationInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const levels = [0.25, 1, 4, 9];
  const trail = result.trajectory
    .filter((point) => Number.isFinite(point[0]) && Number.isFinite(point[1]))
    .map((point) => `${toX(Math.max(-30, Math.min(30, point[0]))).toFixed(2)},${toY(Math.max(-30, Math.min(30, point[1]))).toFixed(2)}`)
    .join(" ");
  const last = result.trajectory[result.trajectory.length - 1];
  const lastInside = Number.isFinite(last[0]) && Math.abs(last[0]) <= EXTENT && Math.abs(last[1]) <= EXTENT;
  return (
    <figure aria-labelledby="contour-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="optimization-contour-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="contour-title contour-desc">
          <title id="contour-title">Loss contours and optimizer trajectory</title>
          <desc id="contour-desc">Ellipses are level sets of f = 0.5(a x squared + b y squared); the origin at the center is the optimum. The amber path is the optimizer trajectory. Unequal curvatures stretch the ellipses and make plain gradient descent zig-zag across the valley.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {levels.map((level) => (
            <ellipse key={level} cx={CENTER_X} cy={CENTER_Y} rx={Math.sqrt((2 * level) / result.a) * SCALE} ry={Math.sqrt((2 * level) / result.b) * SCALE} fill="none" stroke="#94a3b8" strokeOpacity="0.55" strokeWidth="1.2" opacity={opacityFor("contours")} />
          ))}
          <line x1={toX(-EXTENT)} x2={toX(EXTENT)} y1={CENTER_Y} y2={CENTER_Y} stroke="currentColor" strokeOpacity="0.3" />
          <line x1={CENTER_X} x2={CENTER_X} y1={toY(-EXTENT)} y2={toY(EXTENT)} stroke="currentColor" strokeOpacity="0.3" />
          <text x={WIDTH - 12} y={CENTER_Y - 8} textAnchor="end" className="fill-muted-foreground" fontSize="9">x (dimensionless)</text>
          <text x={CENTER_X + 10} y={16} className="fill-muted-foreground" fontSize="9">y (dimensionless)</text>
          <polyline points={trail} fill="none" stroke="#d97706" strokeWidth="2" opacity={opacityFor("trajectory")} />
          <circle cx={toX(result.startX)} cy={toY(result.startY)} r="4" fill="#2563eb" opacity={opacityFor("start")} />
          {lastInside && <circle cx={toX(last[0])} cy={toY(last[1])} r="4.5" fill="#d97706" stroke="#fff" strokeWidth="1.5" opacity={opacityFor("trajectory")} />}
          <g opacity={opacityFor("optimum")}>
            <circle cx={CENTER_X} cy={CENTER_Y} r="4" fill="none" stroke="#15803d" strokeWidth="2" />
            <text x={CENTER_X + 8} y={CENTER_Y + 14} className="fill-muted-foreground" fontSize="10">optimum (0,0)</text>
          </g>
        </svg>
      </div>
      <figcaption id="contour-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "contours"} onClick={() => onToggleElement("contours")} className={`inline-flex items-center rounded px-1 ${activeElement === "contours" ? "bg-primary/10" : ""}`}>Ellipses: contour levels 0.25 / 1 / 4 / 9</button>
        <button type="button" aria-pressed={activeElement === "trajectory"} onClick={() => onToggleElement("trajectory")} className={`inline-flex items-center rounded px-1 ${activeElement === "trajectory" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />{result.method} trajectory ({result.stepsExecuted} steps)</button>
        <button type="button" aria-pressed={activeElement === "start"} onClick={() => onToggleElement("start")} className={`inline-flex items-center rounded px-1 ${activeElement === "start" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />start</button>
        <button type="button" aria-pressed={activeElement === "optimum"} onClick={() => onToggleElement("optimum")} className={`inline-flex items-center rounded px-1 ${activeElement === "optimum" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full border-2 border-green-700" />optimum (0,0)</button>
        {result.diverged && <span className="font-semibold text-red-700 dark:text-red-400">diverged — path left the window</span>}
      </figcaption>
    </figure>
  );
}

export function OptimizationLesson() {
  const [a, setA] = useState(PRESETS["ill-conditioned"].a);
  const [b, setB] = useState(PRESETS["ill-conditioned"].b);
  const [startX, setStartX] = useState(PRESETS["ill-conditioned"].startX);
  const [startY, setStartY] = useState(PRESETS["ill-conditioned"].startY);
  const [method, setMethod] = useState(PRESETS["ill-conditioned"].method);
  const [lr, setLr] = useState(PRESETS["ill-conditioned"].lr);
  const [steps, setSteps] = useState(PRESETS["ill-conditioned"].steps);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"diverges" | "converges" | "stalls" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    obj: katex.renderToString(OBJ_TEX, { throwOnError: false }),
    gd: katex.renderToString(GD_TEX, { throwOnError: false }),
    mom: katex.renderToString(MOM_ADAM_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<OptimizationInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    optimization: () => new Worker(new URL("./optimization.worker.ts", import.meta.url), { type: "module", name: "confluence-optimization" }),
  });
  const result = computedResult
    && computedResult.a === a && computedResult.b === b && computedResult.startX === startX && computedResult.startY === startY
    && computedResult.method === method && computedResult.lr === lr && computedResult.steps === steps
    ? computedResult
    : null;

  const requestKey = `${a}|${b}|${startX}|${startY}|${method}|${lr}|${steps}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const parts = requestKey.split("|");
    const request = {
      a: Number(parts[0]), b: Number(parts[1]), startX: Number(parts[2]), startY: Number(parts[3]),
      method: parts[4], lr: Number(parts[5]), steps: Number(parts[6]),
    };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<OptimizationInspection>("optimization", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "optimization" || !isOptimizationInspection(returned, request)) {
          throw new Error("The local optimization worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local optimization calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const challengePassed = Boolean(result && method === "adam" && !result.diverged && result.finalValue < 0.01);
  const actualOutcome: "diverges" | "converges" | "stalls" | null = !result ? null
    : result.diverged ? "diverges" : result.finalValue < 0.01 ? "converges" : "stalls";
  const predictionPassed = prediction !== null && actualOutcome !== null && prediction === actualOutcome;
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setA(next.a); setB(next.b); setStartX(next.startX); setStartY(next.startY); setMethod(next.method); setLr(next.lr); setSteps(next.steps);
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
  const exportFigure = () => {
    const svg = document.getElementById("optimization-contour-svg");
    if (!svg) return;
    downloadText("optimization-contours.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    downloadText("optimization-recompute.py", [
      "# Recompute the current lesson race with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `a, b = ${a}, ${b}`,
      `p = np.array([${startX}, ${startY}], dtype=float)`,
      `lr, steps, method = ${lr}, ${steps}, "${method}"`,
      "v = np.zeros(2); m = np.zeros(2); s = np.zeros(2)",
      "for t in range(1, steps + 1):",
      "    g = np.array([a * p[0], b * p[1]])",
      "    if method == \"gd\":",
      "        p = p - lr * g",
      "    elif method == \"momentum\":",
      "        v = 0.9 * v - lr * g; p = p + v",
      "    else:  # adam",
      "        m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g",
      "        p = p - lr * (m / (1 - 0.9**t)) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)",
      "    if not np.all(np.isfinite(p)) or np.linalg.norm(p) > 1e6:",
      "        break",
      `print(f"final f={0.5 * (a * p[0]**2 + b * p[1]**2):.4g} (lesson computed: ${result.diverged ? "diverged" : result.finalValue.toExponential(3)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void, format: (v: number) => string = (v) => v.toFixed(2)) => (
    <label className="block text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output>{format(value)}</output></span>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => { onChange(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
    </label>
  );

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · optimization</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Same valley, three ways down: GD, momentum and Adam</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Training is repeatedly following gradients downhill. On a stretched quadratic bowl you can see exactly why plain gradient descent zig-zags across stiff directions, why momentum smooths the path, and why Adam — which rescales each coordinate by its recent gradient size — survives learning rates that blow GD up.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Elliptical contours mean one direction is stiff (large curvature) and the other flat. GD must use a learning rate small enough for the stiff direction, so it crawls along the flat one — or diverges entirely if lr exceeds 2/curvature. Momentum accumulates velocity along the valley; Adam normalizes each coordinate, effectively learning a per-direction rate. Predict first: on the ill-conditioned preset with lr 0.3, which methods survive 60 steps?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current settings ({method} at lr {lr}, curvatures a={a}, b={b}), predict the outcome: diverge (overshoot past stability), converge (final loss below 0.01), or survive but stall above it. The GD stability limit is lr &lt; 2/max(a,b) = {(2 / Math.max(a, b)).toFixed(3)} — check your call against the measured run. Changing any control resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Optimizer outcome prediction">
          {(["diverges", "converges", "stalls"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualOutcome && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: ${method} ${result.diverged ? `diverged after ${result.stepsExecuted} steps` : `finished at f = ${result.finalValue.toExponential(3)}`} — ${actualOutcome} as predicted.`
            : `Not this time: ${method} actually ${actualOutcome} (final f = ${result.diverged ? "diverged" : result.finalValue.toExponential(3)}). Compare lr ${lr} with the GD stability limit ${(2 / Math.max(a, b)).toFixed(3)} for this valley.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set valley and method</strong> — curvatures, start, optimizer and lr; the worker races the trajectory live.</li>
          <li><strong className="text-foreground">2. Read the race</strong> — zig-zag vs smooth descent vs divergence, judged by condition number and the 2/max-curvature limit.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then survive the rate that kills GD below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Race the optimizers</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("ill-conditioned")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("ill-conditioned")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Ill-conditioned</button>
              <button type="button" onClick={() => choosePreset("round-bowl")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Round bowl</button>
              <button type="button" onClick={() => choosePreset("gentle")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Gentle</button>
            </div>
          </fieldset>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Optimizer</legend>
            <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label="Optimizer method">
              {OPTIMIZATION_METHODS.map((candidate) => (
                <button
                  key={candidate}
                  type="button"
                  aria-pressed={method === candidate}
                  onClick={() => { setMethod(candidate); touch(); }}
                  className={`rounded-lg border px-3 py-2 font-mono text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${method === candidate ? "border-primary bg-secondary font-semibold" : "border-border hover:bg-secondary"}`}
                >
                  {candidate === "gd" ? "gradient descent" : candidate}
                </button>
              ))}
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {slider("Curvature a (x² weight)", a, OPTIMIZATION_LIMITS.curvatureMin, OPTIMIZATION_LIMITS.curvatureMax, 0.25, setA)}
            {slider("Curvature b (y² weight)", b, OPTIMIZATION_LIMITS.curvatureMin, OPTIMIZATION_LIMITS.curvatureMax, 0.25, setB)}
            {slider("Start x", startX, -OPTIMIZATION_LIMITS.startBound, OPTIMIZATION_LIMITS.startBound, 0.25, setStartX)}
            {slider("Start y", startY, -OPTIMIZATION_LIMITS.startBound, OPTIMIZATION_LIMITS.startBound, 0.25, setStartY)}
            {slider("Learning rate", lr, 0.01, 1, 0.01, setLr)}
            {slider("Steps", steps, 1, OPTIMIZATION_LIMITS.maxSteps, 1, setSteps, (v) => `${Math.round(v)}`)}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Running this optimizer in a local browser worker…" : computeError || "Waiting for a local result."
                : result.diverged
                  ? `${method} diverged after ${result.stepsExecuted} steps: lr ${lr} exceeds the stability limit 2/max curvature ≈ ${(2 / Math.max(a, b)).toFixed(3)} for this valley. Lower lr or switch method — Adam rescales per-coordinate steps and survives rates GD cannot.`
                  : `${method} reached f = ${result.finalValue.toExponential(3)} after ${result.stepsExecuted} steps (gradient norm ${result.finalGradientNorm.toExponential(2)}). Condition number (max/min curvature) is ${result.conditionNumber.toFixed(1)} — higher means a more stretched valley and a harder race for plain GD.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Contours and trajectory</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · f(x, y) = ½(a·x² + b·y²), optimum at the origin.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><ContourPlot result={result} activeElement={activeElement} onToggleElement={toggleElement} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="Initial loss" value={result.losses[0].toFixed(4)} description={`At start (${result.startX}, ${result.startY}).`} />
              <NumberMetric label="Final loss" value={result.diverged ? "diverged" : result.finalValue.toExponential(3)} description={`After ${result.stepsExecuted} executed steps (${method}, lr ${lr}).`} />
              <NumberMetric label="Final point" value={`(${result.finalPoint[0].toFixed(3)}, ${result.finalPoint[1].toFixed(3)})`} description={result.diverged ? "Outside the plotted window / non-finite guard tripped." : "Distance to optimum is its norm."} />
              <NumberMetric label="Gradient norm" value={result.diverged ? "— (diverged)" : result.finalGradientNorm.toExponential(2)} description="‖∇f‖ at the final point; 0 only at the optimum." />
              <NumberMetric label="Condition number" value={result.conditionNumber.toFixed(2)} description="max(a,b)/min(a,b); 1 is a round bowl, 18+ is a narrow valley." />
              <NumberMetric label="GD stability limit" value={(2 / Math.max(a, b)).toFixed(3)} description="GD requires lr below this or it diverges on the stiff axis." />
            </dl>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Optimization contours" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "optimization",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "optimization" },
              config_field: "config",
              payload: { config: { a, b, startX, startY, method, lr, steps }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Running this optimizer in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Survive the rate that kills GD</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">On the ill-conditioned preset at lr 0.3, GD diverges. Switch to Adam (same start, curvatures and steps) and reach a final loss below 0.01 — Adam&apos;s per-coordinate rescaling is what saves the run.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current run</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: Adam finished at f = ${result.finalValue.toExponential(3)} after ${result.stepsExecuted} steps without diverging.` : `Not yet: method=${method}, diverged=${result.diverged}, final f=${result.diverged ? "diverged" : result.finalValue.toExponential(3)}. Load the ill-conditioned preset, switch to Adam, and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Objective <span role="math" aria-label="quadratic objective and gradient" dangerouslySetInnerHTML={{ __html: equationHtml.obj }} />. GD: <span role="math" aria-label="gradient descent update and stability limit" dangerouslySetInnerHTML={{ __html: equationHtml.gd }} /> — past that limit, each step overshoots further than the last.</p>
              <p>Momentum (β = 0.9): <span role="math" aria-label="momentum update" dangerouslySetInnerHTML={{ __html: equationHtml.mom }} />, accumulating velocity along consistent directions. Adam maintains bias-corrected first/second gradient moments (β₁ = 0.9, β₂ = 0.999, ε = 1e-8) and steps approximately lr·sign-like per coordinate, which is why its first step size is ≈ lr regardless of gradient scale.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): the 2/curvature stability limit</summary>
                <p className="mt-2 text-xs leading-5">
                  On one axis with curvature a, GD multiplies the coordinate by (1 − lr·a) each step: x ← x − lr·ax = (1−lr·a)x. Convergence needs |1 − lr·a| &lt; 1, i.e. 0 &lt; lr &lt; 2/a — and the stiffest axis (largest curvature) sets the binding limit lr &lt; 2/max(a,b). Near the limit the stiff coordinate flips sign every step (the visible zig-zag) while the flat coordinate crawls at rate (1 − lr·small) — conditioning, the ratio max/min curvature, is exactly the price of one shared learning rate. Momentum averages successive gradients so the zig-zag cancels while the valley direction accumulates; Adam normalizes each coordinate by its running gradient scale, removing the curvature ratio from the step size altogether.
                </p>
              </details>
              <p>Real loss surfaces are non-convex with saddles, noise and far more parameters; this quadratic isolates conditioning — the ratio between stiffest and flattest curvature — which is the part optimizers redesign around. Divergence is detected by a finite/1e6 guard and reported, never plotted as success.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.pytorch.org/docs/stable/optim.html" target="_blank" rel="noreferrer">PyTorch optimizers reference</a> — production GD/momentum/Adam conventions mirrored here.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noreferrer">Kingma &amp; Ba (2015), Adam: A Method for Stochastic Optimization</a> — the adaptive method raced above.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, outcome prediction, step strip, expandable stability derivation, plot highlighting, figure/Python export) · deterministic local computation; no randomness in objectives or updates. Next: watch these optimizers train the neural lab&apos;s XOR network.</p>
        <p>
          <Link href="/labs/foundations/derivatives" className="underline underline-offset-4 hover:text-foreground">← Derivatives and calculus</Link>
          {" · "}
          <Link href="/labs/neural" className="underline underline-offset-4 hover:text-foreground">Next: optimizers training a real network →</Link>
        </p>
      </footer>
    </div>
  );
}
