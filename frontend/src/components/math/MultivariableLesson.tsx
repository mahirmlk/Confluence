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
  MULTIVARIABLE_LIMITS,
  type MultivariableInspection,
} from "@confluence/math-core/multivariable-core";

type Preset = "bowl" | "saddle" | "twisted-bowl";

const PRESETS: Record<Preset, { a: number; b: number; c: number; d: number; e: number; x: number; y: number; thetaDeg: number }> = {
  bowl: { a: 1, b: 0, c: 1, d: -2, e: -2, x: 0, y: 0, thetaDeg: 0 },
  saddle: { a: 1, b: 0, c: -1, d: 0, e: 0, x: 1, y: 1, thetaDeg: 90 },
  "twisted-bowl": { a: 1, b: 1, c: 2, d: 0, e: 0, x: 1, y: 1, thetaDeg: 0 },
};

const WIDTH = 440;
const HEIGHT = 340;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 3;
const SCALE = Math.min(CENTER_X - 8, CENTER_Y - 8) / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isMultivariableInspection(
  value: unknown,
  request: { a: number; b: number; c: number; d: number; e: number; x: number; y: number; thetaDeg: number },
): value is MultivariableInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["a", "b", "c", "d", "e", "x", "y", "thetaDeg", "fx", "gradient", "gradientNorm", "hessian", "hessianDeterminant", "hessianTrace", "classification", "stationaryPoint", "directionalDerivative", "direction", "fdPartialX", "fdPartialY", "fdDeviationX", "fdDeviationY", "samples"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.a !== request.a || result.b !== request.b || result.c !== request.c || result.d !== request.d || result.e !== request.e
    || result.x !== request.x || result.y !== request.y || result.thetaDeg !== request.thetaDeg) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  const { a, b, c, d, e, x, y } = request;
  if (!close(result.fx, a * x * x + b * x * y + c * y * y + d * x + e * y)) return false;
  if (!Array.isArray(result.gradient) || result.gradient.length !== 2) return false;
  if (!close(result.gradient[0], 2 * a * x + b * y + d) || !close(result.gradient[1], b * x + 2 * c * y + e)) return false;
  if (!isFiniteNumber(result.fdDeviationX) || (result.fdDeviationX as number) > 1e-7) return false;
  if (!Array.isArray(result.samples) || result.samples.length !== 121) return false;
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

const POLY2_TEX = "f(x,y) = ax^2 + bxy + cy^2 + dx + ey";
const GRAD_TEX = "\\nabla f = \\begin{pmatrix} \\partial f/\\partial x \\\\ \\partial f/\\partial y \\end{pmatrix} = \\begin{pmatrix} 2ax + by + d \\\\ bx + 2cy + e \\end{pmatrix}";
const HESS_TEX = "H = \\begin{pmatrix} 2a & b \\\\ b & 2c \\end{pmatrix},\\qquad D_f u = \\nabla f \\cdot u";
const TAYLOR_TEX = "f(p+h) \\approx f(p) + \\nabla f(p)\\cdot h + \\tfrac{1}{2} h^{\\top} H h";

type PlotElement = "heatmap" | "gradient" | "direction" | "stationary" | "point";

function HeatmapPlot({ result, activeElement, onToggleElement }: {
  result: MultivariableInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const values = result.samples.map((sample) => sample[2]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = Math.max(max - min, 1e-12);
  const cell = (WIDTH - 16) / 11;
  const gridLeft = 8;
  const gridTop = 8;
  const pointX = gridLeft + ((result.x + EXTENT) / (2 * EXTENT)) * (WIDTH - 16);
  const pointY = gridTop + ((EXTENT - result.y) / (2 * EXTENT)) * (HEIGHT - 16);
  const gradScale = 14;
  return (
    <figure aria-labelledby="heat-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="multivariable-heatmap-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="heat-title heat-desc">
          <title id="heat-title">Function value heatmap with gradient and direction arrows</title>
          <desc id="heat-desc">Each cell color shows f(x, y) on an 11 by 11 grid over [-3, 3] squared, scaled between the grid minimum and maximum (both labeled in the table). The amber arrow is the gradient, the violet arrow the chosen direction; the ring marks the stationary point when one exists.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {result.samples.map((sample, index) => {
            const gx = index % 11;
            const gy = Math.floor(index / 11);
            const t = (sample[2] - min) / range;
            return (
              <rect
                key={index}
                x={gridLeft + gx * cell + 0.5}
                y={gridTop + (10 - gy) * cell + 0.5}
                width={cell - 1}
                height={cell - 1}
                fill={`rgba(37, 99, 235, ${(0.08 + t * 0.8).toFixed(3)})`}
                opacity={opacityFor("heatmap")}
              />
            );
          })}
          <line x1={pointX} y1={pointY} x2={pointX + result.direction[0] * 34} y2={pointY - result.direction[1] * 34} stroke="#7c3aed" strokeWidth="2.5" opacity={opacityFor("direction")} />
          <line x1={pointX} y1={pointY} x2={pointX + result.gradient[0] * gradScale} y2={pointY - result.gradient[1] * gradScale} stroke="#d97706" strokeWidth="2.5" opacity={opacityFor("gradient")} />
          {result.stationaryPoint && (
            <circle cx={gridLeft + ((result.stationaryPoint[0] + EXTENT) / (2 * EXTENT)) * (WIDTH - 16)} cy={gridTop + ((EXTENT - result.stationaryPoint[1]) / (2 * EXTENT)) * (HEIGHT - 16)} r="7" fill="none" stroke="#15803d" strokeWidth="2" opacity={opacityFor("stationary")} />
          )}
          <circle cx={pointX} cy={pointY} r="4.5" fill="#111827" stroke="#fff" strokeWidth="1.5" opacity={opacityFor("point")} />
        </svg>
      </div>
      <figcaption id="heat-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "heatmap"} onClick={() => onToggleElement("heatmap")} className={`inline-flex items-center rounded px-1 ${activeElement === "heatmap" ? "bg-primary/10" : ""}`}>Cell colour: f from {min.toFixed(2)} (pale) to {max.toFixed(2)} (deep blue)</button>
        <button type="button" aria-pressed={activeElement === "gradient"} onClick={() => onToggleElement("gradient")} className={`inline-flex items-center rounded px-1 ${activeElement === "gradient" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />gradient ∇f</button>
        <button type="button" aria-pressed={activeElement === "direction"} onClick={() => onToggleElement("direction")} className={`inline-flex items-center rounded px-1 ${activeElement === "direction" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-violet-600" />direction θ</button>
        {result.stationaryPoint && <button type="button" aria-pressed={activeElement === "stationary"} onClick={() => onToggleElement("stationary")} className={`inline-flex items-center rounded px-1 ${activeElement === "stationary" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full border-2 border-green-700" />stationary point</button>}
        <button type="button" aria-pressed={activeElement === "point"} onClick={() => onToggleElement("point")} className={`inline-flex items-center rounded px-1 ${activeElement === "point" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-slate-800" />evaluation point</button>
      </figcaption>
    </figure>
  );
}

export function MultivariableLesson() {
  const [a, setA] = useState(PRESETS.bowl.a);
  const [b, setB] = useState(PRESETS.bowl.b);
  const [c, setC] = useState(PRESETS.bowl.c);
  const [d, setD] = useState(PRESETS.bowl.d);
  const [e, setE] = useState(PRESETS.bowl.e);
  const [x, setX] = useState(PRESETS.bowl.x);
  const [y, setY] = useState(PRESETS.bowl.y);
  const [thetaDeg, setThetaDeg] = useState(PRESETS.bowl.thetaDeg);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"local-min" | "local-max" | "saddle" | "degenerate" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    poly: katex.renderToString(POLY2_TEX, { throwOnError: false }),
    grad: katex.renderToString(GRAD_TEX, { throwOnError: false }),
    hess: katex.renderToString(HESS_TEX, { throwOnError: false }),
    taylor: katex.renderToString(TAYLOR_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<MultivariableInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "multivariable-calculus": () => new Worker(new URL("./multivariable.worker.ts", import.meta.url), { type: "module", name: "confluence-multivariable" }),
  });
  const result = computedResult
    && computedResult.a === a && computedResult.b === b && computedResult.c === c && computedResult.d === d && computedResult.e === e
    && computedResult.x === x && computedResult.y === y && computedResult.thetaDeg === thetaDeg
    ? computedResult
    : null;

  const requestKey = `${a}|${b}|${c}|${d}|${e}|${x}|${y}|${thetaDeg}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const parts = requestKey.split("|").map(Number);
    const request = { a: parts[0], b: parts[1], c: parts[2], d: parts[3], e: parts[4], x: parts[5], y: parts[6], thetaDeg: parts[7] };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<MultivariableInspection>("multivariable-calculus", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "multivariable-calculus" || !isMultivariableInspection(returned, request)) {
          throw new Error("The local multivariable worker returned a result that does not match these coefficients.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local multivariable calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const stationaryDistance = result?.stationaryPoint
    ? Math.hypot(x - result.stationaryPoint[0], y - result.stationaryPoint[1])
    : null;
  const challengePassed = Boolean(result && stationaryDistance !== null && stationaryDistance <= 0.3);
  const predictionPassed = prediction !== null && result !== null && prediction === result.classification;
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setA(next.a); setB(next.b); setC(next.c); setD(next.d); setE(next.e); setX(next.x); setY(next.y); setThetaDeg(next.thetaDeg);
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
    const svg = document.getElementById("multivariable-heatmap-svg");
    if (!svg) return;
    downloadText("multivariable-heatmap.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    downloadText("multivariable-recompute.py", [
      "# Recompute the current lesson surface with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `a, b, c, d, e = ${a}, ${b}, ${c}, ${d}, ${e}`,
      `x, y, theta_deg = ${x}, ${y}, ${thetaDeg}`,
      "f = a*x*x + b*x*y + c*y*y + d*x + e*y",
      "grad = np.array([2*a*x + b*y + d, b*x + 2*c*y + e], dtype=float)",
      "H = np.array([[2*a, b], [b, 2*c]], dtype=float)",
      "u = np.array([np.cos(np.deg2rad(theta_deg)), np.sin(np.deg2rad(theta_deg))])",
      `print(f"f={f:.4f} (lesson computed: ${result.fx.toFixed(4)})")`,
      `print(f"gradient={grad} (lesson computed: ({result.gradient[0].toFixed(4)}, {result.gradient[1].toFixed(4)}))")`,
      `print(f"directional derivative={grad @ u:.4f} (lesson computed: ${result.directionalDerivative.toFixed(4)})")`,
      `print(f"Hessian det={np.linalg.det(H):.4f} (lesson computed: ${result.hessianDeterminant.toFixed(4)}, classification: ${result.classification})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const slider = (label: string, value: number, min: number, max: number, step: number, onChange: (next: number) => void) => (
    <label className="block text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output>{value.toFixed(2)}</output></span>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => { onChange(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
    </label>
  );
  const bound = MULTIVARIABLE_LIMITS.bound;

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · multivariable calculus</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Partials, gradients and the Hessian verdict</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Losses live in many dimensions. The gradient collects every partial derivative into the direction of steepest ascent; the Hessian — the matrix of second derivatives — judges stationary points: minimum, maximum, saddle, or degenerate. This lesson computes all of it exactly on a two-variable quadratic and checks partials against finite differences.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Each partial derivative is the single-variable slope along one axis, holding the other fixed — readable off the heatmap rows and columns. The gradient arrow combines them into the true uphill direction, and its magnitude tells you how much room is left to climb. When both partials vanish you are stationary, but only the Hessian can tell a valley floor from a mountain pass. Predict first: on the saddle preset, which way is up?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Classify the stationary point of the surface currently shown (a={a}, b={b}, c={c}) before looking at the verdict: is it a local minimum, local maximum, saddle, or degenerate? The Hessian determinant sign decides — check your call against the computed classification. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Stationary point classification prediction">
          {(["local-min", "local-max", "saddle", "degenerate"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: det(H) = ${result.hessianDeterminant.toFixed(4)} with H₁₁ = ${result.hessian[0][0]} classifies this stationary point as ${result.classification}.`
            : `Not this time: det(H) = ${result.hessianDeterminant.toFixed(4)}, H₁₁ = ${result.hessian[0][0]} — the computed classification is ${result.classification}. Sign of det(H) first, then H₁₁.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the surface and point</strong> — drag coefficients or (x, y); the worker recomputes partials, Hessian and classification.</li>
          <li><strong className="text-foreground">2. Read gradient vs Hessian</strong> — gradient norm says how far from stationary; det(H) signs say what kind of point awaits.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then park on the stationary point below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the surface and the point</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("bowl")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("bowl")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Bowl</button>
              <button type="button" onClick={() => choosePreset("saddle")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Saddle</button>
              <button type="button" onClick={() => choosePreset("twisted-bowl")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Twisted bowl</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {slider("Coefficient a (x²)", a, -bound, bound, 0.25, setA)}
            {slider("Coefficient b (xy cross-term)", b, -bound, bound, 0.25, setB)}
            {slider("Coefficient c (y²)", c, -bound, bound, 0.25, setC)}
            {slider("Linear d (x)", d, -bound, bound, 0.25, setD)}
            {slider("Linear e (y)", e, -bound, bound, 0.25, setE)}
            {slider("Point x", x, -bound, bound, 0.1, setX)}
            {slider("Point y", y, -bound, bound, 0.1, setY)}
            {slider("Direction θ (degrees)", thetaDeg, 0, 360, 5, setThetaDeg)}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these derivatives in a local browser worker…" : computeError || "Waiting for a local result."
                : result.classification === "saddle"
                  ? `Hessian determinant ${result.hessianDeterminant.toFixed(3)} < 0: a saddle. The gradient can vanish at the stationary point ${result.stationaryPoint ? `(${result.stationaryPoint.map((v) => v.toFixed(2)).join(", ")})` : ""} yet it is neither min nor max — descent must leave along the negative-curvature direction. Directional derivative at θ = ${thetaDeg}° is ${result.directionalDerivative.toFixed(3)}.`
                  : `Gradient (${result.gradient.map((v) => v.toFixed(3)).join(", ")}) points uphill with norm ${result.gradientNorm.toFixed(3)}; finite differences agree to ${Math.max(result.fdDeviationX, result.fdDeviationY).toExponential(1)}. Hessian verdict: ${result.classification} (det ${result.hessianDeterminant.toFixed(3)}).`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Gradient, Hessian and stationary point</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · f(x, y) = a·x² + b·xy + c·y² + d·x + e·y.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><HeatmapPlot result={result} activeElement={activeElement} onToggleElement={toggleElement} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="f(x, y)" value={result.fx.toFixed(4)} description={`At (${result.x.toFixed(2)}, ${result.y.toFixed(2)}).`} />
              <NumberMetric label="∂f/∂x" value={result.gradient[0].toFixed(4)} description={`Finite-difference check ${result.fdPartialX.toFixed(4)}.`} />
              <NumberMetric label="∂f/∂y" value={result.gradient[1].toFixed(4)} description={`Finite-difference check ${result.fdPartialY.toFixed(4)}.`} />
              <NumberMetric label="Hessian determinant" value={result.hessianDeterminant.toFixed(4)} description={`H = [[${result.hessian[0][0]}, ${result.hessian[0][1]}], [${result.hessian[1][0]}, ${result.hessian[1][1]}]].`} />
              <NumberMetric label="Classification" value={result.classification} description="Sign of det(H) with H₁₁ decides min/max/saddle/degenerate." />
              <NumberMetric label="Stationary point" value={result.stationaryPoint ? `(${result.stationaryPoint.map((v) => v.toFixed(3)).join(", ")})` : "none (det = 0)"} description="Solved H·p = −(d, e) exactly when det ≠ 0." />
              <NumberMetric label={`Directional derivative θ=${thetaDeg}°`} value={result.directionalDerivative.toFixed(4)} description="∇f · u for unit direction u = (cos θ, sin θ)." />
              <NumberMetric label="Gradient norm" value={result.gradientNorm.toFixed(4)} description="Steepest-ascent rate; zero exactly at stationary points." />
            </dl>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Multivariable calculus" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "multivariable-calculus",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "multivariable-calculus" },
              config_field: "config",
              payload: { config: { a, b, c, d, e, x, y, thetaDeg }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing these derivatives in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Park on the stationary point</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">With the bowl preset, move (x, y) onto the stationary point (within 0.3). Watch both partials — and the gradient norm — collapse to zero together.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current point</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: (${x.toFixed(2)}, ${y.toFixed(2)}) is within 0.3 of the stationary point (${result.stationaryPoint?.map((v) => v.toFixed(2)).join(", ")}), gradient norm ${result.gradientNorm.toFixed(3)}.` : result.stationaryPoint ? `Not yet: stationary point is (${result.stationaryPoint.map((v) => v.toFixed(2)).join(", ")}); you are at (${x.toFixed(2)}, ${y.toFixed(2)}), distance ${stationaryDistance?.toFixed(2) ?? "—"}.` : "This surface has no stationary point (det = 0) — load the bowl preset first."}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Surface: <span role="math" aria-label="quadratic surface" dangerouslySetInnerHTML={{ __html: equationHtml.poly }} />. Partials and Hessian: <span role="math" aria-label="gradient and Hessian" dangerouslySetInnerHTML={{ __html: equationHtml.grad }} /> and <span role="math" aria-label="Hessian matrix and directional derivative" dangerouslySetInnerHTML={{ __html: equationHtml.hess }} /> — the cross-term b·xy contributes to both partials, and H is constant for a quadratic.</p>
              <p>Classification: det(H) &gt; 0 with H₁₁ &gt; 0 → local min; det(H) &gt; 0 with H₁₁ &lt; 0 → local max; det(H) &lt; 0 → saddle; det(H) = 0 → degenerate (second-order test inconclusive — here reported honestly instead of guessed).</p>
              <p>Directional derivative along unit u is ∇f·u, maximized at θ aligned with ∇f (value = ‖∇f‖) and zero perpendicular to it. Finite-difference checks use central differences with ε = 1e-6 on each partial separately.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): steepest ascent and the Hessian verdict</summary>
                <p className="mt-2 text-xs leading-5">
                  Along a unit direction u, the rate of change is ∇f·u. By Cauchy–Schwarz, ∇f·u ≤ ‖∇f‖·‖u‖ = ‖∇f‖, with equality exactly when u is parallel to ∇f — so the gradient is the steepest-ascent direction and its norm the best achievable rate. At a stationary point (∇f = 0) the sign of change is decided by the quadratic term of Taylor&apos;s expansion, <span role="math" aria-label="Taylor expansion" dangerouslySetInnerHTML={{ __html: equationHtml.taylor }} />: if H is positive definite (det &gt; 0, H₁₁ &gt; 0) every direction curves up (local min); negative definite reverses (local max); indefinite (det &lt; 0) means some directions curve up and others down (saddle); det = 0 leaves higher-order terms in charge — degenerate, honestly reported rather than guessed.
                </p>
              </details>
              <p>Coefficients and point bounded to [−3, 3]; the heatmap shows exact f on an 11×11 grid from −3 to 3, colour-scaled between grid min/max (labeled). Jacobian/Hessian structure generalizes: for vector outputs the gradient becomes a Jacobian matrix, the direct ancestor of backprop&apos;s Jacobian products.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html" target="_blank" rel="noreferrer">SciPy minimize reference</a> — where Hessian classification meets practice.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html" target="_blank" rel="noreferrer">NumPy det reference</a> — determinant sign conventions used in the classification.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, classification prediction, step strip, expandable steepest-ascent/Taylor derivation, plot highlighting, figure/Python export) · live computation uses only the current browser page. Next: the optimization lesson races GD/momentum/Adam down exactly this kind of valley.</p>
        <p>
          <Link href="/labs/foundations/derivatives" className="underline underline-offset-4 hover:text-foreground">← Derivatives and calculus</Link>
          {" · "}
          <Link href="/labs/foundations/optimization" className="underline underline-offset-4 hover:text-foreground">Next: optimization contours →</Link>
        </p>
      </footer>
    </div>
  );
}
