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
  DERIVATIVES_LIMITS,
  type DerivativesInspection,
} from "@confluence/math-core/derivatives-core";

type Preset = "cubic-hill" | "quadratic-bowl" | "linear";

const PRESETS: Record<Preset, { a: number; b: number; c: number; d: number; x: number }> = {
  "cubic-hill": { a: -1, b: 0, c: 3, d: 0, x: 0.5 },
  "quadratic-bowl": { a: 0, b: 1, c: 0, d: -1, x: 1.5 },
  linear: { a: 0, b: 0, c: 2, d: 1, x: 0 },
};

const WIDTH = 440;
const HEIGHT = 340;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const X_EXTENT = 3;
const Y_EXTENT = 10;
const scaleX = (value: number) => CENTER_X + (value / X_EXTENT) * (CENTER_X - 8);
const scaleY = (value: number) => CENTER_Y - (value / Y_EXTENT) * (CENTER_Y - 8);

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isDerivativesInspection(
  value: unknown,
  request: { a: number; b: number; c: number; d: number; x: number },
): value is DerivativesInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["a", "b", "c", "d", "x", "fx", "fpx", "fppx", "fdDerivative", "fdDeviation", "secantSlope", "secantHalfWidth", "tangentIntercept", "criticalPoints", "inflectionX", "samples"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (result.a !== request.a || result.b !== request.b || result.c !== request.c || result.d !== request.d || result.x !== request.x) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  const { a, b, c, d, x } = request;
  const evaluate = (point: number) => (((a * point + b) * point + c) * point + d);
  if (!close(result.fx, evaluate(x))) return false;
  if (!close(result.fpx, 3 * a * x * x + 2 * b * x + c)) return false;
  if (!close(result.fppx, 6 * a * x + 2 * b)) return false;
  if (!isFiniteNumber(result.fdDeviation) || (result.fdDeviation as number) > 1e-6) return false;
  if (!Array.isArray(result.criticalPoints) || !Array.isArray(result.samples) || result.samples.length !== 41) return false;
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

const POLY_TEX = "f(x) = ax^3 + bx^2 + cx + d";
const DERV_TEX = "f'(x) = 3ax^2 + 2bx + c,\\qquad f''(x) = 6ax + 2b";
const SECANT_TEX = "S_h = \\dfrac{f(x+h) - f(x-h)}{2h} \\xrightarrow[h\\to 0]{} f'(x)";

type PlotElement = "curve" | "tangent" | "secant" | "critical" | "point";

function CurvePlot({ result, activeElement, onToggleElement }: {
  result: DerivativesInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const curve = result.samples.map((point) => `${scaleX(point[0]).toFixed(2)},${scaleY(point[1]).toFixed(2)}`).join(" ");
  const tangentAt = (point: number) => result.fx + result.fpx * (point - result.x);
  const tangent = `${scaleX(result.x - 1)},${scaleY(tangentAt(result.x - 1))} ${scaleX(result.x + 1)},${scaleY(tangentAt(result.x + 1))}`;
  const point = { x: scaleX(result.x), y: scaleY(result.fx) };
  const maxima = result.criticalPoints.filter((entry) => entry.kind === "local-max");
  return (
    <figure aria-labelledby="curve-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="derivatives-curve-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="curve-title curve-desc">
          <title id="curve-title">Cubic curve with tangent at the selected point</title>
          <desc id="curve-desc">The blue curve is f(x). The amber line is the tangent at the selected point; the dashed segment is the secant over a width-1 interval. The plot window is fixed at x in [-3, 3], y in [-10, 10], so steep coefficients leave the window.</desc>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {[-2, -1, 1, 2].map((tick) => (
            <g key={tick}>
              <line x1={scaleX(tick)} x2={scaleX(tick)} y1={scaleY(-Y_EXTENT)} y2={scaleY(Y_EXTENT)} stroke="currentColor" strokeOpacity="0.07" />
              <text x={scaleX(tick)} y={CENTER_Y + 18} textAnchor="middle" className="fill-muted-foreground" fontSize="10">{tick}</text>
            </g>
          ))}
          <line x1={scaleX(-X_EXTENT)} x2={scaleX(X_EXTENT)} y1={CENTER_Y} y2={CENTER_Y} stroke="currentColor" strokeOpacity="0.35" />
          <line x1={CENTER_X} x2={CENTER_X} y1={scaleY(-Y_EXTENT)} y2={scaleY(Y_EXTENT)} stroke="currentColor" strokeOpacity="0.35" />
          <text x={WIDTH - 12} y={CENTER_Y - 8} textAnchor="end" className="fill-muted-foreground" fontSize="9">x (dimensionless)</text>
          <text x={CENTER_X + 10} y={16} className="fill-muted-foreground" fontSize="9">f(x)</text>
          <polyline points={curve} fill="none" stroke="#2563eb" strokeWidth="2.5" opacity={opacityFor("curve")} />
          <line x1={scaleX(result.x - result.secantHalfWidth)} y1={scaleY(result.samples[Math.round(((result.x - result.secantHalfWidth) + X_EXTENT) / (2 * X_EXTENT) * 40)]?.[1] ?? result.fx)} x2={scaleX(result.x + result.secantHalfWidth)} y2={scaleY(result.samples[Math.round(((result.x + result.secantHalfWidth) + X_EXTENT) / (2 * X_EXTENT) * 40)]?.[1] ?? result.fx)} stroke="#7c3aed" strokeWidth="1.5" strokeDasharray="5 4" opacity={opacityFor("secant")} />
          <line x1={tangent.split(" ")[0].split(",")[0]} y1={tangent.split(" ")[0].split(",")[1]} x2={tangent.split(" ")[1].split(",")[0]} y2={tangent.split(" ")[1].split(",")[1]} stroke="#d97706" strokeWidth="2" opacity={opacityFor("tangent")} />
          <g opacity={opacityFor("critical")}>
            {maxima.map((entry, index) => (
              <circle key={index} cx={scaleX(entry.x)} cy={scaleY(((result.a * entry.x + result.b) * entry.x + result.c) * entry.x + result.d)} r="4" fill="#15803d" />
            ))}
          </g>
          <circle cx={point.x} cy={point.y} r="4.5" fill="#2563eb" stroke="#fff" strokeWidth="1.5" opacity={opacityFor("point")} />
        </svg>
      </div>
      <figcaption id="curve-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "curve"} onClick={() => onToggleElement("curve")} className={`inline-flex items-center rounded px-1 ${activeElement === "curve" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />f(x)</button>
        <button type="button" aria-pressed={activeElement === "tangent"} onClick={() => onToggleElement("tangent")} className={`inline-flex items-center rounded px-1 ${activeElement === "tangent" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />tangent at x = {result.x.toFixed(2)}</button>
        <button type="button" aria-pressed={activeElement === "secant"} onClick={() => onToggleElement("secant")} className={`inline-flex items-center rounded px-1 ${activeElement === "secant" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-violet-600" />secant (h = 0.5)</button>
        <button type="button" aria-pressed={activeElement === "point"} onClick={() => onToggleElement("point")} className={`inline-flex items-center rounded px-1 ${activeElement === "point" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />selected point</button>
        {maxima.length > 0 && <button type="button" aria-pressed={activeElement === "critical"} onClick={() => onToggleElement("critical")} className={`inline-flex items-center rounded px-1 ${activeElement === "critical" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-green-700" />local maximum</button>}
        <span>Window fixed at y ∈ [−10, 10]; steep cubics clip.</span>
      </figcaption>
    </figure>
  );
}

export function DerivativesLesson() {
  const [a, setA] = useState(PRESETS["cubic-hill"].a);
  const [b, setB] = useState(PRESETS["cubic-hill"].b);
  const [c, setC] = useState(PRESETS["cubic-hill"].c);
  const [d, setD] = useState(PRESETS["cubic-hill"].d);
  const [x, setX] = useState(PRESETS["cubic-hill"].x);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"positive" | "negative" | "zero" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    poly: katex.renderToString(POLY_TEX, { throwOnError: false }),
    derv: katex.renderToString(DERV_TEX, { throwOnError: false }),
    secant: katex.renderToString(SECANT_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<DerivativesInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    derivatives: () => new Worker(new URL("./derivatives.worker.ts", import.meta.url), { type: "module", name: "confluence-derivatives" }),
  });
  const result = computedResult
    && computedResult.a === a && computedResult.b === b && computedResult.c === c && computedResult.d === d && computedResult.x === x
    ? computedResult
    : null;

  const requestKey = `${a}|${b}|${c}|${d}|${x}`;
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const [aPart, bPart, cPart, dPart, xPart] = requestKey.split("|").map(Number);
    const request = { a: aPart, b: bPart, c: cPart, d: dPart, x: xPart };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<DerivativesInspection>("derivatives", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "derivatives" || !isDerivativesInspection(returned, request)) {
          throw new Error("The local derivatives worker returned a result that does not match these coefficients.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local derivatives calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const localMax = result?.criticalPoints.find((entry) => entry.kind === "local-max") ?? null;
  const challengePassed = Boolean(result && localMax && Math.abs(x - localMax.x) <= 0.1);
  const actualSlopeSign: "positive" | "negative" | "zero" | null = !result ? null
    : result.fpx > 1e-9 ? "positive" : result.fpx < -1e-9 ? "negative" : "zero";
  const predictionPassed = prediction !== null && actualSlopeSign !== null && prediction === actualSlopeSign;
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setA(next.a); setB(next.b); setC(next.c); setD(next.d); setX(next.x);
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
    const svg = document.getElementById("derivatives-curve-svg");
    if (!svg) return;
    downloadText("derivatives-curve.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    downloadText("derivatives-recompute.py", [
      "# Recompute the current lesson cubic with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `coeffs = [${a}, ${b}, ${c}, ${d}]  # a x^3 + b x^2 + c x + d`,
      `x = ${x}`,
      "fx = float(np.polyval(coeffs, x))",
      "fpx = float(np.polyval(np.polyder(coeffs), x))",
      `print(f"f(x)={fx:.4f} (lesson computed: ${result.fx.toFixed(4)})")`,
      `print(f"f'(x)={fpx:.4f} (lesson computed: ${result.fpx.toFixed(4)})")`,
      `print(f"finite-difference check (lesson computed: {result.fdDerivative.toFixed(4)}, deviation {result.fdDeviation.toExponential(1)})")`,
      `print(f"critical points (lesson computed: ${result.criticalPoints.map((e) => `${e.x.toFixed(2)} ${e.kind}`).join("; ") || "none"})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const slider = (label: string, value: number, onChange: (next: number) => void) => (
    <label className="block text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output>{value.toFixed(2)}</output></span>
      <input aria-label={label} type="range" min={-DERIVATIVES_LIMITS.coefficientBound} max={DERIVATIVES_LIMITS.coefficientBound} step={0.25} value={value} onChange={(event) => { onChange(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
    </label>
  );

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · derivatives and multivariable calculus</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">The derivative is a slope you can measure two ways</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Gradient descent, backpropagation and every learning-rate schedule start here: how fast is the output changing at this exact point? This lesson inspects a cubic polynomial where the analytic derivative, the tangent line, a secant approximation and a finite-difference check can all be compared honestly.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Zoom into one point until the curve looks straight: that limiting line is the tangent, and its slope is the derivative. A secant over a wide interval only approximates it, which is exactly the trade-off finite differences make — small steps approximate better but accumulate rounding error. Predict first: on the cubic hill preset, where does the slope change sign, and what does f″ tell you there?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current evaluation point x = {x.toFixed(2)} on f(t) = {a}t³ + {b}t² + {c}t + {d}, predict the sign of the slope f′(x) — rising, falling, or flat — then check against the analytic value. Moving any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Slope sign prediction">
          {(["positive", "negative", "zero"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "zero" ? "flat (zero)" : option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualSlopeSign && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: f′(${x.toFixed(2)}) = ${result.fpx.toFixed(4)} is ${actualSlopeSign} — match the tangent tilt in the plot.`
            : `Not this time: f′(${x.toFixed(2)}) = ${result.fpx.toFixed(4)} is ${actualSlopeSign}. Read the tangent tilt (amber line) before checking next time.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the cubic and point</strong> — drag coefficients or x; the worker recomputes analytic, secant and finite-difference slopes.</li>
          <li><strong className="text-foreground">2. Compare the three slopes</strong> — analytic f′, width-1 secant, and ε=1e-6 finite differences should agree to shown precision.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then park x on the local maximum below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the cubic and the point</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("cubic-hill")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("cubic-hill")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Cubic hill</button>
              <button type="button" onClick={() => choosePreset("quadratic-bowl")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Quadratic bowl</button>
              <button type="button" onClick={() => choosePreset("linear")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Linear</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {slider("Coefficient a (x³)", a, setA)}
            {slider("Coefficient b (x²)", b, setB)}
            {slider("Coefficient c (x)", c, setC)}
            {slider("Constant d", d, setD)}
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Point x</span><output>{x.toFixed(2)}</output></span>
              <input aria-label="Evaluation point x" type="range" min={-DERIVATIVES_LIMITS.xBound} max={DERIVATIVES_LIMITS.xBound} step={0.05} value={x} onChange={(event) => { setX(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these derivatives in a local browser worker…" : computeError || "Waiting for a local result."
                : `Analytic slope ${result.fpx.toFixed(4)} vs finite-difference ${result.fdDerivative.toFixed(4)} (deviation ${result.fdDeviation.toExponential(1)}); the width-1 secant gives ${result.secantSlope.toFixed(4)}, still converging toward the tangent slope as the interval shrinks. f″ = ${result.fppx.toFixed(3)} ${result.fppx > 0 ? "is positive (concave up)" : result.fppx < 0 ? "is negative (concave down)" : "is zero (inflection or straight)"}.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Tangent, secant and critical points</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · analytic derivatives checked against central finite differences.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4"><CurvePlot result={result} activeElement={activeElement} onToggleElement={toggleElement} /></div>
            <dl className="mt-5 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
              <NumberMetric label="f(x)" value={result.fx.toFixed(4)} description={`At x = ${result.x.toFixed(2)} for f(x) = ${result.a}x³ + ${result.b}x² + ${result.c}x + ${result.d}.`} />
              <NumberMetric label="f′(x) analytic" value={result.fpx.toFixed(4)} description={`Finite-difference check ${result.fdDerivative.toFixed(4)}.`} />
              <NumberMetric label="Secant slope (h = 0.5)" value={result.secantSlope.toFixed(4)} description="Average slope over [x−0.5, x+0.5]; approaches f′ as h → 0." />
              <NumberMetric label="f″(x)" value={result.fppx.toFixed(4)} description={result.inflectionX !== null ? `Inflection at x = ${result.inflectionX.toFixed(3)}.` : "No inflection (not a true cubic)."} />
              <NumberMetric label="Tangent intercept" value={result.tangentIntercept.toFixed(4)} description="Tangent line: f(x) + f′(x)·(t − x); intercept at t = 0." />
              <NumberMetric label="Critical points" value={result.criticalPoints.length ? result.criticalPoints.map((entry) => `${entry.x.toFixed(2)} (${entry.kind})`).join("; ") : "none"} description="Roots of f′ = 0 classified by the sign of f″." />
            </dl>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Derivatives" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "derivatives",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "derivatives" },
              config_field: "config",
              payload: { config: { a, b, c, d, x }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing these derivatives in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Park the point on the local maximum</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">
              With the cubic-hill preset loaded, move the point x onto the local maximum (within 0.1). The tangent there should be flat — watch f′ cross zero as you arrive.
            </p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current point</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed && localMax ? `Solved: x = ${x.toFixed(2)} is within 0.1 of the local maximum at ${localMax.x.toFixed(2)}, where f′ = ${result.fpx.toFixed(4)}.` : localMax ? `Not yet: the local maximum is at x = ${localMax.x.toFixed(2)} (f′ there is 0); you are at ${x.toFixed(2)} with f′ = ${result.fpx.toFixed(4)}.` : "This cubic has no local maximum to park on — load the cubic-hill preset first."}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>For <span role="math" aria-label="cubic polynomial" dangerouslySetInnerHTML={{ __html: equationHtml.poly }} />: <span role="math" aria-label="first and second derivatives" dangerouslySetInnerHTML={{ __html: equationHtml.derv }} />. Critical points solve f′ = 0 (quadratic formula, degenerating gracefully for a = 0) and are classified local-max/local-min by the sign of f″, stationary otherwise.</p>
              <p>The finite-difference check uses central differences with ε = 1e-6; its deviation from the analytic slope is reported on every run. The secant uses h = 0.5 fixed, so its gap to f′ is a visible convergence lesson rather than numerical noise: <span role="math" aria-label="secant limit" dangerouslySetInnerHTML={{ __html: equationHtml.secant }} />.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): the power rule and the secant limit</summary>
                <p className="mt-2 text-xs leading-5">
                  For one term, ((x+h)ⁿ − xⁿ)/h expands to nxⁿ⁻¹ + terms still carrying a factor h; letting h → 0 leaves nxⁿ⁻¹ (each cubic/quadratic/linear term differentiates independently, constants vanish). The central secant S_h does the same job symmetrically: expanding f(x±h) shows the odd h terms cancel in pairs, leaving f′(x) plus an O(h²) error — which is why the ε=1e-6 finite-difference check agrees to ~1e-9 here while the fixed h=0.5 secant visibly lags. Classifying critical points uses Taylor: near x₀ with f′(x₀)=0, f(x₀+h) ≈ f(x₀) + f″(x₀)h²/2, so the sign of f″ decides max vs min.
                </p>
              </details>
              <p>Coefficients and x are bounded to [−3, 3] so values stay inspectable; steep cubics legitimately leave the fixed ±10 plot window (exact metrics remain in the table). Multivariable partial derivatives and Jacobians build on this same local-slope idea per coordinate.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.gradient.html" target="_blank" rel="noreferrer">NumPy gradient reference</a> — finite-difference conventions behind the check above.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html" target="_blank" rel="noreferrer">SciPy minimize reference</a> — where critical-point reasoning becomes optimization.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, slope-sign prediction, step strip, expandable power-rule derivation, plot highlighting, figure/Python export) · live computation uses only the current browser page. Next: the chain-rule lesson multiplies exactly these local slopes along a computation chain.</p>
        <p>
          <Link href="/labs/foundations/chain-rule" className="underline underline-offset-4 hover:text-foreground">Next: chain rule and automatic differentiation →</Link>
        </p>
      </footer>
    </div>
  );
}
