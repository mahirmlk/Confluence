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
  SPAN_LIMITS,
  type SpanInspection,
} from "@confluence/math-core/span-core";

type Preset = "basis" | "dependent" | "rotated";

const PRESETS: Record<Preset, { a: [number, number]; b: [number, number]; alpha: number; beta: number; target: [number, number] }> = {
  basis: { a: [2, 0], b: [1, 1], alpha: 1.5, beta: -0.5, target: [3, 1] },
  dependent: { a: [1, 1], b: [2, 2], alpha: 1, beta: 1, target: [3, 3] },
  rotated: { a: [1, 2], b: [3, -1], alpha: 0, beta: 0, target: [4, 1] },
};

const WIDTH = 440;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 8.5;
const SCALE = CENTER_X / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPair(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2 && value.every(isFiniteNumber);
}

function isSpanInspection(
  value: unknown,
  request: { a: [number, number]; b: [number, number]; alpha: number; beta: number; target: [number, number] },
): value is SpanInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["a", "b", "alpha", "beta", "target", "combination", "determinant", "area", "isIndependent", "coordinates", "reconstructedTarget", "onLineThroughA", "corners"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (JSON.stringify(result.a) !== JSON.stringify(request.a) || JSON.stringify(result.b) !== JSON.stringify(request.b)
    || result.alpha !== request.alpha || result.beta !== request.beta || JSON.stringify(result.target) !== JSON.stringify(request.target)) return false;
  if (!isPair(result.combination)) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  const expectedCombination = [
    request.alpha * request.a[0] + request.beta * request.b[0],
    request.alpha * request.a[1] + request.beta * request.b[1],
  ];
  if (!close(result.combination[0], expectedCombination[0]) || !close(result.combination[1], expectedCombination[1])) return false;
  const determinant = request.a[0] * request.b[1] - request.a[1] * request.b[0];
  if (!close(result.determinant, determinant) || !close(result.area, Math.abs(determinant))) return false;
  if (result.isIndependent !== (Math.abs(determinant) > 1e-12)) return false;
  if (!Array.isArray(result.corners) || result.corners.length !== 4 || !result.corners.every(isPair)) return false;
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

const COMBO_TEX = "\\alpha a + \\beta b";
const DET_TEX = "\\det[a\\ b] = a_1b_2 - a_2b_1";
const CRAMER_TEX = "\\alpha = \\dfrac{\\det[t\\ b]}{\\det[a\\ b]},\\qquad \\beta = \\dfrac{\\det[a\\ t]}{\\det[a\\ b]}";

type PlotElement = "span" | "a" | "b" | "combination" | "target";

function SpanPlot({ result, activeElement, onToggleElement }: {
  result: SpanInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const ticks = [-6, -3, 3, 6];
  const arrow = (vector: [number, number], color: string, markerId: string, dashed = false) => (
    <line x1={CENTER_X} y1={CENTER_Y} x2={toX(vector[0])} y2={toY(vector[1])} stroke={color} strokeWidth="2.5" strokeDasharray={dashed ? "5 4" : undefined} markerEnd={`url(#${markerId})`} />
  );
  return (
    <figure aria-labelledby="span-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="span-plot-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="span-title span-desc">
          <title id="span-title">Span parallelogram and linear combination</title>
          <desc id="span-desc">The shaded parallelogram is every alpha times a plus beta times b for coefficients between -1 and 1. When the vectors are independent it has area equal to the absolute determinant; when dependent it collapses to a line.</desc>
          <defs>
            <marker id="arrow-a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#2563eb" /></marker>
            <marker id="arrow-b" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#7c3aed" /></marker>
            <marker id="arrow-combo" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#d97706" /></marker>
          </defs>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {ticks.map((tick) => (
            <g key={tick}>
              <line x1={toX(tick)} x2={toX(tick)} y1={toY(-EXTENT)} y2={toY(EXTENT)} stroke="currentColor" strokeOpacity="0.07" />
              <line x1={toX(-EXTENT)} x2={toX(EXTENT)} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.07" />
              <text x={toX(tick)} y={CENTER_Y + 18} textAnchor="middle" className="fill-muted-foreground" fontSize="10">{tick}</text>
              <text x={CENTER_X - 12} y={toY(tick) + 3} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick}</text>
            </g>
          ))}
          <line x1={toX(-EXTENT)} x2={toX(EXTENT)} y1={CENTER_Y} y2={CENTER_Y} stroke="currentColor" strokeOpacity="0.35" />
          <line x1={CENTER_X} x2={CENTER_X} y1={toY(-EXTENT)} y2={toY(EXTENT)} stroke="currentColor" strokeOpacity="0.35" />
          <text x={WIDTH - 12} y={CENTER_Y - 8} textAnchor="end" className="fill-muted-foreground" fontSize="9">x₁ (dimensionless)</text>
          <text x={CENTER_X + 10} y={16} className="fill-muted-foreground" fontSize="9">x₂ (dimensionless)</text>
          <polygon points={result.corners.map((corner) => `${toX(corner[0]).toFixed(2)},${toY(corner[1]).toFixed(2)}`).join(" ")} fill="#2563eb" fillOpacity="0.12" stroke="#2563eb" strokeOpacity="0.5" strokeWidth="1.5" opacity={opacityFor("span")} />
          <g opacity={opacityFor("a")}>{arrow(result.a, "#2563eb", "arrow-a")}</g>
          <g opacity={opacityFor("b")}>{arrow(result.b, "#7c3aed", "arrow-b")}</g>
          <g opacity={opacityFor("combination")}>{arrow(result.combination, "#d97706", "arrow-combo", true)}</g>
          <g opacity={opacityFor("target")}>
            <circle cx={toX(result.target[0])} cy={toY(result.target[1])} r="6" fill="none" stroke="#15803d" strokeWidth="2" />
            <circle cx={toX(result.target[0])} cy={toY(result.target[1])} r="2" fill="#15803d" />
            <text x={toX(result.target[0]) + 9} y={toY(result.target[1]) - 8} className="fill-muted-foreground" fontSize="10">target</text>
          </g>
        </svg>
      </div>
      <figcaption id="span-caption" className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "span"} onClick={() => onToggleElement("span")} className={`inline-flex items-center rounded px-1 ${activeElement === "span" ? "bg-primary/10" : ""}`}>Shaded: α,β ∈ [−1, 1] span window (may clip at ±8.5)</button>
        <button type="button" aria-pressed={activeElement === "a"} onClick={() => onToggleElement("a")} className={`inline-flex items-center rounded px-1 ${activeElement === "a" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />a</button>
        <button type="button" aria-pressed={activeElement === "b"} onClick={() => onToggleElement("b")} className={`inline-flex items-center rounded px-1 ${activeElement === "b" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-violet-600" />b</button>
        <button type="button" aria-pressed={activeElement === "combination"} onClick={() => onToggleElement("combination")} className={`inline-flex items-center rounded px-1 ${activeElement === "combination" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-amber-600" />αa + βb</button>
        <button type="button" aria-pressed={activeElement === "target"} onClick={() => onToggleElement("target")} className={`inline-flex items-center rounded px-1 ${activeElement === "target" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full border-2 border-green-700" />target</button>
      </figcaption>
    </figure>
  );
}

export function SpanLesson() {
  const [a, setA] = useState<[number, number]>(PRESETS.basis.a);
  const [b, setB] = useState<[number, number]>(PRESETS.basis.b);
  const [alpha, setAlpha] = useState(PRESETS.basis.alpha);
  const [beta, setBeta] = useState(PRESETS.basis.beta);
  const [target, setTarget] = useState<[number, number]>(PRESETS.basis.target);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"positive" | "negative" | "zero" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    combo: katex.renderToString(COMBO_TEX, { throwOnError: false }),
    det: katex.renderToString(DET_TEX, { throwOnError: false }),
    cramer: katex.renderToString(CRAMER_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<SpanInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "span-bases": () => new Worker(new URL("./span.worker.ts", import.meta.url), { type: "module", name: "confluence-span" }),
  });
  const result = computedResult
    && JSON.stringify(computedResult.a) === JSON.stringify(a)
    && JSON.stringify(computedResult.b) === JSON.stringify(b)
    && computedResult.alpha === alpha && computedResult.beta === beta
    && JSON.stringify(computedResult.target) === JSON.stringify(target)
    ? computedResult
    : null;

  const requestKey = `${a.join(",")}|${b.join(",")}|${alpha}|${beta}|${target.join(",")}`;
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
      a: parts[0].split(",").map(Number) as [number, number],
      b: parts[1].split(",").map(Number) as [number, number],
      alpha: Number(parts[2]),
      beta: Number(parts[3]),
      target: parts[4].split(",").map(Number) as [number, number],
    };
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<SpanInspection>("span-bases", request, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "span-bases" || !isSpanInspection(returned, request)) {
          throw new Error("The local span worker returned a result that does not match these vectors.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local span calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [requestKey]);

  const distanceToTarget = result ? Math.hypot(result.combination[0] - target[0], result.combination[1] - target[1]) : null;
  const challengePassed = Boolean(result && result.isIndependent && distanceToTarget !== null && distanceToTarget <= 0.3);
  const actualDetSign: "positive" | "negative" | "zero" | null = !result ? null
    : result.determinant > 1e-12 ? "positive" : result.determinant < -1e-12 ? "negative" : "zero";
  const predictionPassed = prediction !== null && actualDetSign !== null && prediction === actualDetSign;
  const choosePreset = (preset: Preset) => {
    const next = PRESETS[preset];
    setA(next.a); setB(next.b); setAlpha(next.alpha); setBeta(next.beta); setTarget(next.target);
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
    const svg = document.getElementById("span-plot-svg");
    if (!svg) return;
    downloadText("span-plot.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    const coords = result.coordinates ? `(${result.coordinates[0].toFixed(4)}, ${result.coordinates[1].toFixed(4)})` : "unavailable (dependent)";
    downloadText("span-recompute.py", [
      "# Recompute the current lesson span with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `a = np.array([${a[0]}, ${a[1]}], dtype=float)`,
      `b = np.array([${b[0]}, ${b[1]}], dtype=float)`,
      `t = np.array([${target[0]}, ${target[1]}], dtype=float)`,
      "M = np.column_stack([a, b])",
      `print(f"det={np.linalg.det(M):.4f} (lesson computed: ${result.determinant.toFixed(4)})")`,
      `print(f"rank={np.linalg.matrix_rank(M)} (lesson independent: ${result.isIndependent})")`,
      `print(f"coordinates={np.linalg.solve(M, t) if abs(np.linalg.det(M)) > 1e-12 else 'unavailable'} (lesson computed: ${coords})")`,
      `print(f"combination alpha*a+beta*b = ${alpha} * a + ${beta} * b (lesson computed: (${result.combination[0].toFixed(4)}, ${result.combination[1].toFixed(4)}))")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const vectorSliders = (label: string, vector: [number, number], onChange: (next: [number, number]) => void) => (
    <fieldset className="rounded-lg border border-border p-3">
      <legend className="px-1 text-sm font-medium">{label}</legend>
      <div className="grid gap-3 sm:grid-cols-2">
        {vector.map((value, index) => (
          <label key={index} className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>{label.toLowerCase()}<sub>{index + 1}</sub></span><output>{value.toFixed(1)}</output></span>
            <input
              aria-label={`${label} component ${index + 1}`}
              type="range"
              min={-SPAN_LIMITS.vectorBound}
              max={SPAN_LIMITS.vectorBound}
              step={0.5}
              value={value}
              onChange={(event) => { const next = Number(event.target.value); onChange(index === 0 ? [next, vector[1]] : [vector[0], next] as [number, number]); touch(); }}
              className="mt-2 w-full accent-blue-600"
            />
          </label>
        ))}
      </div>
    </fieldset>
  );

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · vectors, span and bases</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Two arrows either span the plane — or collapse it</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Every feature vector, embedding and weight update is a combination αa + βb of basis directions. When a and b are independent they form a basis: every target has exactly one set of coordinates. When they are parallel the span collapses to a line and most targets become unreachable. The determinant tells you which world you are in — it is literally the area of the spanned parallelogram.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Slide α and β and watch the amber combination arrow sweep the shaded parallelogram. Flatten b onto a and the parallelogram squashes to a segment: area zero, coordinates no longer unique (or nonexistent). Predict first: if you rotate b by a few degrees away from a, does the area grow linearly or quadratically with the angle?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the vectors currently shown — a = ({a.join(", ")}), b = ({b.join(", ")}), so det[a b] = a₁b₂ − a₂b₁ = {a[0]}×{b[1]} − {a[1]}×{b[0]} — predict the sign of the determinant, then check against the measured value. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Determinant sign prediction">
          {(["positive", "negative", "zero"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualDetSign && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: det[a b] = ${result.determinant.toFixed(4)} is ${actualDetSign} for these vectors.`
            : `Not this time: det[a b] = ${a[0]}×${b[1]} − ${a[1]}×${b[0]} = ${result.determinant.toFixed(4)} (${actualDetSign}). Compute the cross products before checking next time.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the basis</strong> — drag a, b, coefficients or target; the worker recomputes on every change.</li>
          <li><strong className="text-foreground">2. Read the span</strong> — determinant sign/size, independence and Cramer&apos;s-rule coordinates update together in the plot and metrics.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then hit the target exactly below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the vectors and coefficients</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("basis")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("basis")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">True basis</button>
              <button type="button" onClick={() => choosePreset("dependent")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Dependent</button>
              <button type="button" onClick={() => choosePreset("rotated")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Rotated basis</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {vectorSliders("Vector a", a, setA)}
            {vectorSliders("Vector b", b, setB)}
            {vectorSliders("Target", target, setTarget)}
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Coefficient α (on a)</span><output>{alpha.toFixed(2)}</output></span>
              <input aria-label="Coefficient alpha" type="range" min={-SPAN_LIMITS.coefficientBound} max={SPAN_LIMITS.coefficientBound} step={0.25} value={alpha} onChange={(event) => { setAlpha(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
            <label className="block text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Coefficient β (on b)</span><output>{beta.toFixed(2)}</output></span>
              <input aria-label="Coefficient beta" type="range" min={-SPAN_LIMITS.coefficientBound} max={SPAN_LIMITS.coefficientBound} step={0.25} value={beta} onChange={(event) => { setBeta(Number(event.target.value)); touch(); }} className="mt-2 w-full accent-blue-600" />
            </label>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this span in a local browser worker…" : computeError || "Waiting for a local result."
                : result.isIndependent
                  ? `Determinant ${result.determinant.toFixed(3)} ≠ 0: the span is the whole plane with unique coordinates — the target sits at α = ${result.coordinates?.[0].toFixed(3)}, β = ${result.coordinates?.[1].toFixed(3)} (Cramer&apos;s rule), and the reconstruction lands exactly on it.`
                  : `Determinant is ${result.determinant.toFixed(3)} ≈ 0: a and b are parallel, the span collapsed to a line, and coordinates are unavailable. The target ${result.onLineThroughA ? "lies on that line but can be written infinitely many ways" : "is not even on the line — unreachable at any coefficients"}.`}
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed span geometry</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · window fixed at ±8.5; exact values in the table.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1.1fr)_minmax(220px,0.9fr)] lg:items-start">
              <SpanPlot result={result} activeElement={activeElement} onToggleElement={toggleElement} />
              <dl className="grid gap-2 sm:grid-cols-2 lg:grid-cols-1">
                <NumberMetric label="αa + βb" value={`(${result.combination.map((v) => v.toFixed(3)).join(", ")})`} description={`${alpha}·a + ${beta}·b at the current coefficients.`} />
                <NumberMetric label="Determinant det[a b]" value={result.determinant.toFixed(4)} description="Signed area of the spanned parallelogram; sign shows orientation." />
                <NumberMetric label="Area |det|" value={result.area.toFixed(4)} description="Zero exactly when a and b are linearly dependent." />
                <NumberMetric label="Independent basis?" value={result.isIndependent ? "yes" : "no"} description={result.isIndependent ? "Unique coordinates for every target." : "Span collapsed; coordinates unavailable."} />
                <NumberMetric label="Target coordinates" value={result.coordinates ? `α=${result.coordinates[0].toFixed(3)}, β=${result.coordinates[1].toFixed(3)}` : "unavailable"} description="Solved by Cramer&apos;s rule; reconstruction verified on the right." />
                <NumberMetric label="Distance combination→target" value={distanceToTarget === null ? "—" : distanceToTarget.toFixed(4)} description="How far the current amber arrow is from the target." />
              </dl>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Span and bases" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "span-bases",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "span-bases" },
              config_field: "config",
              payload: { config: { a, b, alpha, beta, target }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this span in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Hit the target exactly</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Read the target&apos;s coordinates from the metrics, then dial α and β until the amber combination arrow lands on the target (within slider tolerance). If the basis is dependent, no dialing will work — notice why.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current combination</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: αa + βb = (${result.combination.map((v) => v.toFixed(3)).join(", ")}) matches the target at the solved coordinates.` : `Not yet: combination is (${result.combination.map((v) => v.toFixed(3)).join(", ")}) vs target (${target.join(", ")}), distance ${distanceToTarget?.toFixed(3) ?? "—"}. ${result.coordinates ? `The target needs α = ${result.coordinates[0].toFixed(2)}, β = ${result.coordinates[1].toFixed(2)}.` : "These vectors are dependent, so unique coordinates do not exist."}`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Combination: <span role="math" aria-label="alpha a plus beta b" dangerouslySetInnerHTML={{ __html: equationHtml.combo }} />. Determinant: <span role="math" aria-label="determinant of a b" dangerouslySetInnerHTML={{ __html: equationHtml.det }} />, whose absolute value is the parallelogram area — zero exactly when a, b are parallel (dependent).</p>
              <p>Coordinates by Cramer&apos;s rule: <span role="math" aria-label="Cramer rule coordinates" dangerouslySetInnerHTML={{ __html: equationHtml.cramer }} />, defined only when det ≠ 0. The lesson verifies reconstruction αa + βb = t numerically rather than trusting the solve.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): Cramer&apos;s rule by elimination</summary>
                <p className="mt-2 text-xs leading-5">
                  Solving αa + βb = t is two equations in α, β. Multiply the first coordinate equation by b₂ and the second by b₁, then subtract: the β terms cancel and (a₁b₂ − a₂b₁)α = t₁b₂ − t₂b₁ = det[t b] — hence α = det[t b]/det[a b]. Eliminating α instead gives β = det[a t]/det[a b]. Both need det[a b] ≠ 0; when it vanishes the elimination collapses, which is exactly the dependent case with its non-unique or nonexistent coordinates. The area reading follows from base × height: ‖a‖·‖b‖·|sin θ|, and expanding that with a·b = ‖a‖‖b‖cos θ leaves |a₁b₂ − a₂b₁|.
                </p>
              </details>
              <p>Vectors are bounded to [−5, 5], coefficients to [−3, 3]; the shaded window uses α, β ∈ [−1, 1] and may clip for large vectors — exact corners are computed regardless. In higher dimensions &quot;basis&quot; generalizes to rank: a feature space spans only what its independent directions cover, which is why collinear features add no information.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html" target="_blank" rel="noreferrer">NumPy det reference</a> — determinant as signed area scaling.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html" target="_blank" rel="noreferrer">NumPy matrix_rank reference</a> — independence generalized to rank in higher dimensions.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, determinant-sign prediction, step strip, expandable Cramer derivation, plot highlighting, figure/Python export) · live computation uses only the current browser page. Feature spaces and embeddings are spans of exactly this kind in higher dimensions — dependent directions add no new reach.</p>
        <p>
          <Link href="/labs/foundations/vectors" className="underline underline-offset-4 hover:text-foreground">← Vectors and similarity</Link>
          {" · "}
          <Link href="/labs/retrieval" className="underline underline-offset-4 hover:text-foreground">Next: vectors as embeddings in retrieval →</Link>
        </p>
      </footer>
    </div>
  );
}
