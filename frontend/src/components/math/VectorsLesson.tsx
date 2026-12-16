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
import { formatVector, VECTOR_LIMITS, type VectorInspection } from "@confluence/math-core/vector-core";

type Preset = "projection" | "orthogonal" | "opposite";

const PRESETS: Record<Preset, { a: [number, number]; b: [number, number] }> = {
  projection: { a: [3, 4], b: [4, 0] },
  orthogonal: { a: [3, 4], b: [-4, 3] },
  opposite: { a: [3, 4], b: [-3, -4] },
};

const WIDTH = 420;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const SCALE = 29;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;

function isVectorInspection(value: unknown, a: [number, number], b: [number, number]): value is VectorInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["vectorA", "vectorB", "dot", "normA", "normB", "cosineSimilarity", "angleRadians", "angleDegrees", "distance", "projectionScale", "projectionOnB", "rejectionFromB"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  const matches = (vector: unknown, expected: [number, number]) => Array.isArray(vector) && vector.length === 2
    && Object.keys(vector).length === 2 && Object.keys(vector).every((key, index) => key === String(index))
    && vector.every((component, index) => component === expected[index]);
  const finite = (number: unknown) => typeof number === "number" && Number.isFinite(number);
  const nullableFinite = (number: unknown) => number === null || finite(number);
  const nullableVector = (vector: unknown) => vector === null || (Array.isArray(vector) && vector.length === 2
    && Object.keys(vector).length === 2 && Object.keys(vector).every((key, index) => key === String(index)) && vector.every(finite));
  if (!matches(result.vectorA, a) || !matches(result.vectorB, b)
    || ![result.dot, result.normA, result.normB, result.distance].every(finite)
    || (result.normA as number) < 0 || (result.normB as number) < 0 || (result.distance as number) < 0
    || !nullableFinite(result.cosineSimilarity)
    || !nullableFinite(result.angleRadians) || !nullableFinite(result.angleDegrees) || !nullableFinite(result.projectionScale)
    || !nullableVector(result.projectionOnB) || !nullableVector(result.rejectionFromB)) return false;

  const close = (actual: unknown, expected: number) => finite(actual)
    && Math.abs((actual as number) - expected) <= 1e-10 * Math.max(1, Math.abs(expected));
  const dot = a[0] * b[0] + a[1] * b[1];
  const normA = Math.hypot(...a);
  const normB = Math.hypot(...b);
  const cosine = normA <= 1e-12 || normB <= 1e-12 ? null : Math.max(-1, Math.min(1, dot / (normA * normB)));
  const angle = cosine === null ? null : Math.acos(cosine);
  const projectionScale = normB <= 1e-12 ? null : dot / (normB * normB);
  const projection = projectionScale === null ? null : [projectionScale * b[0], projectionScale * b[1]];
  const rejection = projection === null ? null : [a[0] - projection[0], a[1] - projection[1]];
  const matchesNullableNumber = (actual: unknown, expected: number | null) => expected === null ? actual === null : close(actual, expected);
  const matchesNullableVector = (actual: unknown, expected: number[] | null) => expected === null
    ? actual === null
    : Array.isArray(actual) && actual.length === 2 && Object.keys(actual).length === 2
      && Object.keys(actual).every((key, index) => key === String(index)) && close(actual[0], expected[0]) && close(actual[1], expected[1]);
  return close(result.dot, dot) && close(result.normA, normA) && close(result.normB, normB)
    && close(result.distance, Math.hypot(a[0] - b[0], a[1] - b[1]))
    && matchesNullableNumber(result.cosineSimilarity, cosine)
    && matchesNullableNumber(result.angleRadians, angle)
    && matchesNullableNumber(result.angleDegrees, angle === null ? null : angle * 180 / Math.PI)
    && matchesNullableNumber(result.projectionScale, projectionScale)
    && matchesNullableVector(result.projectionOnB, projection)
    && matchesNullableVector(result.rejectionFromB, rejection);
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

const DOT_TEX = "a\\cdot b = \\sum_i a_i b_i = a_1b_1 + a_2b_2";
const COS_TEX = "\\cos(a,b) = \\dfrac{a\\cdot b}{\\lVert a\\rVert\\,\\lVert b\\rVert},\\qquad \\lVert a\\rVert = \\sqrt{\\sum_i a_i^2}";
const PROJ_TEX = "\\operatorname{proj}_b(a) = \\dfrac{a\\cdot b}{b\\cdot b}\\,b";
const DIST_TEX = "\\lVert a-b\\rVert";

type PlotElement = "a" | "b" | "projection" | "remainder";

function VectorPlot({ a, b, projection, activeElement, onToggleElement }: {
  a: [number, number]; b: [number, number]; projection: [number, number] | null;
  activeElement: PlotElement | null; onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.18);
  const ticks = [-5, -3, -1, 1, 3, 5];
  const end = (vector: [number, number]) => ({ x: toX(vector[0]), y: toY(vector[1]) });
  const aEnd = end(a);
  const bEnd = end(b);
  const projectionEnd = projection ? end(projection) : null;

  return (
    <figure className="min-w-0" aria-labelledby="vector-plot-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="vectors-plot-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="vector-plot-title vector-plot-description">
          <title id="vector-plot-title">Current vector geometry</title>
          <desc id="vector-plot-description">
            The blue arrow is vector a, the purple arrow is vector b. The amber arrow is the projection of a onto b when b is nonzero; the green dashed segment is the perpendicular remainder.
          </desc>
          <defs>
            <marker id="arrow-a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#2563eb" /></marker>
            <marker id="arrow-b" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#7c3aed" /></marker>
            <marker id="arrow-projection" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#d97706" /></marker>
          </defs>
          <rect width={WIDTH} height={HEIGHT} fill="var(--background)" />
          {ticks.map((tick) => (
            <g key={tick}>
              <line x1={toX(tick)} x2={toX(tick)} y1={toY(-5)} y2={toY(5)} stroke="currentColor" strokeOpacity="0.09" />
              <line x1={toX(-5)} x2={toX(5)} y1={toY(tick)} y2={toY(tick)} stroke="currentColor" strokeOpacity="0.09" />
              <text x={toX(tick)} y={CENTER_Y + 18} textAnchor="middle" className="fill-muted-foreground" fontSize="10">{tick}</text>
              <text x={CENTER_X - 12} y={toY(tick) + 3} textAnchor="end" className="fill-muted-foreground" fontSize="10">{tick}</text>
            </g>
          ))}
          <line x1={toX(-5)} x2={toX(5)} y1={CENTER_Y} y2={CENTER_Y} stroke="currentColor" strokeOpacity="0.45" />
          <line x1={CENTER_X} x2={CENTER_X} y1={toY(-5)} y2={toY(5)} stroke="currentColor" strokeOpacity="0.45" />
          <text x={WIDTH - 12} y={CENTER_Y - 8} textAnchor="end" className="fill-muted-foreground" fontSize="9">x₁ (dimensionless)</text>
          <text x={CENTER_X + 10} y={16} className="fill-muted-foreground" fontSize="9">x₂ (dimensionless)</text>
          {projectionEnd && <line x1={projectionEnd.x} y1={projectionEnd.y} x2={aEnd.x} y2={aEnd.y} stroke="#15803d" strokeWidth="2" strokeDasharray="5 4" opacity={opacityFor("remainder")} />}
          <g opacity={opacityFor("projection")}>
            {projectionEnd && <line x1={CENTER_X} y1={CENTER_Y} x2={projectionEnd.x} y2={projectionEnd.y} stroke="#d97706" strokeWidth="3" markerEnd="url(#arrow-projection)" />}
            {projectionEnd && <circle cx={projectionEnd.x} cy={projectionEnd.y} r="4" fill="#d97706" />}
          </g>
          <g opacity={opacityFor("b")}>
            <line x1={CENTER_X} y1={CENTER_Y} x2={bEnd.x} y2={bEnd.y} stroke="#7c3aed" strokeWidth="3" markerEnd="url(#arrow-b)" />
            <circle cx={bEnd.x} cy={bEnd.y} r="4" fill="#7c3aed" />
          </g>
          <g opacity={opacityFor("a")}>
            <line x1={CENTER_X} y1={CENTER_Y} x2={aEnd.x} y2={aEnd.y} stroke="#2563eb" strokeWidth="3" markerEnd="url(#arrow-a)" />
            <circle cx={aEnd.x} cy={aEnd.y} r="4" fill="#2563eb" />
          </g>
        </svg>
      </div>
      <figcaption id="vector-plot-caption" className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "a"} onClick={() => onToggleElement("a")} className={`inline-flex items-center rounded px-1 ${activeElement === "a" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />a = ({a.join(", ")})</button>
        <button type="button" aria-pressed={activeElement === "b"} onClick={() => onToggleElement("b")} className={`inline-flex items-center rounded px-1 ${activeElement === "b" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-violet-600" />b = ({b.join(", ")})</button>
        <button type="button" aria-pressed={activeElement === "projection"} onClick={() => onToggleElement("projection")} className={`inline-flex items-center rounded px-1 ${activeElement === "projection" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-amber-600" />projection</button>
        <button type="button" aria-pressed={activeElement === "remainder"} onClick={() => onToggleElement("remainder")} className={`inline-flex items-center rounded px-1 ${activeElement === "remainder" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-green-700" />perpendicular remainder</button>
      </figcaption>
    </figure>
  );
}

export function VectorsLesson() {
  const [a, setA] = useState<[number, number]>(PRESETS.projection.a);
  const [b, setB] = useState<[number, number]>(PRESETS.projection.b);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"positive" | "zero" | "negative" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    dot: katex.renderToString(DOT_TEX, { throwOnError: false }),
    cos: katex.renderToString(COS_TEX, { throwOnError: false }),
    proj: katex.renderToString(PROJ_TEX, { throwOnError: false }),
    dist: katex.renderToString(DIST_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<VectorInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    vectors: () => new Worker(new URL("./vectors.worker.ts", import.meta.url), { type: "module", name: "confluence-vectors" }),
  });
  const result = computedResult && computedResult.vectorA[0] === a[0] && computedResult.vectorA[1] === a[1]
    && computedResult.vectorB[0] === b[0] && computedResult.vectorB[1] === b[1] ? computedResult : null;

  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const requestA: [number, number] = [...a];
      const requestB: [number, number] = [...b];
      const started = runner.start<VectorInspection>("vectors", { vectorA: requestA, vectorB: requestB }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "vectors" || !isVectorInspection(returned, requestA, requestB)) {
          throw new Error("The local vector worker returned a result that does not match these coordinates.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local vector calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [a, b]);

  const challengePassed = Boolean(result && result.normA > 0 && result.normB > 0 && Math.abs(result.dot) <= 0.1);
  const actualSign: "positive" | "zero" | "negative" | null = !result ? null
    : result.dot > 0.1 ? "positive" : result.dot < -0.1 ? "negative" : "zero";
  const predictionPassed = Boolean(prediction && actualSign && prediction === actualSign);
  const setComponent = (which: "a" | "b", index: 0 | 1, value: number) => {
    const normalized = Math.max(-VECTOR_LIMITS.componentMagnitude, Math.min(VECTOR_LIMITS.componentMagnitude, value));
    if (which === "a") setA((current) => index === 0 ? [normalized, current[1]] : [current[0], normalized]);
    else setB((current) => index === 0 ? [normalized, current[1]] : [current[0], normalized]);
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
  const choosePreset = (preset: Preset) => {
    setA(PRESETS[preset].a);
    setB(PRESETS[preset].b);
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
  const exportFigure = () => {
    const svg = document.getElementById("vectors-plot-svg");
    if (!svg) return;
    downloadText("vectors-plot.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    const lessonCosine = result.cosineSimilarity === null ? "undefined" : result.cosineSimilarity.toFixed(4);
    const lessonProj = result.projectionOnB ? `(${result.projectionOnB[0].toFixed(4)}, ${result.projectionOnB[1].toFixed(4)})` : "undefined";
    downloadText("vectors-recompute.py", [
      "# Recompute the current lesson vectors with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `a = np.array([${a[0]}, ${a[1]}], dtype=float)`,
      `b = np.array([${b[0]}, ${b[1]}], dtype=float)`,
      "dot = float(a @ b)",
      "norms = (np.linalg.norm(a), np.linalg.norm(b))",
      "cosine = dot / (norms[0] * norms[1]) if norms[0] and norms[1] else None",
      "proj = (dot / (b @ b)) * b if b @ b else None",
      `print(f"dot={dot:.4f} (lesson computed: ${result.dot.toFixed(4)})")`,
      `print(f"cosine={cosine} (lesson computed: ${lessonCosine})")`,
      `print(f"projection={proj} (lesson computed: ${lessonProj})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · vector geometry</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Vectors, similarity and projection</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          A vector is a short list of numbers with a direction and length. Search, ranking and machine learning often compare vectors; this experiment shows exactly what those comparisons measure in two dimensions.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          The dot product combines matching coordinates. Its sign tells whether two directions generally point together, apart or at right angles. Cosine similarity divides by both lengths so it focuses on direction. Projection takes the part of <span className="font-mono text-foreground">a</span> that lies along <span className="font-mono text-foreground">b</span>; the remaining green segment is perpendicular to <span className="font-mono text-foreground">b</span>.
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the vectors currently shown — a = ({a.join(", ")}), b = ({b.join(", ")}) — predict the sign of the dot product a·b, then check against the measured value. Changing any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Dot product sign prediction">
          {(["positive", "zero", "negative"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualSign && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: a·b = ${result.dot.toFixed(4)} is ${actualSign} for these coordinates.`
            : `Not this time: a·b = ${result.dot.toFixed(4)} is ${actualSign}. Look at the matching-coordinate products (${a[0]}×${b[0]} and ${a[1]}×${b[1]}) — their sum decides the sign.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set coordinates</strong> — drag the sliders or pick a starting pattern; the worker recomputes on every change.</li>
          <li><strong className="text-foreground">2. Read the geometry</strong> — dot sign, cosine, angle, projection and remainder update together in the table and plot.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then make a ⊥ b in the computed challenge below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the vectors</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("projection")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              <button type="button" onClick={() => choosePreset("projection")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Projection</button>
              <button type="button" onClick={() => choosePreset("orthogonal")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Perpendicular</button>
              <button type="button" onClick={() => choosePreset("opposite")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Opposite</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            {(["a", "b"] as const).map((which) => {
              const vector = which === "a" ? a : b;
              return (
                <fieldset key={which} className="rounded-lg border border-border p-3">
                  <legend className="px-1 text-sm font-medium">Vector {which}</legend>
                  <div className="grid gap-3 sm:grid-cols-2">
                    {vector.map((value, index) => (
                      <label key={index} className="text-sm">
                        <span className="flex justify-between gap-3 text-muted-foreground"><span>{which}<sub>{index + 1}</sub></span><output>{value.toFixed(1)}</output></span>
                        <input aria-label={`Vector ${which} component ${index + 1}`} type="range" min={-VECTOR_LIMITS.componentMagnitude} max={VECTOR_LIMITS.componentMagnitude} step={0.5} value={value} onChange={(event) => setComponent(which, index as 0 | 1, Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
                      </label>
                    ))}
                  </div>
                  <p className="mt-2 font-mono text-xs text-muted-foreground">{which} = {formatVector(vector)}</p>
                </fieldset>
              );
            })}
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing these coordinates in a local browser worker…" : computeError || "Waiting for a local result."
                : result.cosineSimilarity === null
                ? "At least one vector has zero length. Direction and cosine similarity are undefined, even though the dot product and distance still have values."
                : result.dot > 0
                  ? `The positive dot product (${result.dot.toFixed(2)}) means these vectors point partly in the same direction.`
                  : result.dot < 0
                    ? `The negative dot product (${result.dot.toFixed(2)}) means these vectors point partly in opposite directions.`
                    : "The dot product is zero: the vectors are perpendicular (or one has zero length)."}
              {" "}The projection equation is <span className="font-mono text-foreground">a = projᵦ(a) + (a − projᵦ(a))</span>; the remainder is orthogonal to <span className="font-mono text-foreground">b</span>.
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed geometry</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · exact current coordinates are shown in the table.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1.1fr)_minmax(220px,0.9fr)] lg:items-center">
              <VectorPlot a={a} b={b} projection={result.projectionOnB} activeElement={activeElement} onToggleElement={toggleElement} />
              <dl className="grid gap-2 sm:grid-cols-2 lg:grid-cols-1">
                <NumberMetric label="Dot product a · b" value={result.dot.toFixed(4)} description={`${a[0]}×${b[0]} + ${a[1]}×${b[1]}`} />
                <NumberMetric label="Cosine similarity" value={result.cosineSimilarity === null ? "undefined" : result.cosineSimilarity.toFixed(4)} description={result.cosineSimilarity === null ? "Undefined when either vector has zero length." : "Dot product divided by both vector lengths; range −1 to 1."} />
                <NumberMetric label="Angle" value={result.angleDegrees === null ? "undefined" : `${result.angleDegrees.toFixed(2)}°`} description="Angle between directions, when both lengths are nonzero." />
                <NumberMetric label="Euclidean distance" value={result.distance.toFixed(4)} description="Straight-line distance between the two arrow tips." />
                <NumberMetric label="projᵦ(a)" value={result.projectionOnB ? formatVector(result.projectionOnB) : "undefined"} description={result.projectionOnB ? `Scalar coefficient ${result.projectionScale?.toFixed(4)} times b.` : "Projection onto a zero vector is undefined."} />
                <NumberMetric label="Perpendicular remainder" value={result.rejectionFromB ? formatVector(result.rejectionFromB) : "undefined"} description="a minus its projection onto b." />
              </dl>
            </div>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Raw vector inputs and computed projection components</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Quantity</th><th className="px-3 py-2">First component</th><th className="px-3 py-2">Second component</th></tr></thead>
                <tbody className="divide-y divide-border">
                  <tr><th scope="row" className="px-3 py-2 font-medium">a</th><td className="px-3 py-2 font-mono">{a[0]}</td><td className="px-3 py-2 font-mono">{a[1]}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">b</th><td className="px-3 py-2 font-mono">{b[0]}</td><td className="px-3 py-2 font-mono">{b[1]}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">projection of a onto b</th><td className="px-3 py-2 font-mono">{result.projectionOnB?.[0].toFixed(4) ?? "undefined"}</td><td className="px-3 py-2 font-mono">{result.projectionOnB?.[1].toFixed(4) ?? "undefined"}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">perpendicular remainder</th><td className="px-3 py-2 font-mono">{result.rejectionFromB?.[0].toFixed(4) ?? "undefined"}</td><td className="px-3 py-2 font-mono">{result.rejectionFromB?.[1].toFixed(4) ?? "undefined"}</td></tr>
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Vectors" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "vectors",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "vectors" },
              config_field: "config",
              payload: { config: { vectorA: [...a], vectorB: [...b] }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing the current coordinates in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Make a and b perpendicular</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Predict which vector you will change. Then adjust the components until the measured dot product is within 0.1 of zero; both vectors must have nonzero length.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current vectors</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: the measured dot product is ${result.dot.toFixed(4)}, and both vectors have nonzero length.` : `Not yet: the measured dot product is ${result.dot.toFixed(4)}. Choose a nonzero perpendicular vector and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="a dot b equals sum a_i b_i" dangerouslySetInnerHTML={{ __html: equationHtml.dot }} />. Here that is <span className="font-mono text-foreground">a₁b₁ + a₂b₂</span>.</p>
              <p><span role="math" aria-label="cosine of a and b" dangerouslySetInnerHTML={{ __html: equationHtml.cos }} />. Cosine is undefined if either norm is zero; this lesson displays “undefined” rather than choosing a numeric substitute.</p>
              <p><span role="math" aria-label="projection of a onto b" dangerouslySetInnerHTML={{ __html: equationHtml.proj }} />. This projection is undefined when <span className="font-mono text-foreground">b = 0</span>. The Euclidean distance is <span role="math" aria-label="norm of a minus b" dangerouslySetInnerHTML={{ __html: equationHtml.dist }} />.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why the remainder is perpendicular</summary>
                <p className="mt-2 text-xs leading-5">
                  Write proj_b(a) = ((a·b)/(b·b))b. Then b·(a − proj_b(a)) = a·b − ((a·b)/(b·b))(b·b) = a·b − a·b = 0 — the green remainder is orthogonal to b by construction, for any a and nonzero b. The cosine bounds [−1, 1] come from Cauchy–Schwarz: |a·b| ≤ ‖a‖‖b‖, with equality exactly when a and b are parallel.
                </p>
              </details>
              <p>Coordinates are finite numbers in [−5, 5]. The plotted axes use the same fixed scale for both vectors. Calculations use JavaScript double-precision arithmetic; displayed values are rounded, but the challenge uses unrounded values.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.dot.html" target="_blank" rel="noreferrer">NumPy dot product reference</a> — coordinate-wise dot-product definition.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://scikit-learn.org/stable/modules/metrics.html#cosine-similarity" target="_blank" rel="noreferrer">scikit-learn cosine similarity reference</a> — normalized dot product used for similarity.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, prediction prompt, step-by-step strip, expandable derivation, plot-element highlighting, figure/Python export) · live computation uses only the current browser page. The 2D example illustrates vector geometry; higher-dimensional vectors use the same dot and projection formulas.</p>
        <Link href="/labs/retrieval" className="inline-block underline underline-offset-4 hover:text-foreground">Next: inspect vectors in a local retrieval pipeline →</Link>
      </footer>
    </div>
  );
}
