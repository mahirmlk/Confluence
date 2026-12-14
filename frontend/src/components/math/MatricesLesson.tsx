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
  formatMatrix,
  MATRIX_LIMITS,
  type MatrixTransformInspection,
} from "@confluence/math-core/matrix-core";

type Matrix = [[number, number], [number, number]];
type Preset = "reflection" | "shear" | "singular" | "spiral";

const PRESETS: Record<Preset, { matrix: Matrix; vector: [number, number] }> = {
  reflection: { matrix: [[1, 0], [0, -1]], vector: [2, 1] },
  shear: { matrix: [[1, 1], [0, 1]], vector: [2, 1] },
  singular: { matrix: [[1, 1], [1, 1]], vector: [2, -1] },
  spiral: { matrix: [[1.5, -0.5], [0.5, 1.5]], vector: [2, 0] },
};

const WIDTH = 440;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 3.5;
const SCALE = CENTER_X / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isMatrixInspection(value: unknown, matrix: Matrix, vector: [number, number]): value is MatrixTransformInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["matrix", "vector", "transformedVector", "rowProducts", "determinant", "trace", "rank", "isSingular", "inverse", "inverseCheckMaxDeviation", "frobeniusNorm", "eigenvalues", "eigenvectors", "axisImages"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  const isPair = (candidate: unknown): candidate is [number, number] => Array.isArray(candidate) && candidate.length === 2
    && Object.keys(candidate).length === 2 && Object.keys(candidate).every((key, index) => key === String(index))
    && candidate.every(isFiniteNumber);
  const isMatrixValue = (candidate: unknown): candidate is Matrix => Array.isArray(candidate) && candidate.length === 2
    && candidate.every(isPair);
  if (!isMatrixValue(result.matrix) || !isPair(result.vector)
    || !isPair(result.transformedVector) || !isPair(result.rowProducts)) return false;
  if (JSON.stringify(result.matrix) !== JSON.stringify(matrix) || JSON.stringify(result.vector) !== JSON.stringify(vector)) return false;

  const [[a, b], [c, d]] = matrix;
  const [x, y] = vector;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-10 * Math.max(1, Math.abs(expected));
  const determinant = a * d - b * c;
  const singular = Math.abs(determinant) <= 1e-12;
  if (!close(result.determinant, determinant) || !close(result.trace, a + d)) return false;
  if (!close(result.transformedVector[0], a * x + b * y) || !close(result.transformedVector[1], c * x + d * y)) return false;
  if (!close(result.rowProducts[0], a * x + b * y) || !close(result.rowProducts[1], c * x + d * y)) return false;
  if (result.isSingular !== singular) return false;
  if (singular ? result.inverse !== null : !isMatrixValue(result.inverse)) return false;
  const frobenius = Math.hypot(a, b, c, d);
  if (!close(result.frobeniusNorm, frobenius)) return false;
  const expectedRank = frobenius <= 1e-12 ? 0 : singular ? 1 : 2;
  if (result.rank !== expectedRank) return false;
  if (typeof result.eigenvalues !== "object" || result.eigenvalues === null) return false;
  const eigenvalues = result.eigenvalues as Record<string, unknown>;
  const discriminant = (a + d) * (a + d) - 4 * determinant;
  if (discriminant > 1e-12) {
    if (eigenvalues.kind !== "distinct-real" || !Array.isArray(eigenvalues.values)) return false;
    const root = Math.sqrt(discriminant);
    if (!close(eigenvalues.values[0], ((a + d) + root) / 2) || !close(eigenvalues.values[1], ((a + d) - root) / 2)) return false;
  } else if (discriminant < -1e-12) {
    if (eigenvalues.kind !== "complex") return false;
    if (!close(eigenvalues.real, (a + d) / 2) || !close(eigenvalues.imaginary, Math.sqrt(-discriminant) / 2)) return false;
  } else if (eigenvalues.kind !== "repeated-real" || !Array.isArray(eigenvalues.values)) {
    return false;
  }
  if (!Array.isArray(result.eigenvectors) || result.eigenvectors.length !== 2
    || result.eigenvectors.some((eigenvector) => eigenvector !== null && !isPair(eigenvector))) return false;
  if (typeof result.axisImages !== "object" || result.axisImages === null) return false;
  const axisImages = result.axisImages as Record<string, unknown>;
  const isPointList = (candidate: unknown): candidate is Array<[number, number]> => Array.isArray(candidate)
    && candidate.length === 9 && candidate.every(isPair);
  if (!isPointList(axisImages.x) || !isPointList(axisImages.y)) return false;
  if (!close(axisImages.x[8][0], 2 * a) || !close(axisImages.x[8][1], 2 * c)) return false;
  if (!close(axisImages.y[8][0], 2 * b) || !close(axisImages.y[8][1], 2 * d)) return false;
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

const MV_TEX = "(Mv)_1 = ax + by,\\qquad (Mv)_2 = cx + dy";
const DET_TEX = "\\det(M) = ad - bc";
const INV_TEX = "M^{-1} = \\dfrac{1}{\\det(M)}\\begin{pmatrix} d & -b \\\\ -c & a \\end{pmatrix}";
const CHAR_TEX = "\\lambda^2 - \\operatorname{tr}(M)\\lambda + \\det(M) = 0";

type PlotElement = "axis-x" | "axis-y" | "input" | "output" | "eigen";

function TransformPlot({
  matrix,
  vector,
  result,
  activeElement,
  onToggleElement,
}: {
  matrix: Matrix;
  vector: [number, number];
  result: MatrixTransformInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const ticks = [-3, -2, -1, 1, 2, 3];
  const point = (value: [number, number]) => `${toX(value[0]).toFixed(2)},${toY(value[1]).toFixed(2)}`;
  const originalEnd = { x: toX(vector[0]), y: toY(vector[1]) };
  const transformedEnd = { x: toX(result.transformedVector[0]), y: toY(result.transformedVector[1]) };
  const eigenvectorArrows = result.eigenvectors
    .filter((eigenvector): eigenvector is [number, number] => eigenvector !== null)
    .map((eigenvector) => ({
      eigenvector,
      end: { x: toX(eigenvector[0] * 2), y: toY(eigenvector[1] * 2) },
    }));

  return (
    <figure className="min-w-0" aria-labelledby="matrix-plot-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="matrices-plot-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="matrix-plot-title matrix-plot-description">
          <title id="matrix-plot-title">How the matrix transforms the plane</title>
          <desc id="matrix-plot-description">
            Faint lines are the original coordinate axes. Solid blue and purple lines are the images of those axes after applying the matrix; they may leave the fixed window, in which case the exact endpoints are in the table. The dashed grey arrow is the input vector and the solid blue arrow is its image. Amber arrows show eigenvector directions drawn at twice unit length.
          </desc>
          <defs>
            <marker id="arrow-vector" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#2563eb" /></marker>
            <marker id="arrow-eigen" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#d97706" /></marker>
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
          <line x1={toX(-EXTENT)} x2={toX(EXTENT)} y1={CENTER_Y} y2={CENTER_Y} stroke="currentColor" strokeOpacity="0.3" />
          <line x1={CENTER_X} x2={CENTER_X} y1={toY(-EXTENT)} y2={toY(EXTENT)} stroke="currentColor" strokeOpacity="0.3" />
          <text x={WIDTH - 12} y={CENTER_Y - 8} textAnchor="end" className="fill-muted-foreground" fontSize="9">x₁ (dimensionless)</text>
          <text x={CENTER_X + 10} y={16} className="fill-muted-foreground" fontSize="9">x₂ (dimensionless)</text>
          <polyline points={result.axisImages.x.map(point).join(" ")} fill="none" stroke="#2563eb" strokeWidth="2.5" opacity={opacityFor("axis-x")} />
          <polyline points={result.axisImages.y.map(point).join(" ")} fill="none" stroke="#7c3aed" strokeWidth="2.5" opacity={opacityFor("axis-y")} />
          <line x1={CENTER_X} y1={CENTER_Y} x2={originalEnd.x} y2={originalEnd.y} stroke="#64748b" strokeWidth="2" strokeDasharray="5 4" opacity={opacityFor("input")} />
          <g opacity={opacityFor("output")}>
            <line x1={CENTER_X} y1={CENTER_Y} x2={transformedEnd.x} y2={transformedEnd.y} stroke="#2563eb" strokeWidth="3" markerEnd="url(#arrow-vector)" />
            <circle cx={transformedEnd.x} cy={transformedEnd.y} r="4" fill="#2563eb" />
          </g>
          {eigenvectorArrows.map(({ eigenvector, end }, index) => (
            <line
              key={index}
              x1={CENTER_X}
              y1={CENTER_Y}
              x2={end.x}
              y2={end.y}
              stroke="#d97706"
              strokeWidth="2"
              strokeDasharray="2 3"
              markerEnd="url(#arrow-eigen)"
              opacity={opacityFor("eigen")}
              aria-label={`Eigenvector direction ${eigenvector.map((value) => value.toFixed(4)).join(", ")}`}
            />
          ))}
        </svg>
      </div>
      <figcaption id="matrix-plot-caption" className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "axis-x"} onClick={() => onToggleElement("axis-x")} className={`inline-flex items-center rounded px-1 ${activeElement === "axis-x" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />image of x₁ axis (column 1 × t)</button>
        <button type="button" aria-pressed={activeElement === "axis-y"} onClick={() => onToggleElement("axis-y")} className={`inline-flex items-center rounded px-1 ${activeElement === "axis-y" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-violet-600" />image of x₂ axis (column 2 × t)</button>
        <button type="button" aria-pressed={activeElement === "input"} onClick={() => onToggleElement("input")} className={`inline-flex items-center rounded px-1 ${activeElement === "input" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-slate-500" />input vector v</button>
        <button type="button" aria-pressed={activeElement === "output"} onClick={() => onToggleElement("output")} className={`inline-flex items-center rounded px-1 ${activeElement === "output" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />Mv</button>
        {eigenvectorArrows.length > 0 && <button type="button" aria-pressed={activeElement === "eigen"} onClick={() => onToggleElement("eigen")} className={`inline-flex items-center rounded px-1 ${activeElement === "eigen" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-amber-600" />eigenvector ×2 (direction only)</button>}
        <span>M = {formatMatrix(matrix)}</span>
      </figcaption>
    </figure>
  );
}

function eigenvalueText(result: MatrixTransformInspection): string {
  const { eigenvalues } = result;
  if (eigenvalues.kind === "complex") {
    return `${eigenvalues.real.toFixed(4)} ± ${eigenvalues.imaginary.toFixed(4)}i`;
  }
  return eigenvalues.values.map((value) => value.toFixed(4)).join(" and ");
}

export function MatricesLesson() {
  const [matrix, setMatrix] = useState<Matrix>(PRESETS.reflection.matrix);
  const [vector, setVector] = useState<[number, number]>(PRESETS.reflection.vector);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"increase" | "decrease" | "same" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    mv: katex.renderToString(MV_TEX, { throwOnError: false }),
    det: katex.renderToString(DET_TEX, { throwOnError: false }),
    inv: katex.renderToString(INV_TEX, { throwOnError: false }),
    char: katex.renderToString(CHAR_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<MatrixTransformInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    matrices: () => new Worker(new URL("./matrices.worker.ts", import.meta.url), { type: "module", name: "confluence-matrices" }),
  });
  const result = computedResult
    && JSON.stringify(computedResult.matrix) === JSON.stringify(matrix)
    && JSON.stringify(computedResult.vector) === JSON.stringify(vector)
    ? computedResult
    : null;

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
      const requestMatrix: Matrix = [ [...matrix[0]] as [number, number], [...matrix[1]] as [number, number] ];
      const requestVector: [number, number] = [...vector];
      const started = runner.start<MatrixTransformInspection>("matrices", { matrix: requestMatrix, vector: requestVector }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "matrices" || !isMatrixInspection(returned, requestMatrix, requestVector)) {
          throw new Error("The local matrix worker returned a result that does not match these entries.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local matrix calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [matrix, vector]);

  const challengePassed = Boolean(result && result.isSingular && result.frobeniusNorm > 0.5);
  const [[pa, pb], [pc, pd]] = matrix;
  const doubledDetDelta = pa * pd;
  const actualDetDirection: "increase" | "decrease" | "same" = doubledDetDelta > 1e-12 ? "increase" : doubledDetDelta < -1e-12 ? "decrease" : "same";
  const predictionPassed = prediction !== null && prediction === actualDetDirection;
  const setEntry = (row: 0 | 1, column: 0 | 1, value: number) => {
    const normalized = Math.max(-MATRIX_LIMITS.entryMagnitude, Math.min(MATRIX_LIMITS.entryMagnitude, value));
    setMatrix((current) => row === 0
      ? [[column === 0 ? normalized : current[0][0], column === 1 ? normalized : current[0][1]], current[1]]
      : [current[0], [column === 0 ? normalized : current[1][0], column === 1 ? normalized : current[1][1]]]);
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
  const setComponent = (index: 0 | 1, value: number) => {
    const normalized = Math.max(
      -MATRIX_LIMITS.vectorComponentMagnitude,
      Math.min(MATRIX_LIMITS.vectorComponentMagnitude, value),
    );
    setVector((current) => index === 0 ? [normalized, current[1]] : [current[0], normalized]);
    setChallengeChecked(false);
  };
  const choosePreset = (preset: Preset) => {
    setMatrix(PRESETS[preset].matrix);
    setVector(PRESETS[preset].vector);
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
    const svg = document.getElementById("matrices-plot-svg");
    if (!svg) return;
    downloadText("matrices-plot.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    const lessonMv = `(${result.transformedVector[0].toFixed(4)}, ${result.transformedVector[1].toFixed(4)})`;
    downloadText("matrices-recompute.py", [
      "# Recompute the current lesson transform with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `M = np.array([[${pa}, ${pb}], [${pc}, ${pd}]], dtype=float)`,
      `v = np.array([${vector[0]}, ${vector[1]}], dtype=float)`,
      "mv = M @ v",
      `print(f"Mv={mv} (lesson computed: ${lessonMv})")`,
      `print(f"det={np.linalg.det(M):.4f} (lesson computed: ${result.determinant.toFixed(4)})")`,
      `print(f"rank={np.linalg.matrix_rank(M)} (lesson computed: ${result.rank})")`,
      `print(f"eigvals={np.linalg.eigvals(M)} (lesson computed: ${eigenvalueText(result)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  const [[a, b], [c, d]] = matrix;
  const [x, y] = vector;

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · matrices and transformations</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Matrices stretch, turn and squash space</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          A 2×2 matrix is a rule that moves every point in the plane. Each output coordinate is a dot product of one matrix row with the input vector — the same operation a neural network layer performs millions of times. Change the entries and watch the plane itself deform.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Read the matrix by columns: column 1 is where the horizontal axis lands, column 2 is where the vertical axis lands, and every other point is the same blend of those two arrows. If the two column arrows line up, the whole plane collapses onto a single line — the matrix is singular and cannot be undone. Before touching a slider, predict: will doubling the top-left entry stretch the plane sideways, squash it, or tilt it?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Doubling entry M₁₁ (a) changes det(M) = ad − bc to 2ad − bc, so the determinant shifts by exactly ad = {pa}×{pd} = {doubledDetDelta.toFixed(2)} for the current matrix. Predict the direction of that shift, then check — changing any entry resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Determinant shift prediction">
          {(["increase", "decrease", "same"] as const).map((option) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{option === "same" ? "stays the same" : option}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: doubling a moves det by ad = ${doubledDetDelta.toFixed(2)} (${actualDetDirection}), from ${result.determinant.toFixed(4)} to ${(result.determinant + doubledDetDelta).toFixed(4)}.`
            : `Not this time: the shift is ad = ${doubledDetDelta.toFixed(2)} — the determinant would ${actualDetDirection} (from ${result.determinant.toFixed(4)} to ${(result.determinant + doubledDetDelta).toFixed(4)}). Only a or d being zero leaves it unchanged.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the matrix</strong> — drag entries or pick a starting pattern; the worker recomputes on every change.</li>
          <li><strong className="text-foreground">2. Read the deformation</strong> — axis images, determinant, rank and eigenvalues update together in the plot and table.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then make the matrix singular below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the matrix and vector</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("reflection")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
              <button type="button" onClick={() => choosePreset("reflection")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reflection</button>
              <button type="button" onClick={() => choosePreset("shear")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Shear</button>
              <button type="button" onClick={() => choosePreset("singular")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Singular</button>
              <button type="button" onClick={() => choosePreset("spiral")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Spiral (complex λ)</button>
            </div>
          </fieldset>

          <div className="mt-5 space-y-4">
            <fieldset className="rounded-lg border border-border p-3">
              <legend className="px-1 text-sm font-medium">Matrix M</legend>
              <div className="grid gap-3 sm:grid-cols-2">
                {([0, 1] as const).map((row) => ([0, 1] as const).map((column) => (
                  <label key={`${row}-${column}`} className="text-sm">
                    <span className="flex justify-between gap-3 text-muted-foreground"><span>M<sub>{row + 1}{column + 1}</sub></span><output>{matrix[row][column].toFixed(2)}</output></span>
                    <input
                      aria-label={`Matrix entry row ${row + 1} column ${column + 1}`}
                      type="range"
                      min={-MATRIX_LIMITS.entryMagnitude}
                      max={MATRIX_LIMITS.entryMagnitude}
                      step={0.25}
                      value={matrix[row][column]}
                      onChange={(event) => setEntry(row, column, Number(event.target.value))}
                      className="mt-2 w-full accent-blue-600"
                    />
                  </label>
                )))}
              </div>
              <p className="mt-2 font-mono text-xs text-muted-foreground">M = {formatMatrix(matrix)}</p>
            </fieldset>

            <fieldset className="rounded-lg border border-border p-3">
              <legend className="px-1 text-sm font-medium">Input vector v</legend>
              <div className="grid gap-3 sm:grid-cols-2">
                <label className="text-sm">
                  <span className="flex justify-between gap-3 text-muted-foreground"><span>v₁</span><output>{x.toFixed(1)}</output></span>
                  <input aria-label="Vector component 1" type="range" min={-MATRIX_LIMITS.vectorComponentMagnitude} max={MATRIX_LIMITS.vectorComponentMagnitude} step={0.5} value={x} onChange={(event) => setComponent(0, Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
                </label>
                <label className="text-sm">
                  <span className="flex justify-between gap-3 text-muted-foreground"><span>v₂</span><output>{y.toFixed(1)}</output></span>
                  <input aria-label="Vector component 2" type="range" min={-MATRIX_LIMITS.vectorComponentMagnitude} max={MATRIX_LIMITS.vectorComponentMagnitude} step={0.5} value={y} onChange={(event) => setComponent(1, Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
                </label>
              </div>
            </fieldset>
          </div>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this transform in a local browser worker…" : computeError || "Waiting for a local result."
                : result.isSingular
                  ? `Determinant is ${result.determinant.toFixed(4)}: the two axis images are parallel, so the plane collapses to rank ${result.rank}. No inverse exists — many inputs map to the same output.`
                  : `Determinant ${result.determinant.toFixed(4)} scales areas by |det| and ${result.determinant < 0 ? "flips orientation (a reflection is involved)" : "keeps orientation"}. The inverse check confirms M·M⁻¹ ≈ I within ${result.inverseCheckMaxDeviation?.toExponential(2)}.`
                }
              {" "}Eigenvalues {result ? eigenvalueText(result) : "…"} describe pure stretches along eigenvector directions; a complex pair means rotation is mixed with scaling and no real direction is preserved.
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed transform</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · the plot window is fixed at ±3.5; exact endpoints are in the table.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(220px,0.85fr)] lg:items-start">
              <TransformPlot matrix={matrix} vector={vector} result={result} activeElement={activeElement} onToggleElement={toggleElement} />
              <dl className="grid gap-2 sm:grid-cols-2 lg:grid-cols-1">
                <NumberMetric label="Mv (output vector)" value={`(${result.transformedVector[0].toFixed(4)}, ${result.transformedVector[1].toFixed(4)})`} description={`Row 1: ${a}×${x} + ${b}×${y} = ${result.rowProducts[0].toFixed(4)}. Row 2: ${c}×${x} + ${d}×${y} = ${result.rowProducts[1].toFixed(4)}.`} />
                <NumberMetric label="Determinant" value={result.determinant.toFixed(4)} description="ad − bc. Signed area scale; zero means singular." />
                <NumberMetric label="Trace" value={result.trace.toFixed(4)} description="a + d. Appears in the characteristic equation λ² − trace·λ + det = 0." />
                <NumberMetric label="Rank" value={String(result.rank)} description={result.rank === 2 ? "Columns are independent; the transform is invertible." : result.rank === 1 ? "Columns are parallel; one direction of information is lost." : "The zero matrix maps everything to the origin."} />
                <NumberMetric label="Eigenvalues" value={eigenvalueText(result)} description={result.eigenvalues.kind === "complex" ? "Complex pair: rotation plus scaling, no preserved real direction." : result.eigenvalues.kind === "repeated-real" ? "Repeated eigenvalue from the characteristic equation." : "Two distinct real stretches along the eigenvector directions below."} />
                <NumberMetric label="Inverse" value={result.inverse ? `[[${result.inverse[0][0].toFixed(4)}, ${result.inverse[0][1].toFixed(4)}], [${result.inverse[1][0].toFixed(4)}, ${result.inverse[1][1].toFixed(4)}]]` : "undefined (singular)"} description={result.inverse ? `M⁻¹ = (1/det)[[d, −b], [−c, a]]; check deviation ${result.inverseCheckMaxDeviation?.toExponential(2)}.` : "A singular matrix has no inverse; the transform cannot be undone."} />
              </dl>
            </div>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[460px] text-left text-sm">
                <caption className="sr-only">Matrix entries, input vector, and exact transformed axis endpoints at t = 2</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Quantity</th><th className="px-3 py-2">First value</th><th className="px-3 py-2">Second value</th></tr></thead>
                <tbody className="divide-y divide-border">
                  <tr><th scope="row" className="px-3 py-2 font-medium">M row 1</th><td className="px-3 py-2 font-mono">{a}</td><td className="px-3 py-2 font-mono">{b}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">M row 2</th><td className="px-3 py-2 font-mono">{c}</td><td className="px-3 py-2 font-mono">{d}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">v → Mv</th><td className="px-3 py-2 font-mono">({x}, {y})</td><td className="px-3 py-2 font-mono">({result.transformedVector[0].toFixed(4)}, {result.transformedVector[1].toFixed(4)})</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">M·(2, 0) endpoint</th><td className="px-3 py-2 font-mono">{result.axisImages.x[8][0].toFixed(4)}</td><td className="px-3 py-2 font-mono">{result.axisImages.x[8][1].toFixed(4)}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">M·(0, 2) endpoint</th><td className="px-3 py-2 font-mono">{result.axisImages.y[8][0].toFixed(4)}</td><td className="px-3 py-2 font-mono">{result.axisImages.y[8][1].toFixed(4)}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">Eigenvector 1 (unit)</th><td className="px-3 py-2 font-mono">{result.eigenvectors[0] ? result.eigenvectors[0][0].toFixed(4) : "none"}</td><td className="px-3 py-2 font-mono">{result.eigenvectors[0] ? result.eigenvectors[0][1].toFixed(4) : "none"}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">Eigenvector 2 (unit)</th><td className="px-3 py-2 font-mono">{result.eigenvectors[1] ? result.eigenvectors[1][0].toFixed(4) : "none"}</td><td className="px-3 py-2 font-mono">{result.eigenvectors[1] ? result.eigenvectors[1][1].toFixed(4) : "none"}</td></tr>
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Matrices" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "matrices",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "matrices" },
              config_field: "config",
              payload: { config: { matrix, vector }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this transform in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Make the matrix singular — without zeroing it out</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Predict which two entries control singularity. Then adjust the sliders until the measured determinant is 0 while the matrix is clearly nonzero (Frobenius norm above 0.5). The Singular preset shows one solution; find a different one.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current matrix</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: determinant ${result.determinant.toFixed(6)} with Frobenius norm ${result.frobeniusNorm.toFixed(4)} — the plane collapses to a line, yet M is not the zero matrix.` : `Not yet: determinant is ${result.determinant.toFixed(4)} and rank is ${result.rank}. Make the columns parallel (ad = bc) with a nonzero matrix and check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p><span role="math" aria-label="Mv rows are row dot products" dangerouslySetInnerHTML={{ __html: equationHtml.mv }} />: each output is the dot product of a matrix row with v. Column 1 of M is M·(1, 0) and column 2 is M·(0, 1).</p>
              <p><span role="math" aria-label="determinant" dangerouslySetInnerHTML={{ __html: equationHtml.det }} />. The determinant is the signed area of the parallelogram spanned by the two columns; it is zero exactly when the columns are parallel (singular).</p>
              <p><span role="math" aria-label="matrix inverse" dangerouslySetInnerHTML={{ __html: equationHtml.inv }} /> when det ≠ 0. This lesson verifies M·M⁻¹ ≈ I numerically and reports the largest deviation instead of asking you to trust the formula.</p>
              <p>Eigenvalues solve <span role="math" aria-label="characteristic equation" dangerouslySetInnerHTML={{ __html: equationHtml.char }} />. A negative discriminant gives a complex pair — rotation mixed with scaling — and no real eigenvector. A repeated eigenvalue from a scalar matrix (λI) preserves every direction, so no single eigenvector is reported.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why det(M) = ad − bc, and where the inverse comes from</summary>
                <p className="mt-2 text-xs leading-5">
                  The columns are u = (a, c) and w = (b, d). The signed area of the parallelogram they span is u₁w₂ − u₂w₁ = ad − bc: base ‖u‖ times the perpendicular height ‖w‖·sin θ, and expanding ‖u‖‖w‖sin θ with u·w = ‖u‖‖w‖cos θ gives exactly ad − bc. Zero area ⟺ sin θ = 0 ⟺ columns parallel ⟺ singular. For the inverse, solve Mz = e₁ and Mz = e₂ directly: z = (d, −c)/det and (−b, a)/det satisfy both systems when det ≠ 0, which is exactly the adjugate formula above — substitution verifies M·M⁻¹ = I entry by entry. Eigenvalues come from det(M − λI) = 0, i.e. (a−λ)(d−λ) − bc = 0, which expands to the characteristic equation shown here.
                </p>
              </details>
              <p>Entries are finite numbers in [−3, 3]; v components in [−5, 5]. The plot window is fixed at ±3.5, so fast-growing transforms leave the window; the table always shows exact endpoints. Arithmetic is JavaScript double precision; displayed values are rounded, checks use unrounded values.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.matmul.html" target="_blank" rel="noreferrer">NumPy matmul reference</a> — row-by-column matrix multiplication.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html" target="_blank" rel="noreferrer">NumPy eig reference</a> — eigenvalues and eigenvectors, including complex pairs.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html" target="_blank" rel="noreferrer">NumPy det reference</a> — determinant as signed area scaling.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, determinant-shift prediction, step strip, expandable derivation, plot highlighting, figure/Python export) · live computation uses only the current browser page. The 2×2 case is the smallest honest example; the same row-dot-product rule defines matrix multiplication in every dimension, and singular behaviour is what makes PCA directions and LoRA updates interesting.</p>
        <p>
          <Link href="/labs/foundations/vectors" className="underline underline-offset-4 hover:text-foreground">← Vectors and similarity</Link>
          {" · "}
          <Link href="/labs/ml/classical" className="underline underline-offset-4 hover:text-foreground">Next: see matrices at work in the classical ML lab →</Link>
        </p>
      </footer>
    </div>
  );
}
