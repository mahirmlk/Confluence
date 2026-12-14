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
  MATRIX_SVD_LIMITS,
  type MatrixSvdInspection,
} from "@confluence/math-core/matrix-svd-core";

type Matrix = [[number, number], [number, number]];
type Preset = "stretch" | "shear" | "singular" | "spiral";

const PRESETS: Record<Preset, Matrix> = {
  stretch: [[2, 0], [0, 0.5]],
  shear: [[1, 1], [0, 1]],
  singular: [[1, 1], [1, 1]],
  spiral: [[1.5, -0.5], [0.5, 1.5]],
};

const WIDTH = 440;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 3.5;
const SCALE = CENTER_X / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;
const UNIT_CIRCLE = Array.from({ length: 25 }, (_, index) => {
  const angle = (2 * Math.PI * index) / 24;
  return [Math.cos(angle), Math.sin(angle)] as [number, number];
});

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPair(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2
    && Object.keys(value).length === 2 && Object.keys(value).every((key, index) => key === String(index))
    && value.every(isFiniteNumber);
}

function isMatrixSvdInspection(value: unknown, matrix: Matrix): value is MatrixSvdInspection {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const keys = ["matrix", "singularValues", "energyFractions", "conditionNumber", "isSingular", "frobeniusNorm", "leftSingularVectors", "rightSingularVectors", "rank1Reconstruction", "fullReconstruction", "rank1ReconstructionError", "fullReconstructionError", "imageOfCircle", "rank1ImageOfCircle"];
  if (Object.keys(result).length !== keys.length || keys.some((key) => !Object.hasOwn(result, key))) return false;
  if (!Array.isArray(result.matrix) || JSON.stringify(result.matrix) !== JSON.stringify(matrix)) return false;
  if (!isPair(result.singularValues)) return false;
  const [sigma1, sigma2] = result.singularValues;
  if (sigma1 < sigma2 || sigma2 < 0) return false;
  if (!isFiniteNumber(result.rank1ReconstructionError) || !isFiniteNumber(result.fullReconstructionError)) return false;
  if (result.fullReconstructionError > 1e-9) return false;
  const close = (actual: unknown, expected: number) => isFiniteNumber(actual)
    && Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (sigma1 > 1e-12 && !close(result.rank1ReconstructionError, sigma2)) return false;
  const isVectorList = (candidate: unknown): candidate is Array<[number, number] | null> => Array.isArray(candidate)
    && candidate.length === 2 && candidate.every((vector) => vector === null || isPair(vector));
  if (!isVectorList(result.leftSingularVectors) || !isVectorList(result.rightSingularVectors)) return false;
  const isPointList = (candidate: unknown): candidate is Array<[number, number]> => Array.isArray(candidate)
    && candidate.length === 25 && candidate.every(isPair);
  if (!isPointList(result.imageOfCircle) || !isPointList(result.rank1ImageOfCircle)) return false;
  if (!Array.isArray(result.energyFractions) || result.energyFractions.length !== 2
    || result.energyFractions.some((value) => value !== null && !isFiniteNumber(value))) return false;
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

const SVD_TEX = "A = U\\Sigma V^{\\top} = \\sigma_1 u_1 v_1^{\\top} + \\sigma_2 u_2 v_2^{\\top}";
const ATA_TEX = "\\sigma_i^2 = \\lambda_i(A^{\\top}A),\\qquad u_i = \\dfrac{A v_i}{\\sigma_i}";
const ENERGY_TEX = "\\text{energy in rank-1 term} = \\dfrac{\\sigma_1^2}{\\sigma_1^2 + \\sigma_2^2}";

type PlotElement = "unit-circle" | "ellipse" | "rank1";

function SvdPlot({ result, activeElement, onToggleElement }: {
  result: MatrixSvdInspection;
  activeElement: PlotElement | null;
  onToggleElement: (element: PlotElement) => void;
}) {
  const opacityFor = (element: PlotElement) => (activeElement === null || activeElement === element ? 1 : 0.15);
  const ticks = [-3, -2, -1, 1, 2, 3];
  const points = (list: Array<[number, number]>) => list.map((point) => `${toX(point[0]).toFixed(2)},${toY(point[1]).toFixed(2)}`).join(" ");
  return (
    <figure className="min-w-0" aria-labelledby="svd-plot-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg id="svd-plot-svg" viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="svd-plot-title svd-plot-description">
          <title id="svd-plot-title">How the matrix reshapes the unit circle</title>
          <desc id="svd-plot-description">
            The faint circle is the unit circle before transformation. The solid blue ellipse is its image under the matrix — every matrix maps the unit circle to an ellipse whose semi-axis lengths are the singular values. Geometry may leave the fixed ±3.5 window; exact values are in the table.
          </desc>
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
          <polyline points={points(UNIT_CIRCLE)} fill="none" stroke="#94a3b8" strokeWidth="1.5" strokeDasharray="4 3" opacity={opacityFor("unit-circle")} />
          <polyline points={points(result.imageOfCircle)} fill="none" stroke="#2563eb" strokeWidth="2.5" opacity={opacityFor("ellipse")} />
          <polyline points={points(result.rank1ImageOfCircle)} fill="none" stroke="#d97706" strokeWidth="2" strokeDasharray="6 3" opacity={opacityFor("rank1")} />
        </svg>
      </div>
      <figcaption id="svd-plot-caption" className="mt-3 flex flex-wrap gap-x-4 gap-y-2 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeElement === "unit-circle"} onClick={() => onToggleElement("unit-circle")} className={`inline-flex items-center rounded px-1 ${activeElement === "unit-circle" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-slate-400" />unit circle (before)</button>
        <button type="button" aria-pressed={activeElement === "ellipse"} onClick={() => onToggleElement("ellipse")} className={`inline-flex items-center rounded px-1 ${activeElement === "ellipse" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />image under M (ellipse; semi-axes = σ₁, σ₂)</button>
        <button type="button" aria-pressed={activeElement === "rank1"} onClick={() => onToggleElement("rank1")} className={`inline-flex items-center rounded px-1 ${activeElement === "rank1" ? "bg-primary/10" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-dashed border-amber-600" />rank-1 approximation image (a line segment)</button>
      </figcaption>
    </figure>
  );
}

export function SvdLesson() {
  const [matrix, setMatrix] = useState<Matrix>(PRESETS.stretch);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [activeElement, setActiveElement] = useState<PlotElement | null>(null);
  const [prediction, setPrediction] = useState<"over90" | "50to90" | "under50" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleElement = (element: PlotElement) => setActiveElement((current) => (current === element ? null : element));
  const equationHtml = useMemo(() => ({
    svd: katex.renderToString(SVD_TEX, { throwOnError: false }),
    ata: katex.renderToString(ATA_TEX, { throwOnError: false }),
    energy: katex.renderToString(ENERGY_TEX, { throwOnError: false }),
  }), []);
  const [computedResult, setComputedResult] = useState<MatrixSvdInspection | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "matrix-svd": () => new Worker(new URL("./matrix-svd.worker.ts", import.meta.url), { type: "module", name: "confluence-matrix-svd" }),
  });
  const result = computedResult && JSON.stringify(computedResult.matrix) === JSON.stringify(matrix) ? computedResult : null;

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
      const requestMatrix: Matrix = [[...matrix[0]] as [number, number], [...matrix[1]] as [number, number]];
      const started = runner.start<MatrixSvdInspection>("matrix-svd", { matrix: requestMatrix }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "matrix-svd" || !isMatrixSvdInspection(returned, requestMatrix)) {
          throw new Error("The local SVD worker returned a result that does not match these entries.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local SVD calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [matrix]);

  const [sigma1, sigma2] = result ? result.singularValues : [0, 0];
  const challengePassed = Boolean(result && sigma1 >= 0.5 && sigma2 / sigma1 <= 0.1);
  const energyShare = result?.energyFractions[0] ?? null;
  const actualEnergyBand: "over90" | "50to90" | "under50" | null = energyShare === null ? null
    : energyShare > 0.9 ? "over90" : energyShare >= 0.5 ? "50to90" : "under50";
  const predictionPassed = prediction !== null && actualEnergyBand !== null && prediction === actualEnergyBand;
  const setEntry = (row: 0 | 1, column: 0 | 1, value: number) => {
    const normalized = Math.max(-MATRIX_SVD_LIMITS.entryMagnitude, Math.min(MATRIX_SVD_LIMITS.entryMagnitude, value));
    setMatrix((current) => row === 0
      ? [[column === 0 ? normalized : current[0][0], column === 1 ? normalized : current[0][1]], current[1]]
      : [current[0], [column === 0 ? normalized : current[1][0], column === 1 ? normalized : current[1][1]]]);
    setChallengeChecked(false);
    setPredictionChecked(false);
  };
  const choosePreset = (preset: Preset) => {
    setMatrix(PRESETS[preset]);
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
    const svg = document.getElementById("svd-plot-svg");
    if (!svg) return;
    downloadText("svd-plot.svg", new XMLSerializer().serializeToString(svg), "image/svg+xml;charset=utf-8");
  };
  const exportPython = () => {
    if (!result) return;
    const [[ea, eb], [ec, ed]] = matrix;
    downloadText("svd-recompute.py", [
      "# Recompute the current lesson decomposition with NumPy and compare with the lesson readouts.",
      "import numpy as np",
      "",
      `A = np.array([[${ea}, ${eb}], [${ec}, ${ed}]], dtype=float)`,
      "U, S, Vt = np.linalg.svd(A)",
      `print(f"singular values={S} (lesson computed: ${sigma1.toFixed(4)}, ${sigma2.toFixed(4)})")`,
      `print(f"rank-1 reconstruction error={np.linalg.norm(A - S[0] * np.outer(U[:, 0], Vt[0])):.4f} (lesson computed: ${result.rank1ReconstructionError.toFixed(4)})")`,
      `print(f"full reconstruction error={np.linalg.norm(A - U @ np.diag(S) @ Vt):.2e} (lesson computed: ${result.fullReconstructionError.toExponential(2)})")`,
      "",
    ].join("\n"), "text/x-python;charset=utf-8");
  };

  return (
    <div className="mx-auto max-w-7xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Mathematical foundations · SVD and low-rank approximation</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Every matrix is a rotation, a stretch, then a rotation</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          The singular value decomposition rewrites any matrix as A = UΣVᵀ: rotate the input, scale each axis by a singular value, rotate again. The two numbers σ₁ ≥ σ₂ tell you how much the matrix stretches its most-stretched direction and how much it crushes the least — and whether throwing the second axis away (a rank-1 approximation) costs you anything. This is the same mathematics behind PCA directions and LoRA&apos;s low-rank updates.
        </p>
      </header>

      <section className="mt-7 rounded-xl border border-border bg-secondary/50 p-4 sm:p-5" aria-labelledby="intuition-title">
        <h2 id="intuition-title" className="font-semibold">Intuition</h2>
        <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
          Send the unit circle through the matrix. It always comes out as an ellipse whose semi-axis lengths are exactly the singular values — that is why the plot shows the circle&apos;s image. If σ₂ is tiny next to σ₁, the ellipse is nearly a line segment: the matrix is almost rank-1, and keeping only σ₁u₁v₁ᵀ loses almost nothing. Predict first: which entry change would flatten the ellipse most — scaling a whole row, or making the two columns parallel?
        </p>
      </section>

      <section className="mt-6 rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you drag</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the matrix currently shown, how much of the total energy σ₁²/(σ₁²+σ₂²) does the rank-1 term carry? Predict the band, then check against the computed decomposition — changing any entry resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Rank-1 energy prediction">
          {([["over90", "over 90%"], ["50to90", "50–90%"], ["under50", "under 50%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-primary/10" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result || energyShare === null} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && energyShare !== null && actualEnergyBand && (
          <p role="status" className="mt-2 text-sm">{predictionPassed
            ? `Correct: σ₁² carries ${(energyShare * 100).toFixed(1)}% of the energy (σ₁=${sigma1.toFixed(4)}, σ₂=${sigma2.toFixed(4)}).`
            : `Not this time: the rank-1 term carries ${(energyShare * 100).toFixed(1)}% (σ₁²/(σ₁²+σ₂²) with σ₁=${sigma1.toFixed(4)}, σ₂=${sigma2.toFixed(4)}). Squash σ₂ relative to σ₁ — flatten the ellipse — to push the share up.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the matrix</strong> — drag entries or pick a starting pattern; the worker recomputes on every change.</li>
          <li><strong className="text-foreground">2. Read the ellipse</strong> — semi-axes are σ₁, σ₂; the dashed segment is the rank-1 image whose error is exactly σ₂.</li>
          <li><strong className="text-foreground">3. Inspect and challenge</strong> — open the formulas for derivations, then flatten the matrix to almost rank-1 below.</li>
        </ol>
      </section>

      <div className="mt-8 grid gap-8 xl:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
        <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="experiment-title">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div><h2 id="experiment-title" className="text-xl font-semibold">Change the matrix</h2><p className="mt-1 text-sm text-muted-foreground">All values recalculate in a local browser worker.</p>{computeEstimate && <div className="mt-2"><ComputeEstimateNote estimate={computeEstimate} /></div>}</div>
            <button type="button" onClick={() => choosePreset("stretch")} className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Reset</button>
          </div>

          <fieldset className="mt-5">
            <legend className="text-sm font-medium">Starting pattern</legend>
            <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
              <button type="button" onClick={() => choosePreset("stretch")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Stretch</button>
              <button type="button" onClick={() => choosePreset("shear")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Shear</button>
              <button type="button" onClick={() => choosePreset("singular")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Singular</button>
              <button type="button" onClick={() => choosePreset("spiral")} className="rounded-lg border border-border px-2 py-2 text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Equal σ</button>
            </div>
          </fieldset>

          <fieldset className="mt-5 rounded-lg border border-border p-3">
            <legend className="px-1 text-sm font-medium">Matrix A</legend>
            <div className="grid gap-3 sm:grid-cols-2">
              {([0, 1] as const).map((row) => ([0, 1] as const).map((column) => (
                <label key={`${row}-${column}`} className="text-sm">
                  <span className="flex justify-between gap-3 text-muted-foreground"><span>A<sub>{row + 1}{column + 1}</sub></span><output>{matrix[row][column].toFixed(2)}</output></span>
                  <input
                    aria-label={`Matrix entry row ${row + 1} column ${column + 1}`}
                    type="range"
                    min={-MATRIX_SVD_LIMITS.entryMagnitude}
                    max={MATRIX_SVD_LIMITS.entryMagnitude}
                    step={0.25}
                    value={matrix[row][column]}
                    onChange={(event) => setEntry(row, column, Number(event.target.value))}
                    className="mt-2 w-full accent-blue-600"
                  />
                </label>
              )))}
            </div>
          </fieldset>

          <div className="mt-5 rounded-lg bg-secondary/60 p-4 text-sm leading-6">
            <h3 className="font-semibold">What to notice</h3>
            <p className="mt-1 text-muted-foreground">
              {!result
                ? isComputing ? "Computing this decomposition in a local browser worker…" : computeError || "Waiting for a local result."
                : result.isSingular
                  ? `σ₂ = ${sigma2.toFixed(4)}: the ellipse collapses to a segment, the condition number is infinite (unavailable), and the rank-1 reconstruction is already exact (error ${result.rank1ReconstructionError.toExponential(2)}).`
                  : `Keeping only σ₁ costs Frobenius error ${result.rank1ReconstructionError.toFixed(4)} — exactly σ₂. The full decomposition reconstructs A to within ${result.fullReconstructionError.toExponential(2)}, which is the numerical proof that nothing was hidden.`}
              {" "}Energy here means σᵢ² shares of ‖A‖²_F; the rank-1 term carries {result && result.energyFractions[0] !== null ? `${(result.energyFractions[0] * 100).toFixed(1)}%` : "—"} of it.
            </p>
          </div>
        </section>

        <section className="space-y-6" aria-labelledby="evidence-title">
          <div className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <h2 id="evidence-title" className="text-xl font-semibold">Computed decomposition</h2>
            <p className="mt-1 text-sm text-muted-foreground">Live local computation · the plot window is fixed at ±3.5; exact endpoints are in the table.</p>
            {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
            {result ? <>
            <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(220px,0.85fr)] lg:items-start">
              <SvdPlot result={result} activeElement={activeElement} onToggleElement={toggleElement} />
              <dl className="grid gap-2 sm:grid-cols-2 lg:grid-cols-1">
                <NumberMetric label="σ₁ (largest singular value)" value={sigma1.toFixed(4)} description="Greatest stretch any input direction receives." />
                <NumberMetric label="σ₂ (smallest singular value)" value={sigma2.toFixed(4)} description="Least stretch; zero means singular." />
                <NumberMetric label="Rank-1 reconstruction error" value={result.rank1ReconstructionError.toFixed(4)} description="Frobenius distance ‖A − σ₁u₁v₁ᵀ‖; equals σ₂ by Eckart–Young." />
                <NumberMetric label="Full reconstruction error" value={result.fullReconstructionError.toExponential(2)} description="‖A − UΣVᵀ‖; near machine precision confirms the factorization." />
                <NumberMetric label="Energy in rank-1 term" value={result.energyFractions[0] === null ? "undefined" : `${(result.energyFractions[0] * 100).toFixed(1)}%`} description="σ₁² / (σ₁² + σ₂²). Undefined for the zero matrix." />
                <NumberMetric label="Condition number σ₁/σ₂" value={result.conditionNumber === null ? "infinite (singular)" : result.conditionNumber.toFixed(4)} description="How much the matrix can amplify relative uncertainty; infinite when singular." />
              </dl>
            </div>
            <div className="mt-5 overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[520px] text-left text-sm">
                <caption className="sr-only">Singular vectors and reconstructions for this matrix</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Quantity</th><th className="px-3 py-2">First</th><th className="px-3 py-2">Second</th></tr></thead>
                <tbody className="divide-y divide-border">
                  <tr><th scope="row" className="px-3 py-2 font-medium">v₁, v₂ (rows of Vᵀ)</th><td className="px-3 py-2 font-mono">{result.rightSingularVectors[0] ? `(${result.rightSingularVectors[0].map((v) => v.toFixed(4)).join(", ")})` : "none"}</td><td className="px-3 py-2 font-mono">{result.rightSingularVectors[1] ? `(${result.rightSingularVectors[1].map((v) => v.toFixed(4)).join(", ")})` : "none"}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">u₁, u₂ (columns of U)</th><td className="px-3 py-2 font-mono">{result.leftSingularVectors[0] ? `(${result.leftSingularVectors[0].map((v) => v.toFixed(4)).join(", ")})` : "none"}</td><td className="px-3 py-2 font-mono">{result.leftSingularVectors[1] ? `(${result.leftSingularVectors[1].map((v) => v.toFixed(4)).join(", ")})` : "none"}</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">Rank-1 reconstruction</th><td className="px-3 py-2 font-mono">[[{result.rank1Reconstruction[0].map((v) => v.toFixed(4)).join(", ")}]]</td><td className="px-3 py-2 font-mono">[[{result.rank1Reconstruction[1].map((v) => v.toFixed(4)).join(", ")}]]</td></tr>
                  <tr><th scope="row" className="px-3 py-2 font-medium">Full reconstruction</th><td className="px-3 py-2 font-mono">[[{result.fullReconstruction[0].map((v) => v.toFixed(4)).join(", ")}]]</td><td className="px-3 py-2 font-mono">[[{result.fullReconstruction[1].map((v) => v.toFixed(4)).join(", ")}]]</td></tr>
                </tbody>
              </table>
            </div>
            {result && !isComputing && (
              <div className="mt-3 flex flex-wrap gap-2">
                <button type="button" onClick={exportFigure} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export figure (SVG)</button>
                <button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs hover:bg-secondary">Export Python</button>
              </div>
            )}
            {result && runMeta && !isComputing && <SaveGuestLabArtifactButton title="Matrix SVD" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: runMeta.runId,
              module_id: "matrix-svd",
              execution_mode: "live-local",
              created_at: runMeta.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: { engine: runMeta.source, algorithm: "matrix-svd" },
              config_field: "config",
              payload: { config: { matrix }, result: result as unknown as Record<string, unknown> },
            })} />}
            </> : <p role={computeError ? "alert" : "status"} className="mt-4 text-sm text-muted-foreground">
              {isComputing ? "Computing this decomposition in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>}
          </div>

          <section className="rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h2 id="challenge-title" className="mt-1 text-lg font-semibold">Make the matrix almost rank-1</h2>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Predict which entries to move. Then adjust the sliders until σ₂ is at most 10% of σ₁ while σ₁ is at least 0.5 — the matrix is then well described by a single u₁v₁ᵀ term, the same compression LoRA exploits when it freezes a large matrix and trains only a low-rank update.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current matrix</button>
            {challengeChecked && result && <p role="status" className="mt-3 text-sm">{challengePassed ? `Solved: σ₂/σ₁ = ${(sigma2 / sigma1).toFixed(4)} with σ₁ = ${sigma1.toFixed(4)} — the rank-1 term alone keeps at least 99% of the energy.` : `Not yet: σ₁ = ${sigma1.toFixed(4)}, σ₂/σ₁ = ${sigma1 > 0 ? (sigma2 / sigma1).toFixed(4) : "undefined"}. Flatten the ellipse (make the columns nearly parallel) while keeping a real stretch, then check again.`}</p>}
          </section>

          <details className="rounded-xl border border-border bg-card p-5 sm:p-6">
            <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas and assumptions</summary>
            <div className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
              <p>Singular values are square roots of the eigenvalues of <span className="font-mono text-foreground">AᵀA</span>; right singular vectors <span className="font-mono text-foreground">vᵢ</span> are its orthonormal eigenvectors, and <span role="math" aria-label="u i equals A v i over sigma i" dangerouslySetInnerHTML={{ __html: equationHtml.ata }} />. Then <span role="math" aria-label="A equals U Sigma V transpose" dangerouslySetInnerHTML={{ __html: equationHtml.svd }} /> exactly — this lesson verifies that identity numerically on every run instead of asking you to trust it.</p>
              <p>By Eckart–Young, σ₁u₁v₁ᵀ is the best rank-1 approximation in Frobenius norm, and its error is exactly σ₂. Energy fractions use <span role="math" aria-label="rank-1 energy fraction" dangerouslySetInnerHTML={{ __html: equationHtml.energy }} />; for the zero matrix those fractions are undefined and reported as such, never as 0% or 100%.</p>
              <details className="rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): why the ellipse semi-axes are σ₁ and σ₂</summary>
                <p className="mt-2 text-xs leading-5">
                  For a unit input x, ‖Ax‖² = xᵀAᵀAx. Maximizing this Rayleigh quotient over ‖x‖=1 gives σ₁² (attained at x=v₁), and minimizing gives σ₂² (at x=v₂) — so the image of the unit circle is stretched by σ₁ in the v₁ direction and σ₂ in the v₂ direction, an ellipse with those semi-axes. Dropping the σ₂ term therefore errs by exactly the σ₂ component left behind, ‖A − σ₁u₁v₁ᵀ‖_F = σ₂, and Eckart–Young guarantees no rank-1 matrix does better.
                </p>
              </details>
              <p>Signs of (uᵢ, vᵢ) pairs are only determined jointly: flipping both leaves A unchanged, flipping one negates the term. This implementation fixes v signs canonically and derives u from Av/σ so the reconstruction always holds. Repeated singular values (σ₁ = σ₂, e.g. rotations) make individual directions non-unique — any orthonormal basis of the plane works, and the lesson reports the one its eigensolver chose.</p>
              <p>Entries are finite numbers in [−3, 3]. The plotted ellipse is 24 exact evaluations of A on the unit circle. The plot window is fixed at ±3.5, so large stretches leave the window; singular values and reconstructions always show exact values.</p>
            </div>
          </details>
        </section>
      </div>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Sources and next concept</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html" target="_blank" rel="noreferrer">NumPy SVD reference</a> — decomposition conventions and singular values.</li>
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2106.09685" target="_blank" rel="noreferrer">Hu et al. (2022), LoRA: Low-Rank Adaptation of Large Language Models</a> — low-rank updates built on this decomposition idea.</li>
        </ul>
        <p>Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX formulas, energy prediction, step strip, expandable derivation, plot highlighting, figure/Python export) · live computation uses only the current browser page. The 2×2 case shows the whole story; real matrices generalize to A = UΣVᵀ with min(m, n) singular values, and truncating that spectrum is exactly how PCA and low-rank adapters compress.</p>
        <p>
          <Link href="/labs/foundations/matrices" className="underline underline-offset-4 hover:text-foreground">← Matrices and transformations</Link>
          {" · "}
          <Link href="/labs/ml/classical" className="underline underline-offset-4 hover:text-foreground">Next: PCA inside the classical ML lab →</Link>
        </p>
      </footer>
    </div>
  );
}
