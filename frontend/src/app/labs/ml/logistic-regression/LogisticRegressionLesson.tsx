"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { AppNavbar } from "@/components/layout/AppNavbar";
import { HeatmapCanvas } from "@/components/canvas/HeatmapCanvas";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { LocalMlWorkerClient, type LocalComputeResponse, type LocalRuntimeProvenance } from "@confluence/compute-core/local-ml";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { PyodideRunCoordinator } from "@confluence/compute-core/pyodide-run-coordinator";
import type { ReplayRuntimeProvenance } from "@confluence/schemas/worker-contract";
import type { PredictionResponse } from "@confluence/api-core/client";
import manifest from "./lesson-manifest.cjs";
import type { LessonManifest } from "../../neural/lesson-contract.cjs";

type Config = { C: number; noise: number; n_samples: number; resolution: number };
type Run = {
  sequence: number;
  config: Config;
  result: PredictionResponse;
  provenance: LocalRuntimeProvenance;
  replay?: Pick<ReplayRuntimeProvenance, "source_run_id" | "replayed_at">;
};

const lesson = manifest as LessonManifest;
const DEFAULT_CONFIG: Config = { C: 1, noise: 0.8, n_samples: 240, resolution: 60 };

/** Symbol → intuition entries it highlights when clicked (§4.1 math linking). */
const SYMBOL_TARGETS: Record<string, { encoding?: string[]; io?: string[]; anchor?: string }> = {
  "x": { encoding: ["Blue / red points"], io: ["x₁, x₂"] },
  "w, b": { encoding: ["Probability tint"] },
  "σ": { encoding: ["Probability tint"], io: ["P(class 1 | x)"] },
  "C": { anchor: "#model-controls" },
  "ŷ": { encoding: ["0.5 contour"] },
};

function validateWorkerResult(result: LocalComputeResponse, resolution: number): asserts result is PredictionResponse {
  if (!("contour_lines" in result) || !("grid" in result) || !("points" in result)) {
    throw new Error("The local worker did not return a classification probability surface.");
  }
  if (result.algorithm !== "logistic-regression") throw new Error("The local worker returned an unexpected algorithm.");
  if (result.grid.length !== resolution || result.grid.some((row) => row.length !== resolution)) {
    throw new Error("The local worker returned a probability grid with an unexpected shape.");
  }
  if (result.grid.some((row) => row.some((probability) => !Number.isFinite(probability) || probability < 0 || probability > 1))) {
    throw new Error("The local worker returned a non-finite or out-of-range probability.");
  }
  if (result.points.X.length === 0 || result.points.X.length !== result.points.y.length
    || result.points.X.some((point) => point.length !== 2 || point.some((value) => !Number.isFinite(value)))
    || result.points.y.some((label) => label !== 0 && label !== 1)) {
    throw new Error("The local worker returned malformed generated points or labels.");
  }
  const { x_min, x_max, y_min, y_max } = result.grid_bounds;
  if (![x_min, x_max, y_min, y_max].every(Number.isFinite) || x_min >= x_max || y_min >= y_max) {
    throw new Error("The local worker returned invalid feature bounds.");
  }
}

function summarize(run: Run) {
  const values = run.result.grid.flatMap((row) => row);
  const labels = run.result.points.y;
  const classZero = labels.filter((label) => label === 0).length;
  const classOne = labels.filter((label) => label === 1).length;
  const classOneCells = values.filter((probability) => probability >= 0.5).length;
  return {
    classZero,
    classOne,
    minProbability: values.length ? Math.min(...values) : Number.NaN,
    maxProbability: values.length ? Math.max(...values) : Number.NaN,
    classOneGridShare: values.length ? classOneCells / values.length : Number.NaN,
    cellCount: values.length,
  };
}

function fixed(value: number, digits = 4) {
  return Number.isFinite(value) ? value.toFixed(digits) : "unavailable";
}

function downloadBlob(filename: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function LogisticRegressionLesson() {
  const [config, setConfig] = useState<Config>(DEFAULT_CONFIG);
  const [runs, setRuns] = useState<Run[]>([]);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [error, setError] = useState("");
  const clientRef = useRef<LocalMlWorkerClient | null>(null);
  const coordinatorRef = useRef<PyodideRunCoordinator | null>(null);
  const runIdRef = useRef<string | null>(null);
  const generationRef = useRef(0);
  const sequenceRef = useRef(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [activeSymbol, setActiveSymbol] = useState<string | null>(null);
  const equationHtml = useMemo(
    () => (lesson.math.equationTex
      ? katex.renderToString(lesson.math.equationTex, { displayMode: true, throwOnError: false })
      : null),
    [],
  );
  const current = runs.at(-1);
  const summary = current ? summarize(current) : null;
  const previous = runs.length > 1 ? runs.at(-2) : undefined;
  const sameGridDomain = current && previous
    && current.config.noise === previous.config.noise
    && current.config.n_samples === previous.config.n_samples
    && current.config.resolution === previous.config.resolution;
  const meanAbsoluteProbabilityChange = current && previous && sameGridDomain
    ? current.result.grid.flatMap((row, y) => row.map((value, x) => Math.abs(value - previous.result.grid[y][x])))
      .reduce((sum, value) => sum + value, 0) / current.result.grid.flat().length
    : null;

  const cancel = useCallback(() => {
    generationRef.current++;
    const runId = runIdRef.current;
    if (runId !== null && coordinatorRef.current) void coordinatorRef.current.cancel(runId);
    runIdRef.current = null;
    setRunning(false);
    setProgress("Run canceled. No partial probability surface is shown.");
  }, []);

  const runExperiment = useCallback(async (nextConfig: Config) => {
    const generation = ++generationRef.current;
    setConfig(nextConfig);
    setError("");
    setProgress("Starting local computation…");
    setComputeEstimate(null);
    setRunning(true);
    const client = clientRef.current ?? (clientRef.current = new LocalMlWorkerClient());
    const coordinator = coordinatorRef.current ?? (coordinatorRef.current = new PyodideRunCoordinator(client));
    const request = {
      algorithm: "logistic-regression",
      dataset_name: "blobs",
      hyperparameters: { C: nextConfig.C },
      noise: nextConfig.noise,
      n_samples: nextConfig.n_samples,
      resolution: nextConfig.resolution,
    };
    let runId: string | null = null;
    try {
      const coordinatedRun = coordinator.start<PredictionResponse>(
        request,
        (message) => { if (generation === generationRef.current) setProgress(message); },
        "logistic-regression",
        (estimate) => {
          if (generation !== generationRef.current) return;
          setComputeEstimate(estimate);
          setProgress(`The worker will enforce local command bounds; runtime and memory are not measured. ${estimate.explanation}`);
        },
      );
      runId = coordinatedRun.requestId;
      runIdRef.current = runId;
      const output = await coordinatedRun.promise;
      if (generation !== generationRef.current) return;
      validateWorkerResult(output.result as unknown as LocalComputeResponse, nextConfig.resolution);
      const result = output.result;
      const provenance = output.provenance;
      let replay: Run["replay"] = undefined;
      if (output.engineId === "ReplayEngine") {
        if (output.executionMode !== "recorded-replay") {
          throw new Error("The logistic regression replay has an unexpected execution mode.");
        }
        const sourceRunId = output.artifactProvenance.source_run_id;
        const replayedAt = output.artifactProvenance.replayed_at;
        if (typeof sourceRunId !== "string" || typeof replayedAt !== "string") {
          throw new Error("The logistic regression replay omitted its source run provenance.");
        }
        replay = { source_run_id: sourceRunId, replayed_at: replayedAt };
      } else if (output.engineId !== "PyodideEngine" || output.executionMode !== "live-local") {
        throw new Error("The logistic regression route received unexpected local provenance.");
      }
      if (generation !== generationRef.current) return;
      setProgress(replay
        ? `Replayed the exact result from ${replay.source_run_id}; no new model fit or grid evaluation ran.`
        : "Local fit and grid evaluation completed.");
      sequenceRef.current += 1;
      const completedRun: Run = {
        sequence: sequenceRef.current,
        config: nextConfig,
        result,
        provenance,
        ...(replay ? { replay } : {}),
      };
      setRuns((existing) => [...existing.slice(-1), completedRun]);
    } catch (cause) {
      if (generation === generationRef.current && !(cause instanceof DOMException && cause.name === "AbortError")) {
        setError(cause instanceof Error ? cause.message : String(cause));
        setProgress("");
      }
    } finally {
      if (runId !== null && runIdRef.current === runId) runIdRef.current = null;
      if (generation === generationRef.current) setRunning(false);
    }
  }, []);

  const reset = useCallback(() => {
    cancel();
    setConfig(DEFAULT_CONFIG);
    setRuns([]);
    setComputeEstimate(null);
    setError("");
    setProgress("Reset. No result is displayed until you run the local experiment.");
  }, [cancel]);

  useEffect(() => () => {
    generationRef.current++;
    const runId = runIdRef.current;
    if (runId !== null && coordinatorRef.current) void coordinatorRef.current.cancel(runId);
    clientRef.current?.dispose();
  }, []);

  const exportJson = () => {
    if (!current) return;
    downloadBlob("confluence-logistic-regression-run.json", new Blob([JSON.stringify({
      schema_version: 1,
      lesson_id: lesson.id,
      configuration: current.config,
      provenance: current.provenance,
      execution_source: current.replay ? "ReplayEngine" : "PyodideEngine",
      ...(current.replay ? { replayed_from_run_id: current.replay.source_run_id, replayed_at: current.replay.replayed_at } : {}),
      algorithm: current.result.algorithm,
      generated_points: current.result.points,
      probability_grid: current.result.grid,
      contour_lines: current.result.contour_lines,
      grid_bounds: current.result.grid_bounds,
      viz_metadata: current.result.viz_metadata,
    }, null, 2)], { type: "application/json" }));
  };

  const exportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas || !current) return;
    canvas.toBlob((blob) => {
      if (blob) downloadBlob("confluence-logistic-probability-surface.png", blob);
    }, "image/png");
  };

  const exportPython = () => {
    if (!current) return;
    const source = `"""Reproduce a Confluence local logistic probability-grid run.
Generated from the recorded run config. For close numerical parity, use the
same pinned NumPy/scikit-learn versions shown in the run provenance.
"""
# Source runtime: Pyodide ${current.provenance.pyodide_version}, Python ${current.provenance.python_version},
# scikit-learn ${current.provenance.scikit_learn_version}, NumPy ${current.provenance.numpy_version}
# ml-core SHA-256: ${current.provenance.ml_core_sha256}
import json
import numpy as np
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.algorithms.classification import (
    fit_logistic_probability_grid,
    prepare_logistic_visualization_features,
)
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

config = ${JSON.stringify(current.config)}
X, y = make_blobs_dataset(
    n_samples=config["n_samples"], noise=config["noise"], n_classes=2
)
X = prepare_logistic_visualization_features(X)
x_min, x_max, y_min, y_max = compute_grid_bounds(X)
xx, yy = generate_meshgrid((x_min, x_max), (y_min, y_max), config["resolution"])
probability_grid, model = fit_logistic_probability_grid(
    {"C": config["C"]}, X, y, xx, yy
)
print(json.dumps({
    "algorithm": "logistic-regression",
    "seed": ${current.provenance.seed},
    "class_counts": {str(label): int((y == label).sum()) for label in np.unique(y)},
    "grid_bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
    "points": {"X": X.tolist(), "y": y.tolist()},
    "probability_grid": probability_grid.tolist(),
}, allow_nan=False))
`;
    downloadBlob("confluence-logistic-regression-reproduction.py", new Blob([source], { type: "text/x-python" }));
  };

  return (
    <div className="min-h-dvh bg-background text-foreground">
      <AppNavbar />
      <main className="mx-auto w-full max-w-[1440px] px-4 py-5 md:px-7 md:py-8">
        <header className="mb-6 border-b border-border pb-5">
          <p className="text-[11px] font-semibold uppercase tracking-[0.13em] text-muted-foreground">Classical ML / local lab · {lesson.version} · reviewed {lesson.reviewedOn}</p>
          <h1 className="mt-2 text-3xl font-semibold tracking-tight md:text-4xl">{lesson.title}</h1>
          <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">{lesson.context.problem} {lesson.context.whyItMatters}</p>
        </header>

        <section className="grid gap-5 border-b border-border pb-6 lg:grid-cols-3" aria-label="Lesson context and intuition">
          <article>
            <h2 className="text-sm font-semibold">When this model helps</h2>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.context.whenUsed}</p>
            <p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Example:</strong> {lesson.context.example}</p>
          </article>
          <article>
            <h2 className="text-sm font-semibold">From score to probability</h2>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.intuition.story}</p>
            <dl className="mt-2 space-y-1 text-xs">{lesson.intuition.inputs.map((entry) => <div key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.io?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><dt className="inline font-mono font-medium">{entry.label}: </dt><dd className="inline text-muted-foreground">{entry.description}</dd></div>)}{lesson.intuition.outputs.map((entry) => <div key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.io?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><dt className="inline font-mono font-medium">{entry.label}: </dt><dd className="inline text-muted-foreground">{entry.description}</dd></div>)}</dl>
            <ul className="mt-2 space-y-1 text-xs text-muted-foreground">{lesson.intuition.visualEncoding.map((entry) => <li key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.encoding?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><strong className="text-foreground">{entry.label}:</strong> {entry.description ?? entry.meaning}</li>)}</ul>
          </article>
          <article id="lesson-prediction">
            <h2 className="text-sm font-semibold">Predict before running</h2>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.experiment.predictionPrompt}</p>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">{lesson.experiment.presetDescription}</p>
            <button type="button" onClick={() => runExperiment(DEFAULT_CONFIG)} disabled={running} className="mt-3 rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">Run {lesson.experiment.presetLabel}</button>
          </article>
        </section>

        <details className="my-5 border-b border-border pb-5">
          <summary className="cursor-pointer text-sm font-semibold">Steps, math, evidence, and references</summary>
          <div className="mt-4 grid gap-6 lg:grid-cols-2">
            <div>
              <h2 className="text-sm font-semibold">Fit and inspect</h2>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.steps.description}</p>
              <ol className="mt-3 space-y-2">{lesson.steps.items.map((step, index) => <li key={step.title} className="text-xs leading-5"><strong>{index + 1}. {step.title} — </strong><span className="text-muted-foreground">{step.evidence} </span><a className="underline underline-offset-2" href={`#${step.view}`}>Inspect</a></li>)}</ol>
              <h2 className="mt-5 text-sm font-semibold">Math</h2>
              {equationHtml
                ? <div className="mt-2 overflow-x-auto rounded bg-muted/40 px-3 py-2 text-sm" role="math" aria-label={lesson.math.equation} dangerouslySetInnerHTML={{ __html: equationHtml }} />
                : <p className="mt-2 overflow-x-auto rounded bg-muted/40 px-3 py-2 font-mono text-xs leading-6">{lesson.math.equation}</p>}
              <dl className="mt-2 grid gap-1 sm:grid-cols-2">{lesson.math.symbols.map((symbol) => {
                const target = symbol.name ? SYMBOL_TARGETS[symbol.name] : undefined;
                const isActive = activeSymbol === symbol.name;
                const symbolControl = target?.anchor
                  ? <a href={target.anchor} className="font-mono font-medium underline decoration-dotted underline-offset-2">{symbol.name}</a>
                  : target
                    ? <button type="button" aria-pressed={isActive} onClick={() => setActiveSymbol(isActive ? null : (symbol.name ?? null))} className={`font-mono font-medium underline decoration-dotted underline-offset-2 ${isActive ? "text-primary" : ""}`}>{symbol.name}</button>
                    : <span className="font-mono font-medium">{symbol.name}</span>;
                return <div key={symbol.name} className={`text-xs ${isActive ? "rounded bg-primary/10 px-1" : ""}`}><dt className="inline">{symbolControl}: </dt><dd className="inline text-muted-foreground">{symbol.description}</dd></div>;
              })}</dl>
              <p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Numeric example:</strong> {lesson.math.numericExample}</p>
              <details className="mt-2">
                <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable)</summary>
                <p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.math.derivation}</p>
              </details>
            </div>
            <div>
              <h2 className="text-sm font-semibold">Evidence and limitations</h2>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.evidence.observation}</p>
              <p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Limitations:</strong> {lesson.evidence.limitations}</p>
              <p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Provenance:</strong> {lesson.evidence.provenance}</p>
              <h3 className="mt-4 text-sm font-semibold">Professional inspection</h3>
              <p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.inspection.description}</p>
              <p className="mt-2 text-xs leading-5 text-muted-foreground">{lesson.references.methodology}</p>
              <ul className="mt-3 space-y-2 text-xs">{lesson.references.sources.map((source) => <li key={source.url}><a href={source.url} target="_blank" rel="noreferrer" className="underline underline-offset-2">{source.label}</a><span className="ml-1 text-muted-foreground">— {source.description}</span></li>)}</ul>
              <p className="mt-3 text-[11px] text-muted-foreground">{lesson.references.reviewNote}</p>
            </div>
          </div>
        </details>

        <div className="grid gap-6 xl:grid-cols-[300px_minmax(0,1fr)]">
          <aside id="model-controls" className="h-fit border-y border-border py-4 xl:border-y-0 xl:border-r xl:pr-5" aria-label="Local logistic regression controls">
            <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">Fixed local experiment</p>
            <div className="mt-4 space-y-4">
              <label className="block text-sm">Inverse regularization strength C
                <input type="number" min="0.01" max="10000" step="0.1" value={config.C} disabled={running} onChange={(event) => setConfig((currentConfig) => ({ ...currentConfig, C: Number(event.target.value) }))} className="mt-1 block w-full rounded-md border border-border bg-card px-3 py-2 font-mono text-sm" />
                <span className="mt-1 block text-xs leading-5 text-muted-foreground">The worker bounds C to (0, 10,000]. Lower C means stronger L2 regularization.</span>
              </label>
              <label className="block text-sm">Blob noise · cluster standard deviation
                <input type="number" min="0" max="5" step="0.1" value={config.noise} disabled={running} onChange={(event) => setConfig((currentConfig) => ({ ...currentConfig, noise: Number(event.target.value) }))} className="mt-1 block w-full rounded-md border border-border bg-card px-3 py-2 font-mono text-sm" />
              </label>
              <label className="block text-sm">Generated samples
                <input type="number" min="10" max="1000" step="10" value={config.n_samples} disabled={running} onChange={(event) => setConfig((currentConfig) => ({ ...currentConfig, n_samples: Math.round(Number(event.target.value)) }))} className="mt-1 block w-full rounded-md border border-border bg-card px-3 py-2 font-mono text-sm" />
                <span className="mt-1 block text-xs text-muted-foreground">Bounded by the existing local worker: 10–1,000.</span>
              </label>
              <div className="flex flex-wrap gap-2">
                <button type="button" onClick={() => runExperiment(config)} disabled={running || !Number.isFinite(config.C) || config.C <= 0 || config.C > 10000 || !Number.isFinite(config.noise) || config.noise < 0 || config.noise > 5 || !Number.isInteger(config.n_samples) || config.n_samples < 10 || config.n_samples > 1000} className="rounded-md bg-primary px-3 py-2 text-xs font-medium text-primary-foreground disabled:opacity-50">{running ? "Computing…" : "Run configured model"}</button>
                <button type="button" onClick={() => runExperiment({ ...DEFAULT_CONFIG, C: 0.1 })} disabled={running} className="rounded-md border border-border px-3 py-2 text-xs font-medium disabled:opacity-50">Run contrast · C = 0.1</button>
                <button type="button" onClick={cancel} disabled={!running} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-50">Cancel</button>
                <button type="button" onClick={reset} disabled={running && runIdRef.current === null} className="rounded-md border border-border px-3 py-2 text-xs">{lesson.challenge.resetLabel}</button>
              </div>
              <p role="status" aria-live="polite" className="min-h-5 text-xs text-muted-foreground">{progress}</p>
              {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
              {error && <p role="alert" className="rounded border border-destructive/40 p-2 text-xs text-destructive">{error}</p>}
              <p className="text-[11px] leading-5 text-muted-foreground">First run downloads the pinned runtime from jsDelivr. No user data is uploaded. Cancel terminates the synchronous Python worker; an incomplete result is discarded.</p>
            </div>
            <nav className="mt-5 border-t border-border pt-4" aria-label="Lesson views">
              <ul className="space-y-2 text-xs">{lesson.links.map((link) => <li key={link.view}><a href={`#${link.view}`} className="underline underline-offset-2">{link.label}</a><span className="ml-1 text-muted-foreground">— {link.description}</span></li>)}</ul>
            </nav>
          </aside>

          <section className="min-w-0 space-y-5">
            <figure id="probability-surface" aria-labelledby="surface-title" className="rounded-lg border border-border p-3 md:p-5">
              <figcaption>
                <h2 id="surface-title" className="text-base font-semibold">Latest completed fitted probability surface</h2>
                <p className="mt-1 text-xs leading-5 text-muted-foreground">This view appears only after a worker result arrives. No optimizer frames or interpolated model states are shown. The 0.5 contour is a thresholded view of the actual probability grid.</p>
                {running && current && <p role="status" className="mt-2 text-xs font-medium text-amber-700">A new run is still computing. This remains run {current.sequence} at C={current.config.C}; the new request has not returned.</p>}
              </figcaption>
              {current ? <div className="mt-3 overflow-x-auto"><HeatmapCanvas key={current.sequence} inspectable ref={canvasRef} grid={current.result.grid} contourLines={current.result.contour_lines} points={current.result.points} gridBounds={current.result.grid_bounds} width={680} height={500} vizMetadata={current.result.viz_metadata ?? null} ariaLabel="Computed probability surface: background colors show class-one probability and the overlaid points are the generated labels. Read exact summaries and sample coordinates in the evidence section." /></div> : <div className="mt-3 flex min-h-64 items-center justify-center rounded bg-muted/30 text-center text-sm text-muted-foreground">No local run yet. Start the model to compute a surface.</div>}
              {current && <p className="mt-2 text-center text-[11px] text-muted-foreground">Probability heatmap and generated samples · {current.replay ? "replay view" : "run"} {current.sequence} · C={current.config.C} · seed {current.provenance.seed}{current.replay ? ` · exact replay from ${current.replay.source_run_id}; no new computation` : " · computed locally"}</p>}
            </figure>

            <section id="result-evidence" aria-labelledby="evidence-title" className="rounded-lg border border-border p-3 md:p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div><h2 id="evidence-title" className="text-base font-semibold">Measured run evidence</h2><p className="mt-1 text-xs text-muted-foreground">Computed from the current worker response; no held-out performance is supplied by this preview.</p></div>
                {current && <div className="flex flex-wrap gap-2"><button type="button" onClick={exportPng} className="rounded border border-border px-2.5 py-1.5 text-xs">Export figure</button><button type="button" onClick={exportJson} className="rounded border border-border px-2.5 py-1.5 text-xs">Export run JSON</button><button type="button" onClick={exportPython} className="rounded border border-border px-2.5 py-1.5 text-xs">Export Python</button></div>}
              </div>
              {current && summary ? <>
                <dl className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="rounded bg-muted/30 p-3"><dt className="text-xs text-muted-foreground">Generated labels</dt><dd className="mt-1 font-mono text-sm">class 0: {summary.classZero} · class 1: {summary.classOne}</dd></div>
                  <div className="rounded bg-muted/30 p-3"><dt className="text-xs text-muted-foreground">Grid probability range</dt><dd className="mt-1 font-mono text-sm">{fixed(summary.minProbability)} – {fixed(summary.maxProbability)}</dd></div>
                  <div className="rounded bg-muted/30 p-3"><dt className="text-xs text-muted-foreground">Cells with p ≥ 0.5</dt><dd className="mt-1 font-mono text-sm">{fixed(summary.classOneGridShare * 100, 2)}% · {summary.cellCount} cells</dd></div>
                  <div className="rounded bg-muted/30 p-3"><dt className="text-xs text-muted-foreground">Change from previous run</dt><dd className="mt-1 font-mono text-sm">{meanAbsoluteProbabilityChange === null ? "not comparable" : fixed(meanAbsoluteProbabilityChange)}</dd><dd className="text-[10px] text-muted-foreground">Mean absolute probability change per grid cell when domains match.</dd></div>
                </dl>
                <div className="mt-4 overflow-x-auto">
                  <table className="w-full min-w-[420px] border-collapse text-left text-xs">
                    <caption className="mb-2 text-left font-medium">First eight actual generated training points returned by the worker</caption>
                    <thead><tr className="border-b border-border text-muted-foreground"><th className="py-2 pr-3">Index</th><th className="py-2 pr-3">Feature 1</th><th className="py-2 pr-3">Feature 2</th><th className="py-2">Target class</th></tr></thead>
                    <tbody>{current.result.points.X.slice(0, 8).map((point, index) => <tr key={index} className="border-b border-border/60"><td className="py-1.5 pr-3 font-mono">{index}</td><td className="py-1.5 pr-3 font-mono">{fixed(point[0], 5)}</td><td className="py-1.5 pr-3 font-mono">{fixed(point[1], 5)}</td><td className="py-1.5 font-mono">{current.result.points.y[index]}</td></tr>)}</tbody>
                  </table>
                </div>
                <details className="mt-4 rounded border border-border p-3">
                  <summary className="cursor-pointer text-xs font-semibold">Runtime and reproducibility provenance</summary>
                  <dl className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-3">
                    {Object.entries(current.provenance).map(([key, value]) => <div key={key}><dt className="text-muted-foreground">{key}</dt><dd className="break-all font-mono">{value}</dd></div>)}
                    <div><dt className="text-muted-foreground">Configuration</dt><dd className="break-all font-mono">{JSON.stringify(current.config)}</dd></div>
                  </dl>
                </details>
              </> : <p className="mt-4 rounded bg-muted/30 p-3 text-xs text-muted-foreground">After a completed local run, this area will show actual class counts, probability-grid summaries, sample values, and runtime provenance. No canned metric is substituted.</p>}
              {previous && <p className="mt-3 text-xs text-muted-foreground">Previous run retained for comparison: C={previous.config.C}, noise={previous.config.noise}, n={previous.config.n_samples}, seed={previous.provenance.seed}. {sameGridDomain ? "Its grid has the same domain and resolution as the current run." : "Its generated-data or grid configuration differs, so a cellwise difference is not shown."}</p>}
            </section>
          </section>
        </div>

        <section className="mt-6 border-t border-border pt-5" aria-labelledby="challenge-title">
          <h2 id="challenge-title" className="text-sm font-semibold">{lesson.challenge.contrastingPresetLabel}</h2>
          <p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.challenge.prompt}</p>
          <p className="mt-1 text-xs text-muted-foreground">{lesson.challenge.contrastingPresetDescription}</p>
          <button type="button" onClick={() => runExperiment({ ...DEFAULT_CONFIG, C: 0.1 })} disabled={running} className="mt-3 rounded-md border border-border px-3 py-2 text-xs font-medium disabled:opacity-50">Run the measured contrast</button>
        </section>

        {lesson.nextConcept && (
          <nav className="mt-6 border-t border-border pt-5" aria-label="Next concept">
            <h2 className="text-sm font-semibold">Next concept</h2>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">
              <a href={lesson.nextConcept.href} className="font-medium text-foreground underline underline-offset-2">{lesson.nextConcept.label}</a>
              {" — "}{lesson.nextConcept.description}
            </p>
          </nav>
        )}
      </main>
    </div>
  );
}
