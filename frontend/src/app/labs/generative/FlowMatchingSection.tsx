"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import {
  FLOW_LIMITS,
  FLOW_METHODS,
  FLOW_TARGETS,
  type FlowMatchingOptions,
  type FlowMatchingResult,
} from "@confluence/generative-core/flow-core";

const INTERP_TEX = "x_t=(1-t)x_0+t\\,x_1";
const VEL_TEX = "v(x,t)=\\mathbb{E}[x_1-x_0\\mid x_t=x]";
const POST_TEX = "p(k\\mid x_t)\\propto w_k\\,\\mathcal{N}(x_t;\\,t\\mu_k,\\,s^2I),\\qquad s^2=(1-t)^2+t^2\\sigma^2";

const WIDTH = 440;
const HEIGHT = 360;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const EXTENT = 3.5;
const SCALE = CENTER_X / EXTENT;
const toX = (value: number) => CENTER_X + value * SCALE;
const toY = (value: number) => CENTER_Y - value * SCALE;
const DISPLAY_PATHS = 64;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPoint(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2 && value.every(isFiniteNumber);
}

function summarize(points: Array<[number, number]>) {
  const count = points.length;
  const mean: [number, number] = [0, 1].map((dim) => points.reduce((sum, point) => sum + point[dim], 0) / count) as [number, number];
  const stdDev: [number, number] = [0, 1].map((dim) => Math.sqrt(
    points.reduce((sum, point) => sum + (point[dim] - mean[dim]) ** 2, 0) / count,
  )) as [number, number];
  return { count, mean, stdDev };
}

function isFlowResult(value: unknown, submitted: FlowMatchingOptions): value is FlowMatchingResult {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const result = value as Record<string, unknown>;
  const config = result.config as Record<string, unknown> | undefined;
  if (!config || typeof config !== "object") return false;
  if (config.targetId !== submitted.targetId || config.particleCount !== submitted.particleCount
    || config.steps !== submitted.steps || config.method !== submitted.method || config.seed !== submitted.seed) return false;
  if (!Array.isArray(result.starts) || result.starts.length !== submitted.particleCount || !result.starts.every(isPoint)) return false;
  if (!Array.isArray(result.finalPoints) || result.finalPoints.length !== submitted.particleCount || !result.finalPoints.every(isPoint)) return false;
  if (!Array.isArray(result.trajectories)
    || result.trajectories.length !== Math.min(DISPLAY_PATHS, submitted.particleCount)
    || !result.trajectories.every((path) => Array.isArray(path) && path.length === submitted.steps + 1 && path.every(isPoint))) return false;
  const typed = result as unknown as FlowMatchingResult;
  const recomputed = summarize(typed.finalPoints);
  const close = (actual: number, expected: number) => Math.abs(actual - expected) <= 1e-9 * Math.max(1, Math.abs(expected));
  if (!close(typed.finalSummary.mean[0], recomputed.mean[0]) || !close(typed.finalSummary.mean[1], recomputed.mean[1])
    || !close(typed.finalSummary.stdDev[0], recomputed.stdDev[0]) || !close(typed.finalSummary.stdDev[1], recomputed.stdDev[1])) return false;
  const theoreticalMean: [number, number] = [0, 1].map((dim) => typed.target.means.reduce(
    (sum, component, index) => sum + typed.target.weights[index] * component[dim], 0,
  )) as [number, number];
  if (!close(typed.targetSummary.mean[0], theoreticalMean[0]) || !close(typed.targetSummary.mean[1], theoreticalMean[1])) return false;
  return true;
}

function FlowPlot({
  result,
  stepIndex,
  showField,
}: {
  result: FlowMatchingResult;
  stepIndex: number;
  showField: boolean;
}) {
  const [activeGroup, setActiveGroup] = useState<"particles" | "trajectories" | "targets" | "field" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(WIDTH));
    clone.setAttribute("height", String(HEIGHT));
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "flow-matching-plot.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const ticks = [-3, -2, -1, 1, 2, 3];
  const atStep = result.trajectories.map((path) => path[Math.min(stepIndex, path.length - 1)]);

  return (
    <figure className="min-w-0" aria-labelledby="flow-plot-caption">
      <div className="overflow-hidden rounded-lg border border-border bg-background">
        <svg ref={svgRef} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-auto w-full" role="img" aria-labelledby="flow-plot-title flow-plot-description">
          <title id="flow-plot-title">Particles transported by the flow-matching velocity field</title>
          <desc id="flow-plot-description">
            Grey curves are the first {result.trajectories.length} particle trajectories up to the selected step. Blue dots are those particles now. Faint arrows show the analytic velocity field at t = 0.5, scaled for visibility; the window is fixed at ±3.5 so fast points may leave it.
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
          {result.target.means.map((mean, index) => (
            <g key={index} opacity={activeGroup === null || activeGroup === "targets" ? 1 : 0.12}>
              <circle cx={toX(mean[0])} cy={toY(mean[1])} r={result.target.sigma * SCALE} fill="none" stroke="var(--data-green)" strokeWidth="1.5" strokeDasharray="4 3" />
              <circle cx={toX(mean[0])} cy={toY(mean[1])} r="3" fill="var(--data-green)" />
            </g>
          ))}
          {showField && result.fieldGrid.map(({ point, velocity }, index) => {
            const length = Math.hypot(...velocity);
            if (length <= 1e-9) return null;
            const scale = 0.35;
            return (
              <line
                key={index}
                x1={toX(point[0])}
                y1={toY(point[1])}
                x2={toX(point[0] + velocity[0] * scale)}
                y2={toY(point[1] + velocity[1] * scale)}
                stroke="var(--muted-2)"
                strokeWidth="1.2"
                opacity={activeGroup === null || activeGroup === "field" ? 0.55 : 0.08}
              />
            );
          })}
          {result.trajectories.map((path, index) => (
            <polyline
              key={index}
              points={path.slice(0, stepIndex + 1).map((point) => `${toX(point[0]).toFixed(2)},${toY(point[1]).toFixed(2)}`).join(" ")}
              fill="none"
              stroke="var(--border-strong)"
              strokeWidth="1"
              opacity={activeGroup === null || activeGroup === "trajectories" ? 0.45 : 0.08}
            />
          ))}
          {atStep.map((point, index) => (
            <circle key={index} cx={toX(point[0])} cy={toY(point[1])} r="3" fill="var(--data-blue)" opacity={activeGroup === null || activeGroup === "particles" ? 1 : 0.15} />
          ))}
        </svg>
      </div>
      <figcaption id="flow-plot-caption" className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeGroup === "particles"} onClick={() => setActiveGroup((current) => (current === "particles" ? null : "particles"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "particles" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />particles at selected step (first {result.trajectories.length} shown)</button>
        <button type="button" aria-pressed={activeGroup === "trajectories"} onClick={() => setActiveGroup((current) => (current === "trajectories" ? null : "trajectories"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "trajectories" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t border-slate-500" />trajectories</button>
        <button type="button" aria-pressed={activeGroup === "targets"} onClick={() => setActiveGroup((current) => (current === "targets" ? null : "targets"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "targets" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-2 w-2 rounded-full border border-green-700" />target components (σ = {result.target.sigma})</button>
        <button type="button" aria-pressed={activeGroup === "field"} onClick={() => setActiveGroup((current) => (current === "field" ? null : "field"))} className={`inline-flex items-center rounded px-1 ${activeGroup === "field" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t border-slate-400" />velocity field at t = 0.5 (×0.35)</button>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
      </figcaption>
    </figure>
  );
}

export function FlowMatchingSection() {
  const [targetId, setTargetId] = useState("two-blobs");
  const [particleCount, setParticleCount] = useState(256);
  const [steps, setSteps] = useState(24);
  const [method, setMethod] = useState<"euler" | "midpoint">("midpoint");
  const [seed, setSeed] = useState(42);
  const [stepIndex, setStepIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [showField, setShowField] = useState(true);
  const [challengeChecked, setChallengeChecked] = useState(false);
  const [prediction, setPrediction] = useState<"tight" | "mid" | "loose" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [computedResult, setComputedResult] = useState<FlowMatchingResult | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{ runId: string; completedAt: string; source: string } | null>(null);
  const [computeError, setComputeError] = useState("");
  const [isComputing, setIsComputing] = useState(true);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
    "flow-matching": () => new Worker(new URL("./flow.worker.ts", import.meta.url), { type: "module", name: "confluence-flow-matching" }),
  });

  const submitted: FlowMatchingOptions = { targetId, particleCount, steps, method, seed };
  const result = computedResult
    && computedResult.config.targetId === targetId
    && computedResult.config.particleCount === particleCount
    && computedResult.config.steps === steps
    && computedResult.config.method === method
    && computedResult.config.seed === seed
    ? computedResult
    : null;

  const submittedKey = JSON.stringify(submitted);
  useEffect(() => {
    let runId: string | null = null;
    let disposed = false;
    setComputedResult(null);
    setComputeEstimate(null);
    setRunMeta(null);
    setComputeError("");
    setIsComputing(true);
    setStepIndex(0);
    setIsPlaying(false);
    setChallengeChecked(false);
    setPredictionChecked(false);
    const request: FlowMatchingOptions = JSON.parse(submittedKey) as FlowMatchingOptions;
    const timer = window.setTimeout(() => {
      if (disposed) return;
      const runner = coordinatorRef.current!;
      const started = runner.start<FlowMatchingResult>("flow-matching", { options: request }, () => undefined, (estimate) => {
        if (!disposed) setComputeEstimate(estimate);
      });
      runId = started.runId;
      void started.promise.then(({ result: returned, provenance, completedAt }) => {
        if (disposed) return;
        if (provenance.algorithm !== "flow-matching" || provenance.seed !== request.seed || !isFlowResult(returned, request)) {
          throw new Error("The local flow-matching worker returned a result that does not match these controls.");
        }
        setComputedResult(returned);
        setRunMeta({ runId: started.runId, completedAt, source: provenance.engine });
        setIsComputing(false);
      }).catch((error: unknown) => {
        if (disposed || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local flow-matching calculation failed.");
        setIsComputing(false);
      });
    }, 80);
    return () => {
      disposed = true;
      window.clearTimeout(timer);
      if (runId) void coordinatorRef.current?.cancel(runId);
    };
  }, [submittedKey]);

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(query.matches);
    const listener = (event: MediaQueryListEvent) => setReducedMotion(event.matches);
    query.addEventListener("change", listener);
    return () => query.removeEventListener("change", listener);
  }, []);

  useEffect(() => {
    if (!isPlaying || reducedMotion || !result) return;
    const timer = window.setInterval(() => {
      setStepIndex((current) => {
        if (current >= steps) {
          setIsPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 140);
    return () => window.clearInterval(timer);
  }, [isPlaying, reducedMotion, result, steps]);

  const meanError = result ? Math.hypot(
    result.finalSummary.mean[0] - result.targetSummary.mean[0],
    result.finalSummary.mean[1] - result.targetSummary.mean[1],
  ) : null;
  const stdError = result ? Math.hypot(
    result.finalSummary.stdDev[0] - result.targetSummary.stdDev[0],
    result.finalSummary.stdDev[1] - result.targetSummary.stdDev[1],
  ) : null;
  const challengePassed = Boolean(result && method === "midpoint" && steps <= 12 && stdError !== null && stdError <= 0.12);

  const equationHtml = useMemo(() => ({
    interp: katex.renderToString(INTERP_TEX, { throwOnError: false }),
    vel: katex.renderToString(VEL_TEX, { throwOnError: false }),
    post: katex.renderToString(POST_TEX, { throwOnError: false }),
  }), []);
  const actualStdBand: "tight" | "mid" | "loose" | null = stdError === null ? null
    : stdError <= 0.12 ? "tight" : stdError <= 0.3 ? "mid" : "loose";
  const exportPython = () => {
    if (!result) return;
    const probe = result.trajectories[0]?.[Math.min(stepIndex, steps)] ?? [0, 0];
    const lines = [
      "# Recompute summary errors and the posterior velocity at the probe particle in plain Python.",
      "import math",
      `means = [${result.target.means.map((m) => `[${m.map((v) => v.toFixed(4)).join(", ")}]`).join(", ")}]`,
      `weights = [${result.target.weights.map((v) => v.toFixed(4)).join(", ")}]`,
      `sigma = ${result.target.sigma}`,
      `t = ${stepIndex} / ${steps}`,
      `x = [${probe.map((v) => v.toFixed(6)).join(", ")}]`,
      "s2 = (1 - t) ** 2 + t ** 2 * sigma ** 2",
      "g = (t * sigma ** 2 - (1 - t)) / s2",
      "post = []",
      "for w, mu in zip(weights, means):",
      "    d2 = sum((a - t * b) ** 2 for a, b in zip(x, mu))",
      "    post.append(w * math.exp(-d2 / (2 * s2)))",
      "total = sum(post); post = [p / total for p in post]",
      "vel = [sum(post[k] * (means[k][d] + g * (x[d] - t * means[k][d])) for k in range(len(means))) for d in range(2)]",
      `print(f"posterior velocity at probe (t={stepIndex}/{steps}) recomputed=({vel[0]:.4f}, {vel[1]:.4f})")`,
      `final_mean = [${result.finalSummary.mean.map((v) => v.toFixed(4)).join(", ")}]`,
      `target_mean = [${result.targetSummary.mean.map((v) => v.toFixed(4)).join(", ")}]`,
      `print(f"mean error recomputed={math.hypot(final_mean[0] - target_mean[0], final_mean[1] - target_mean[1]):.4f} lesson computed: {meanError?.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "flow-matching-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportEvidence = () => {
    if (!result || !runMeta) return;
    const payload = {
      kind: "confluence-flow-matching-evidence",
      version: 1,
      config: result.config,
      target: result.target,
      sourceSummary: result.sourceSummary,
      finalSummary: result.finalSummary,
      targetSummary: result.targetSummary,
      meanError,
      stdError,
      provenance: { engine: runMeta.source, runId: runMeta.runId, completedAt: runMeta.completedAt },
      note: "Summaries use all particles; the plot shows the first 64 trajectories. The velocity field is analytic for this declared Gaussian-mixture target, not a trained network.",
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "flow-matching-evidence.json";
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section id="flow-matching" aria-labelledby="flow-heading" className="mt-6 rounded-lg border border-border bg-card p-5">
      <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Generative models · flow matching</p>
      <h2 id="flow-heading" className="mt-2 text-xl font-semibold">Flow matching: transport particles along a learned-style velocity field</h2>
      <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">
        Flow matching draws a straight bridge between noise and data: each particle travels along <span role="math" aria-label="linear interpolant" dangerouslySetInnerHTML={{ __html: equationHtml.interp }} />, and the model learns the average velocity along that bridge. Here the bridge target is a declared Gaussian mixture, so the exact average velocity <span role="math" aria-label="average velocity" dangerouslySetInnerHTML={{ __html: equationHtml.vel }} /> is computable in closed form — no network is trained, and the plot never pretends otherwise.
      </p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="flow-predict-title">
        <h3 id="flow-predict-title" className="text-sm font-semibold">Predict before you integrate</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current target, particles, steps, integrator, and seed, predict the spread-error band (final σ vs theoretical σ): at most 0.12, 0.12–0.3, or above 0.3. The check grades against the measured spread error in the evidence panel. Changing any control starts a fresh run and resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Spread error prediction">
          {([["tight", "spread error ≤ 0.12"], ["mid", "0.12–0.3"], ["loose", "> 0.3"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result || stdError === null} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && stdError !== null && actualStdBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualStdBand
            ? `Correct: measured spread error is ${stdError.toFixed(4)} with ${method} at ${steps} steps.`
            : `Not this time: measured spread error is ${stdError.toFixed(4)} with ${method} at ${steps} steps. Try the computed challenge below — midpoint RK2 often holds accuracy at far fewer steps.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Draw the bridge</strong> — straight interpolant from noise x₀ to mixture data x₁.</li>
          <li><strong className="text-foreground">2. Integrate the field</strong> — Euler or midpoint RK2 on the exact posterior velocity.</li>
          <li><strong className="text-foreground">3. Compare summaries</strong> — final vs theoretical mean/spread over all particles.</li>
        </ol>
      </div>

      <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="text-sm">
          <span className="flex justify-between text-muted-foreground"><span>Target</span></span>
          <select aria-label="Flow target" value={targetId} onChange={(event) => setTargetId(event.target.value)} className="mt-2 w-full rounded border border-border bg-background px-2 py-2">
            {Object.entries(FLOW_TARGETS).map(([id, target]) => (
              <option key={id} value={id}>{target.label}</option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="flex justify-between text-muted-foreground"><span>Particles</span><output>{particleCount}</output></span>
          <input aria-label="Particle count" type="range" min={FLOW_LIMITS.minParticles} max={FLOW_LIMITS.maxParticles} step={32} value={particleCount} onChange={(event) => setParticleCount(Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between text-muted-foreground"><span>Integration steps</span><output>{steps}</output></span>
          <input aria-label="Integration steps" type="range" min={FLOW_LIMITS.minSteps} max={FLOW_LIMITS.maxSteps} step={1} value={steps} onChange={(event) => setSteps(Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between text-muted-foreground"><span>Seed</span><output>{seed}</output></span>
          <input aria-label="Random seed" type="range" min={FLOW_LIMITS.minSeed} max={FLOW_LIMITS.maxSeed} step={1} value={seed} onChange={(event) => setSeed(Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
        </label>
      </div>

      <fieldset className="mt-4">
        <legend className="text-sm font-medium">Integrator</legend>
        <div className="mt-2 flex flex-wrap gap-2">
          {FLOW_METHODS.map((candidate) => (
            <button
              key={candidate}
              type="button"
              aria-pressed={method === candidate}
              onClick={() => setMethod(candidate)}
              className={`rounded-lg border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${method === candidate ? "border-primary bg-secondary font-semibold" : "border-border hover:bg-secondary"}`}
            >
              {candidate === "euler" ? "Euler (1 evaluation/step)" : "Midpoint RK2 (2 evaluations/step)"}
            </button>
          ))}
          <label className="ml-auto flex items-center gap-2 text-sm text-muted-foreground">
            <input type="checkbox" checked={showField} onChange={(event) => setShowField(event.target.checked)} />
            Show velocity field (t = 0.5)
          </label>
        </div>
      </fieldset>
      {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}

      <div className="mt-5 grid gap-5 lg:grid-cols-[minmax(0,1.05fr)_minmax(240px,0.95fr)] lg:items-start">
        <div>
          {result ? <FlowPlot result={result} stepIndex={stepIndex} showField={showField} /> : (
            <p role={computeError ? "alert" : "status"} className="rounded-lg border border-border bg-background p-4 text-sm text-muted-foreground">
              {isComputing ? "Integrating particles in a local browser worker…" : computeError || "Waiting for a local result."}
            </p>
          )}
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={!result || reducedMotion}
              onClick={() => {
                if (!result) return;
                if (stepIndex >= steps) setStepIndex(0);
                setIsPlaying((current) => !current);
              }}
              aria-pressed={isPlaying}
              className="rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50"
            >
              {reducedMotion ? "Playback off (reduced motion)" : isPlaying ? "Pause" : stepIndex >= steps ? "Replay transport" : "Play transport"}
            </button>
            <label className="min-w-[180px] flex-1 text-sm">
              <span className="flex justify-between text-muted-foreground"><span>Transport step</span><span className="font-mono">t = {stepIndex} / {steps}</span></span>
              <input
                aria-label="Transport step"
                type="range"
                min={0}
                max={steps}
                step={1}
                value={stepIndex}
                disabled={!result}
                onChange={(event) => { setIsPlaying(false); setStepIndex(Number(event.target.value)); }}
                className="mt-1 w-full accent-blue-600"
              />
            </label>
            {reducedMotion && <span className="text-xs text-muted-foreground">Reduced motion is active; scrub the step slider instead of autoplay.</span>}
          </div>
        </div>

        <div>
          <h3 className="text-base font-semibold">Computed evidence</h3>
          <p className="mt-1 text-sm text-muted-foreground">Live local computation · summaries use all {particleCount} particles; sampling noise is expected.</p>
          {result && runMeta && <p className="mt-1 break-all text-xs text-muted-foreground">{runMeta.source} · run {runMeta.runId} · completed {runMeta.completedAt}</p>}
          {result && meanError !== null && stdError !== null ? (
            <>
              <dl className="mt-3 grid gap-2">
                <div className="rounded-lg border border-border bg-background p-3">
                  <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean error |final − target|</dt>
                  <dd className="mt-1 font-mono text-lg tabular-nums">{meanError.toFixed(4)}</dd>
                  <p className="mt-1 text-xs leading-5 text-muted-foreground">Final mean ({result.finalSummary.mean.map((v) => v.toFixed(3)).join(", ")}) vs theoretical target mean ({result.targetSummary.mean.map((v) => v.toFixed(3)).join(", ")}).</p>
                </div>
                <div className="rounded-lg border border-border bg-background p-3">
                  <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Spread error |final σ − target σ|</dt>
                  <dd className="mt-1 font-mono text-lg tabular-nums">{stdError.toFixed(4)}</dd>
                  <p className="mt-1 text-xs leading-5 text-muted-foreground">Final std ({result.finalSummary.stdDev.map((v) => v.toFixed(3)).join(", ")}) vs theoretical ({result.targetSummary.stdDev.map((v) => v.toFixed(3)).join(", ")}). Coarse Euler steps inflate this error; midpoint RK2 spends two field evaluations per step to reduce it.</p>
                </div>
              </dl>
              <div className="mt-4 overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[380px] text-left text-sm">
                  <caption className="sr-only">Source, final and theoretical target summaries for this run</caption>
                  <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Distribution</th><th className="px-3 py-2">Mean (x₁, x₂)</th><th className="px-3 py-2">Std (x₁, x₂)</th></tr></thead>
                  <tbody className="divide-y divide-border">
                    <tr><th scope="row" className="px-3 py-2 font-medium">Source x₀</th><td className="px-3 py-2 font-mono">({result.sourceSummary.mean.map((v) => v.toFixed(3)).join(", ")})</td><td className="px-3 py-2 font-mono">({result.sourceSummary.stdDev.map((v) => v.toFixed(3)).join(", ")})</td></tr>
                    <tr><th scope="row" className="px-3 py-2 font-medium">Final (computed)</th><td className="px-3 py-2 font-mono">({result.finalSummary.mean.map((v) => v.toFixed(3)).join(", ")})</td><td className="px-3 py-2 font-mono">({result.finalSummary.stdDev.map((v) => v.toFixed(3)).join(", ")})</td></tr>
                    <tr><th scope="row" className="px-3 py-2 font-medium">Target (theoretical)</th><td className="px-3 py-2 font-mono">({result.targetSummary.mean.map((v) => v.toFixed(3)).join(", ")})</td><td className="px-3 py-2 font-mono">({result.targetSummary.stdDev.map((v) => v.toFixed(3)).join(", ")})</td></tr>
                  </tbody>
                </table>
              </div>
              <button type="button" onClick={exportEvidence} className="mt-4 rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
                Download JSON evidence
              </button>{" "}
              <button type="button" onClick={exportPython} className="mt-4 rounded-lg border border-border px-3 py-2 text-sm hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
                Export Python
              </button>
            </>
          ) : <p className="mt-3 text-sm text-muted-foreground">{isComputing ? "Computing…" : computeError || "Waiting for a local result."}</p>}

          <section className="mt-5 rounded-lg border border-border bg-background p-4" aria-labelledby="flow-challenge-title">
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
            <h3 id="flow-challenge-title" className="mt-1 font-semibold">Same accuracy with far fewer steps?</h3>
            <p className="mt-1 text-sm leading-6 text-muted-foreground">Set steps to 8 or fewer with Euler and note the spread error. Then switch to Midpoint at the same step count — the check passes when the measured spread error is at most 0.12, showing that a better integrator can beat a bigger step budget.</p>
            <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check current settings</button>
            {challengeChecked && result && stdError !== null && (
              <p role="status" className="mt-3 text-sm">
                {challengePassed
                  ? `Solved: ${method} with ${steps} steps gives spread error ${stdError.toFixed(4)} (≤ 0.12) at seed ${seed}.`
                  : `Not yet: method=${method}, steps=${steps}, spread error=${stdError.toFixed(4)}. Try Midpoint with 8 steps at the default seed, then check again.`}
              </p>
            )}
          </section>
        </div>
      </div>

      <details className="mt-5 rounded-lg border border-border bg-background p-4">
        <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Open formulas, assumptions and limitations</summary>
        <div className="mt-3 space-y-3 text-sm leading-6 text-muted-foreground">
          <p>Interpolant: <span role="math" aria-label="linear interpolant" dangerouslySetInnerHTML={{ __html: equationHtml.interp }} /> with <span className="font-mono text-foreground">x₀ ~ N(0, I)</span>. The conditional velocity along a bridge is <span className="font-mono text-foreground">u = x₁ − x₀</span>; flow matching trains a model to regress <span role="math" aria-label="average velocity" dangerouslySetInnerHTML={{ __html: equationHtml.vel }} />. Because each target component is Gaussian, that expectation is exact here: with component variance multiplier <span className="font-mono text-foreground">s² = (1−t)² + t²σ²</span> and gain <span className="font-mono text-foreground">g = (tσ² − (1−t))/s²</span>, component k contributes <span className="font-mono text-foreground">μ<sub>k</sub> + g·(x − t·μ<sub>k</sub>)</span>, weighted by the posterior <span role="math" aria-label="component posterior" dangerouslySetInnerHTML={{ __html: equationHtml.post }} />.</p>
          <p>Integration is explicit Euler or midpoint RK2 on that field. This section does not train a neural velocity network, condition on text, or generate images; it isolates the transport mathematics that learned flow models approximate. Unlike diffusion, there is no forward noising Markov chain and no score function — particles follow an ordinary differential equation.</p>
          <p>Seeded Box–Muller normals use the same deterministic generator as the diffusion lab above. Changing any control starts a fresh worker run; scrubbing the step slider only replays stored trajectories and never recomputes or invents intermediate states. The plot window is fixed at ±3.5.</p>
        </div>
      </details>

      <details className="mt-3 rounded-lg border border-border bg-background p-4">
        <summary className="cursor-pointer font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">Derivation (expandable): exact velocity by Gaussian conditioning, and integrator error orders</summary>
        <div className="mt-3 space-y-3 text-sm leading-6 text-muted-foreground">
          <p>Condition on component k: x₁|k is Gaussian with mean μ<sub>k</sub> and variance σ²I, and x₀ is standard normal independent of it. The interpolant x<sub>t</sub>=(1−t)x₀+t·x₁ is then jointly Gaussian with x₁, so E[x₁|x<sub>t</sub>=x,k] is the Gaussian conditioning formula — affine in x with gain g=(tσ²−(1−t))/s² and offset μ<sub>k</sub>+(−t·g)μ<sub>k</sub>, exactly the per-component contribution above (since E[x₁−x₀|x<sub>t</sub>,k] = E[x₁|x<sub>t</sub>,k]·(1/(1−t))−… reduces to μ<sub>k</sub>+g(x−tμ<sub>k</sub>) after combining with the x₀ term). Mixing over k with posterior responsibilities p(k|x<sub>t</sub>) gives the exact average velocity — no network approximation anywhere in this section.</p>
          <p>Integrating that ODE field with explicit Euler has local error O(h²) and global error O(h); midpoint RK2 (evaluate at the midpoint, step with that slope) has local O(h³) and global O(h²). That order gap is measurable here: at equal step counts the midpoint spread error is typically several times smaller, which is exactly what the computed challenge checks (≤0.12 with midpoint at ≤12 steps). Scrubbing the step slider only replays stored trajectories — intermediate states are never recomputed or interpolated by the UI.</p>
        </div>
      </details>

      <footer className="mt-5 border-t border-border pt-4 text-xs leading-5 text-muted-foreground">
        <h3 className="font-semibold text-foreground">Sources</h3>
        <ul className="mt-1 list-disc space-y-1 pl-5">
          <li><a className="underline underline-offset-4" href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noreferrer">Lipman et al. (2023), Flow Matching for Generative Modeling</a> — conditional flow matching objective.</li>
          <li><a className="underline underline-offset-4" href="https://arxiv.org/abs/2209.03003" target="_blank" rel="noreferrer">Liu, Gong &amp; Liu (2023), Flow Straight and Fast</a> — straight interpolant paths.</li>
        </ul>
        <p className="mt-2">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the flow-matching subsection: KaTeX interpolant/velocity/posterior formulas, spread-error-band prediction, step strip, expandable conditioning/integrator derivation, plot group highlighting, SVG + Python exports) · deterministic simulation badge applies: states are computed by integrating the declared analytic field, not sampled from a trained model. Next in this lab: VAE/GAN sections below (follow-up audits).</p>
      </footer>
    </section>
  );
}
