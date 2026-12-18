"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { LabModeSwitcher, type LabViewMode } from "@/components/labs/LabModeSwitcher";
import type { JavaScriptRuntimeProvenance } from "@confluence/schemas/worker-contract";
import { FlowMatchingSection } from "./FlowMatchingSection";
import { GanSection, VaeSection } from "./VaeGanSections";
import { GuidanceSection } from "./GuidanceSection";
import { SamplerSection } from "./SamplerSection";
import { ImageDiffusionSection } from "./ImageDiffusionSection";
import { PretrainedReplaySection } from "./PretrainedReplaySection";
import {
  DEFAULT_MIXTURE,
  posteriorComponentProbabilities,
  posteriorMean,
  summarize,
  theoreticalMarginal,
  type DiffusionResult,
} from "@confluence/generative-core/diffusion-core";
import {
  assessSignalRetentionChallenge,
  createDiffusionRunArtifact,
  DEFAULT_DIFFUSION_PRESET,
  SIGNAL_PRESERVATION_PRESET,
  type DiffusionPreset,
} from "@confluence/generative-core/diffusion-ui";

const FORWARD_TEX = "x_t=\\sqrt{\\alpha_t}\\,x_{t-1}+\\sqrt{\\beta_t}\\,\\varepsilon,\\qquad \\varepsilon\\sim\\mathcal{N}(0,1)";
const MARGINAL_TEX = "x_t=\\sqrt{\\bar{\\alpha}_t}\\,x_0+\\sqrt{1-\\bar{\\alpha}_t}\\,\\varepsilon";
const POSTERIOR_TEX = "p(k\\mid x_t)\\propto w_k\\,\\mathcal{N}\\!\\left(x_t;\\sqrt{\\bar{\\alpha}_t}\\,m_k,\\;\\bar{\\alpha}_t v_k+1-\\bar{\\alpha}_t\\right)";
const REVERSE_TEX = "x_{t-1}\\mid x_t,k\\sim\\mathcal{N}(\\mu_{\\mathrm{post}},\\,v_{\\mathrm{post}})";

function HistogramChart({ result, timestep }: { result: DiffusionResult; timestep: number }) {
  const [activeSeries, setActiveSeries] = useState<string | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "760");
    clone.setAttribute("height", "278");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "diffusion-histogram.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const noisy = result.forwardSamplesByT[timestep];
  const series = [
    { label: "Target mixture", color: "#2563eb", values: result.targetValues },
    { label: "Forward noised · t=" + timestep, color: "#d97706", values: noisy },
    { label: "Exact-posterior reverse", color: "#16a34a", values: result.generatedValues },
  ];
  const bins = 32;
  const low = -5;
  const high = 5;
  const counts = series.map(({ values }) => {
    const current = Array(bins).fill(0) as number[];
    for (const value of values) {
      const index = Math.max(0, Math.min(bins - 1, Math.floor(((value - low) / (high - low)) * bins)));
      current[index] += 1;
    }
    return current;
  });
  const fractions = counts.map((values, index) => values.map((count) => count / series[index].values.length));
  const maxFraction = Math.max(...fractions.flat(), 0.01);
  const chart = { left: 46, top: 16, width: 664, height: 205 };
  const groupWidth = chart.width / bins;
  const barWidth = groupWidth / series.length - 1;
  return (
    <figure aria-labelledby="distribution-title" className="min-w-0">
      <svg ref={svgRef} viewBox="0 0 760 278" role="img" aria-labelledby="distribution-title distribution-description" className="w-full overflow-visible">
        <title id="distribution-title">Target, forward-noised and reverse-generated sample distributions</title>
        <desc id="distribution-description">
          Empirical histogram of {result.sampleCount} samples per series. The x axis is value from minus five to five. Values outside that interval are grouped into edge bins.
        </desc>
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
          const y = chart.top + chart.height * (1 - fraction);
          return <g key={fraction}><line x1={chart.left} x2={chart.left + chart.width} y1={y} y2={y} stroke="currentColor" opacity="0.12" /><text x={chart.left - 8} y={y + 4} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{(fraction * maxFraction).toFixed(2)}</text></g>;
        })}
        {series.map((item, seriesIndex) => counts[seriesIndex].map((count, bin) => {
          const fraction = count / item.values.length;
          const height = (fraction / maxFraction) * chart.height;
          const x = chart.left + bin * groupWidth + seriesIndex * (groupWidth / series.length);
          const y = chart.top + chart.height - height;
          const lower = low + (bin / bins) * (high - low);
          const upper = low + ((bin + 1) / bins) * (high - low);
          const tooltip = item.label + ": " + count + " samples in [" + lower.toFixed(2) + ", " + upper.toFixed(2) + ")";
          return <rect key={seriesIndex + "-" + bin} x={x} y={y} width={barWidth} height={height} fill={item.color} opacity={activeSeries === null || activeSeries === item.label ? 0.78 : 0.12}><title>{tooltip}</title></rect>;
        }))}
        <line x1={chart.left} x2={chart.left + chart.width} y1={chart.top + chart.height} y2={chart.top + chart.height} stroke="currentColor" />
        {[-5, -2.5, 0, 2.5, 5].map((value) => {
          const x = chart.left + ((value - low) / (high - low)) * chart.width;
          return <g key={value}><line x1={x} x2={x} y1={chart.top + chart.height} y2={chart.top + chart.height + 5} stroke="currentColor" /><text x={x} y={chart.top + chart.height + 20} textAnchor="middle" fontSize="11" fill="currentColor">{value}</text></g>;
        })}
        <text x={chart.left + chart.width / 2} y="270" textAnchor="middle" fontSize="12" fill="currentColor">sample value</text>
        <text x="12" y={chart.top + chart.height / 2} transform={`rotate(-90 12 ${chart.top + chart.height / 2})`} textAnchor="middle" fontSize="11" fill="currentColor">fraction of samples</text>
      </svg>
      <figcaption className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
        {series.map((item) => <button key={item.label} type="button" aria-pressed={activeSeries === item.label} onClick={() => setActiveSeries((current) => (current === item.label ? null : item.label))} className={`inline-flex items-center gap-2 rounded px-1 ${activeSeries === item.label ? "bg-accent text-foreground" : ""}`}><span aria-hidden="true" className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: item.color }} />{item.label}</button>)}
        <span>Empirical fraction per bin · plot clipped to [−5, 5]</span>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 text-xs hover:bg-accent">Export figure SVG</button>
      </figcaption>
    </figure>
  );
}

function TrajectoryChart({ result, timestep }: { result: DiffusionResult; timestep: number }) {
  const forward = result.selectedForwardPath;
  const reverse = result.reversePaths[0];
  const values = [...forward, ...reverse];
  const min = Math.min(...values) - 0.25;
  const max = Math.max(...values) + 0.25;
  const width = 664;
  const height = 190;
  const xAt = (index: number) => 45 + (index / result.schedule.steps) * width;
  const yAt = (value: number) => 14 + (1 - (value - min) / (max - min || 1)) * height;
  const toPoints = (path: number[]) => path.map((value, index) => xAt(index) + "," + yAt(value)).join(" ");
  const selectedTitle = "Selected forward state at t=" + timestep + ": " + forward[timestep].toFixed(3);
  return (
    <figure aria-labelledby="trajectory-title" className="min-w-0">
      <svg viewBox="0 0 760 252" role="img" aria-labelledby="trajectory-title trajectory-description" className="w-full overflow-visible">
        <title id="trajectory-title">Computed forward and reverse sample trajectories</title>
        <desc id="trajectory-description">The blue line adds Gaussian noise to one target sample. The green line draws reverse states using exact Gaussian-mixture posterior transitions. Both use step zero through {result.schedule.steps}.</desc>
        {[0, 0.5, 1].map((fraction) => {
          const y = 14 + fraction * height;
          const value = max - fraction * (max - min);
          return <g key={fraction}><line x1="45" x2="709" y1={y} y2={y} stroke="currentColor" opacity="0.12" /><text x="38" y={y + 4} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.7">{value.toFixed(1)}</text></g>;
        })}
        <polyline points={toPoints(forward)} fill="none" stroke="var(--data-blue)" strokeWidth="2" />
        <polyline points={toPoints(reverse)} fill="none" stroke="var(--data-green)" strokeWidth="2" />
        <circle cx={xAt(timestep)} cy={yAt(forward[timestep])} r="4.5" fill="var(--data-amber)" stroke="var(--background)" strokeWidth="1.5"><title>{selectedTitle}</title></circle>
        <circle cx={xAt(timestep)} cy={yAt(reverse[timestep])} r="4.5" fill="var(--data-green)" stroke="var(--background)" strokeWidth="1.5"><title>{"Reverse sample at t=" + timestep + ": " + reverse[timestep].toFixed(3)}</title></circle>
        <text x="12" y="112" transform="rotate(-90 12 112)" textAnchor="middle" fontSize="11" fill="currentColor">sample value</text>
        <text x="45" y="232" fontSize="10" fill="currentColor">t = 0</text>
        <text x="709" y="232" textAnchor="end" fontSize="10" fill="currentColor">t = {result.schedule.steps}</text>
        <text x="377" y="248" textAnchor="middle" fontSize="12" fill="currentColor">diffusion timestep</text>
      </svg>
      <figcaption className="mt-2 flex gap-5 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-2"><span aria-hidden="true" className="h-0.5 w-4 bg-blue-600" />Forward path from a sampled x₀</span>
        <span className="inline-flex items-center gap-2"><span aria-hidden="true" className="h-0.5 w-4 bg-green-600" />Reverse path from exact p(xT)</span>
      </figcaption>
    </figure>
  );
}

function ScheduleBars({ result, timestep }: { result: DiffusionResult; timestep: number }) {
  const { schedule } = result;
  const beta = schedule.beta.slice(1);
  const signal = schedule.alphaBar.slice(1);
  const maxBeta = Math.max(...beta);
  return (
    <div className="space-y-3">
      <div>
        <div className="mb-1 flex justify-between text-xs"><span>βₜ · variance added per step</span><span>{schedule.beta[timestep].toFixed(4)}</span></div>
        <svg viewBox="0 0 600 34" role="img" aria-label={"Linear beta schedule. Selected step beta is " + schedule.beta[timestep].toFixed(4) + "."} className="h-9 w-full">
          {beta.map((value, index) => <rect key={index} x={(index / beta.length) * 600} y={28 - (value / maxBeta) * 25} width={Math.max(1, 600 / beta.length - 1)} height={(value / maxBeta) * 25} fill={index + 1 === timestep ? "#d97706" : "#71717a"} opacity={index + 1 === timestep ? 1 : 0.55} />)}
        </svg>
        <div className="flex justify-between text-[10px] text-muted-foreground"><span>t=1 · β={beta[0].toFixed(3)}</span><span>t={schedule.steps} · β={beta[beta.length - 1].toFixed(3)}</span></div>
      </div>
      <div>
        <div className="mb-1 flex justify-between text-xs"><span>ᾱₜ · signal retained from x₀</span><span>{schedule.alphaBar[timestep].toFixed(4)}</span></div>
        <svg viewBox="0 0 600 34" role="img" aria-label={"Cumulative signal retention schedule. Selected step alpha bar is " + schedule.alphaBar[timestep].toFixed(4) + "."} className="h-9 w-full">
          {signal.map((value, index) => <rect key={index} x={(index / signal.length) * 600} y={28 - value * 25} width={Math.max(1, 600 / signal.length - 1)} height={value * 25} fill={index + 1 === timestep ? "#2563eb" : "#71717a"} opacity={index + 1 === timestep ? 1 : 0.55} />)}
        </svg>
        <div className="flex justify-between text-[10px] text-muted-foreground"><span>t=0 · ᾱ=1</span><span>t={schedule.steps} · ᾱ={schedule.alphaBar[schedule.steps].toFixed(4)}</span></div>
      </div>
    </div>
  );
}

function format(value: number) {
  return value.toFixed(3);
}

function DiffusionModeContext({
  mode, controls, result, timestep, selectedNoisySummary, selectedTheory, runtimeProvenance,
  runId, completedAt, isStale,
}: {
  mode: LabViewMode;
  controls: { steps: number; betaEnd: number; sampleCount: number; seed: number };
  result: DiffusionResult | null;
  timestep: number;
  selectedNoisySummary: ReturnType<typeof summarize> | null;
  selectedTheory: ReturnType<typeof theoreticalMarginal> | null;
  runtimeProvenance: JavaScriptRuntimeProvenance | null;
  runId: string | null;
  completedAt: string | null;
  isStale: boolean;
}) {
  const show = (value: number) => value.toFixed(4);
  const schedule = result?.schedule;
  return <section className="mb-5 rounded-lg border border-border bg-card p-5" aria-labelledby="diffusion-mode-context-title">
    {mode === "learn" ? <>
      <h2 id="diffusion-mode-context-title" className="text-lg font-semibold">Learn · how noise changes a known distribution</h2>
      <p className="mt-2 text-sm leading-6 text-muted-foreground">This lesson starts with samples from three weighted bell-shaped distributions (a Gaussian mixture) centered at −3, 0, and +3. Each forward step scales the previous value by √αₜ and adds Gaussian noise with size √βₜ. αₜ = 1−βₜ; the cumulative product ᾱₜ tracks how much of the original signal variance remains.</p>
      <p className="mt-2 text-sm leading-6 text-muted-foreground">The reverse step uses the known mixture to calculate which component could have produced the noisy value, then samples its exact Gaussian conditional. Because this target distribution is known, the reverse process does not need a trained noise-prediction network.</p>
      <p className="mt-2 text-xs text-muted-foreground">In the distribution histogram, blue is the target mixture, orange is the forward-noised sample, and green is the exact-posterior reverse sample. In the trajectory plot, the blue line is one forward path, the green line is its reverse path, and the orange marker shows the selected forward step.</p>
      {result && selectedNoisySummary && selectedTheory ? <div className="mt-3 rounded border border-primary/30 bg-primary/5 p-3" aria-live="polite">
        {isStale && <p role="status" className="mb-2 text-xs">Controls changed; these observations describe the previous completed run (seed {result.seed}, {result.schedule.steps} steps).</p>}
        <h3 className="text-sm font-semibold">Observed at t={timestep}{isStale ? " · previous run" : " · current run"}</h3>
        <p className="mt-1 text-sm leading-6">The schedule retains {(result.schedule.alphaBar[timestep] * 100).toFixed(1)}% of the original signal variance. In this seeded sample, the mean is {show(selectedNoisySummary.mean)} versus analytic mean {show(selectedTheory.mean)} (difference {show(selectedNoisySummary.mean - selectedTheory.mean)}); sample variance is {show(selectedNoisySummary.variance)} versus analytic variance {show(selectedTheory.variance)}.</p>
        <p className="mt-1 text-xs leading-5 text-muted-foreground">These are measured finite-sample differences from the analytic marginal. They are descriptive Monte Carlo variation, not a model-quality score.</p>
      </div> : <p className="mt-3 rounded border border-dashed border-border p-3 text-sm text-muted-foreground">Run the experiment to see actual seeded sample paths and compare their measured moments with the analytic distribution. No output is pre-rendered.</p>}
    </> : <>
      <h2 id="diffusion-mode-context-title" className="text-lg font-semibold">Research · exact run and schedule</h2>
      <dl className="mt-3 grid gap-2 text-xs sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Seed / sample count</dt><dd className="font-mono">{result?.seed ?? controls.seed} · {result?.sampleCount ?? controls.sampleCount}</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Steps / β bounds</dt><dd className="font-mono">{schedule?.steps ?? controls.steps} · β₁={show(schedule ? schedule.beta[1] : 0.02)} · βT={show(schedule ? schedule.beta[schedule.steps] : controls.betaEnd)}</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Selected timestep</dt><dd className="font-mono">t={timestep}{schedule ? ` · βₜ=${show(schedule.beta[timestep])} · αₜ=${show(schedule.alpha[timestep])} · ᾱₜ=${show(schedule.alphaBar[timestep])}` : " · no computed frame"}</dd></div>
        <div className="rounded border border-border bg-background p-2"><dt className="text-muted-foreground">Run / worker provenance</dt><dd className="break-all font-mono">{runId ?? "no completed run"}{completedAt ? ` · ${completedAt}` : ""}{runtimeProvenance ? ` · ${runtimeProvenance.engine} · ${runtimeProvenance.algorithm} · ${runtimeProvenance.worker_elapsed_ms ?? "time unavailable"} ms` : ""}</dd></div>
      </dl>
      {isStale && result && <p role="status" className="mt-3 rounded border border-amber-500/50 bg-amber-500/5 p-2 text-xs">The completed run above is unchanged; current controls differ. Run again to replace its measured evidence.</p>}
      {schedule && <details className="mt-3 rounded border border-border p-3 text-xs">
        <summary className="cursor-pointer font-medium">Inspect exact β, α and ᾱ schedule values</summary>
        <div className="mt-2 max-h-64 overflow-auto"><table className="w-full border-collapse text-left font-mono text-[11px]"><caption className="sr-only">Every computed diffusion timestep and its beta, alpha, and cumulative alpha-bar values</caption><thead><tr className="border-b border-border text-muted-foreground"><th scope="col" className="p-1">t</th><th scope="col" className="p-1">βₜ</th><th scope="col" className="p-1">αₜ</th><th scope="col" className="p-1">ᾱₜ</th></tr></thead><tbody>{schedule.beta.map((beta, index) => <tr key={index} className="border-b border-border/60"><th scope="row" className="p-1 font-normal">{index}</th><td className="p-1">{show(beta)}</td><td className="p-1">{show(schedule.alpha[index])}</td><td className="p-1">{show(schedule.alphaBar[index])}</td></tr>)}</tbody></table></div>
      </details>}
    </>}
    <p role="note" aria-label="Diffusion lesson limitations" className="mt-3 rounded border border-amber-400/60 bg-amber-50/60 p-3 text-xs leading-5 text-muted-foreground dark:bg-amber-950/20">Limitations in both modes: this is a one-dimensional analytic toy with a known three-component target. Reverse sampling starts from the exact final mixture distribution; real diffusion systems commonly learn to reverse noise from a simple prior. This lab does not train a neural network, load a model, or generate images. Finite-sample differences are not a quality score, and plotted reverse paths are computed samples rather than learned denoising trajectories.</p>
  </section>;
}

export default function GenerativeDiffusionLab() {
  const [viewMode, setViewMode] = useState<LabViewMode>("learn");
  const [steps, setSteps] = useState(DEFAULT_DIFFUSION_PRESET.steps);
  const [betaEnd, setBetaEnd] = useState(DEFAULT_DIFFUSION_PRESET.betaEnd);
  const [sampleCount, setSampleCount] = useState(DEFAULT_DIFFUSION_PRESET.sampleCount);
  const [seed, setSeed] = useState(DEFAULT_DIFFUSION_PRESET.seed);
  const [timestep, setTimestep] = useState(0);
  const [challengeAnswer, setChallengeAnswer] = useState<boolean | null>(null);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);
  const [result, setResult] = useState<DiffusionResult | null>(null);
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runtimeProvenance, setRuntimeProvenance] = useState<JavaScriptRuntimeProvenance | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [completedAt, setCompletedAt] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [error, setError] = useState("");
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const requestRef = useRef(0);

  const getCoordinator = () => coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
    "generative-diffusion": () => new Worker(new URL("./diffusion.worker.ts", import.meta.url), { type: "module", name: "confluence-diffusion" }),
  }));

  const selectedPathValue = result?.selectedForwardPath[timestep] ?? 0;
  const selectedPreviousEstimate = result && timestep > 0
    ? posteriorMean(selectedPathValue, timestep, DEFAULT_MIXTURE, result.schedule)
    : null;
  const selectedNoisySummary = useMemo(
    () => result ? summarize(result.forwardSamplesByT[timestep]) : null,
    [result, timestep],
  );
  const selectedTheory = result ? theoreticalMarginal(DEFAULT_MIXTURE, result.schedule, timestep) : null;
  const selectedResponsibilities = result && timestep > 0
    ? posteriorComponentProbabilities(selectedPathValue, timestep, DEFAULT_MIXTURE, result.schedule)
    : null;
  const isStale = Boolean(result && (
    result.seed !== seed
    || result.sampleCount !== sampleCount
    || result.schedule.steps !== steps
    || Math.abs(result.schedule.beta[result.schedule.steps] - betaEnd) > 1e-10
  ));

  const challengeResult = result && !isStale && challengeAnswer !== null
    ? assessSignalRetentionChallenge(challengeAnswer, result.schedule.alphaBar[result.schedule.steps])
    : null;

  const equationHtml = useMemo(() => ({
    forward: katex.renderToString(FORWARD_TEX, { throwOnError: false }),
    marginal: katex.renderToString(MARGINAL_TEX, { throwOnError: false }),
    posterior: katex.renderToString(POSTERIOR_TEX, { throwOnError: false }),
    reverse: katex.renderToString(REVERSE_TEX, { throwOnError: false }),
  }), []);
  const exportPython = () => {
    if (!result || !selectedTheory) return;
    const betas = result.schedule.beta.slice(1);
    const lines = [
      "# Recompute the diffusion schedule and analytic marginal in plain Python and compare.",
      `betas = [${betas.map((value) => value.toFixed(6)).join(", ")}]`,
      "alpha_bar = [1.0]",
      "running = 1.0",
      "for beta in betas:",
      "    running *= 1.0 - beta",
      "    alpha_bar.append(running)",
      `t = ${timestep}`,
      `print(f"alpha_bar[{t}] recomputed={alpha_bar[t]:.4f} lesson computed: {result.schedule.alphaBar[timestep].toFixed(4)}")`,
      `print(f"alpha_bar[T] recomputed={alpha_bar[-1]:.4f} lesson computed: {result.schedule.alphaBar[result.schedule.steps].toFixed(4)}")`,
      "weights, means, sigma = [0.25, 0.50, 0.25], [-3.0, 0.0, 3.0], 0.45",
      "mean0 = sum(w * m for w, m in zip(weights, means))",
      "var0 = sum(w * (sigma ** 2 + (m - mean0) ** 2) for w, m in zip(weights, means))",
      "retained = alpha_bar[t]",
      `print(f"analytic variance at t recomputed={retained * var0 + (1 - retained):.4f} lesson computed: {selectedTheory.variance.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "diffusion-schedule-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const applyPreset = (preset: DiffusionPreset) => {
    setSteps(preset.steps);
    setBetaEnd(preset.betaEnd);
    setSampleCount(preset.sampleCount);
    setSeed(preset.seed);
    setIsPlaying(false);
    setChallengeAnswer(null);
  };

  const resetExperiment = () => {
    cancelRun(false);
    applyPreset(DEFAULT_DIFFUSION_PRESET);
    setResult(null);
    setRuntimeProvenance(null);
    setRunId(null);
    setCompletedAt(null);
    setTimestep(0);
    setPlaybackSpeed(1);
    setWasCancelled(false);
    setError("");
  };

  const exportRun = async () => {
    if (!result || !runtimeProvenance) return;
    const artifact = createDiffusionRunArtifact(result, new Date().toISOString(), {
      runId: runId ?? undefined,
      completedAt: completedAt ?? undefined,
    });
    try {
      const envelope = await createRunArtifactEnvelope({
        run_id: runId ?? `diffusion-seed-${result.seed}`,
        module_id: "generative-diffusion",
        execution_mode: "deterministic-simulation",
        created_at: artifact.createdAt,
        engine_id: "JavaScriptEngine",
        provenance: runtimeProvenance as unknown as Record<string, unknown>,
        config_field: "configuration",
        payload: artifact as unknown as Record<string, unknown>,
      });
      const url = URL.createObjectURL(new Blob([JSON.stringify(envelope)], { type: "application/json" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `confluence-gen01-diffusion-seed-${result.seed}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch (exportError) {
      setError(exportError instanceof Error ? exportError.message : "The diffusion artifact could not be exported.");
    }
  };

  const cancelRun = (markCancelled = true) => {
    const runId = activeRunIdRef.current;
    if (runId) void coordinatorRef.current?.cancel(runId);
    activeRunIdRef.current = null;
    requestRef.current++;
    setIsRunning(false);
    if (markCancelled && runId) setWasCancelled(true);
  };

  const run = () => {
    cancelRun(false);
    setError("");
    setWasCancelled(false);
    setIsPlaying(false);
    setIsRunning(true);
    setComputeEstimate(null);
    const requestId = ++requestRef.current;
    const runner = getCoordinator();
    const started = runner.start<DiffusionResult>("generative-diffusion", {
      options: { steps, betaStart: 0.02, betaEnd, sampleCount, seed },
    }, () => undefined, (estimate) => {
      if (requestId === requestRef.current) setComputeEstimate(estimate);
    });
    activeRunIdRef.current = started.runId;
    void started.promise.then(({ result: returnedResult, provenance, completedAt }) => {
      if (requestId !== requestRef.current) return;
      if (provenance.algorithm !== "generative-diffusion" || provenance.seed !== seed) {
        throw new Error("The diffusion worker result provenance does not match this run.");
      }
      try {
        createDiffusionRunArtifact(returnedResult, completedAt, { runId: started.runId, completedAt });
      } catch (validationError) {
        throw new Error(validationError instanceof Error ? validationError.message : "The diffusion worker returned an invalid result.");
      }
      if (returnedResult.seed !== seed || returnedResult.sampleCount !== sampleCount || returnedResult.schedule.steps !== steps
        || Math.abs(returnedResult.schedule.beta[steps] - betaEnd) > 1e-10) {
        throw new Error("The diffusion worker result does not match the submitted configuration.");
      }
      setResult(returnedResult);
      setRuntimeProvenance(provenance);
      setRunId(started.runId);
      setCompletedAt(completedAt);
      setWasCancelled(false);
      setTimestep(0);
    }).catch((runError: unknown) => {
      if (requestId !== requestRef.current) return;
      setError(runError instanceof Error ? runError.message : "The local diffusion worker could not complete this run.");
    }).finally(() => {
      if (requestId === requestRef.current) {
        activeRunIdRef.current = null;
        setIsRunning(false);
      }
    });
  };

  useEffect(() => {
    if (!isPlaying || !result) return;
    if (prefersReducedMotion) {
      setIsPlaying(false);
      return;
    }
    if (timestep >= result.schedule.steps) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setTimestep(timestep + 1), 450 / playbackSpeed);
    return () => window.clearTimeout(timer);
  }, [isPlaying, playbackSpeed, prefersReducedMotion, result, timestep]);

  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setPrefersReducedMotion(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!isPlaying) return;
    const stopWhenHidden = () => {
      if (document.hidden) setIsPlaying(false);
    };
    document.addEventListener("visibilitychange", stopWhenHidden);
    return () => document.removeEventListener("visibilitychange", stopWhenHidden);
  }, [isPlaying]);

  useEffect(() => () => {
    requestRef.current++;
    const activeRunId = activeRunIdRef.current;
    if (activeRunId) void coordinatorRef.current?.cancel(activeRunId);
  }, []);

  return (
    <main id="main" className="min-h-screen bg-background text-foreground">
      <div className="mx-auto max-w-7xl px-4 py-9 sm:px-6 lg:px-8">
        <header className="mb-8 border-b border-border pb-7">
          <div className="mb-4 flex flex-wrap items-center gap-2 text-xs font-medium uppercase tracking-[0.14em] text-muted-foreground">
            <span>Generative models</span><span aria-hidden="true">/</span><span>Diffusion</span>
            <span className="ml-auto rounded-full border border-border px-2.5 py-1 tracking-normal text-foreground">Analytic toy · local computation</span>
          </div>
          <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">Noise in. Distribution out.</h1>
          <p className="mt-3 max-w-3xl text-base leading-7 text-muted-foreground">
            Watch a known Gaussian mixture become noisy, then reverse it with exact one-step posteriors. The forward samples and reverse trajectories are computed from the equations below.
          </p>
          <p className="mt-3 max-w-4xl text-sm leading-6">
            <strong>This is not a trained neural diffusion model.</strong> Because the target distribution is known analytically, the reverse process can use exact Bayesian conditionals. It demonstrates the sampling math while leaving out score-network training and production image generation.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3"><LabModeSwitcher mode={viewMode} onModeChange={setViewMode} /><p className="text-xs text-muted-foreground">Changing views preserves controls, the completed run, and the selected timestep; it does not rerun or reseed the experiment.</p></div>
        </header>

        <DiffusionModeContext mode={viewMode} controls={{ steps, betaEnd, sampleCount, seed }} result={result} timestep={timestep} selectedNoisySummary={selectedNoisySummary} selectedTheory={selectedTheory} runtimeProvenance={runtimeProvenance} runId={runId} completedAt={completedAt} isStale={isStale} />

        <section className="mb-5 rounded-lg border border-border bg-card p-5" aria-labelledby="steps-title">
          <h2 id="steps-title" className="text-sm font-semibold">How to run this lesson</h2>
          <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
            <li><strong className="text-foreground">1. Predict signal retention</strong> — answer the challenge below before running the current controls.</li>
            <li><strong className="text-foreground">2. Noise, then reverse exactly</strong> — scrub the timestep: forward samples diffuse out while exact-posterior paths come back.</li>
            <li><strong className="text-foreground">3. Check the moments</strong> — compare analytic marginals with finite-sample summaries, then open the derivation.</li>
          </ol>
        </section>

        <div className="grid gap-5 lg:grid-cols-[320px_minmax(0,1fr)]">
          <aside className="space-y-5">
            <section aria-labelledby="controls-heading" className="rounded-lg border border-border bg-card p-5">
              <div className="flex items-start justify-between gap-3"><h2 id="controls-heading" className="text-lg font-semibold">Experiment controls</h2><button type="button" onClick={resetExperiment} className="rounded border border-border px-2.5 py-1 text-xs">Reset</button></div>
              <p className="mt-1 text-sm text-muted-foreground">Synthetic target: three Gaussian components.</p>
              <dl className="mt-4 grid grid-cols-2 gap-y-2 text-xs">
                <dt className="text-muted-foreground">Component means</dt><dd className="text-right font-mono">−3, 0, +3</dd>
                <dt className="text-muted-foreground">Mixture weights</dt><dd className="text-right font-mono">0.25, 0.50, 0.25</dd>
                <dt className="text-muted-foreground">Component σ</dt><dd className="text-right font-mono">0.45</dd>
                <dt className="text-muted-foreground">β start</dt><dd className="text-right font-mono">0.020 (fixed)</dd>
              </dl>

              <fieldset className="mt-4">
                <legend className="mb-2 text-xs font-medium">Contrasting presets</legend>
                <div className="grid grid-cols-2 gap-2">
                  <button type="button" onClick={() => applyPreset(DEFAULT_DIFFUSION_PRESET)} className="min-h-9 rounded border border-border px-2 py-1 text-left text-xs">Default · 64 steps</button>
                  <button type="button" onClick={() => applyPreset(SIGNAL_PRESERVATION_PRESET)} className="min-h-9 rounded border border-border px-2 py-1 text-left text-xs">Retain more signal · 12 steps</button>
                </div>
                <p className="mt-1 text-[11px] leading-4 text-muted-foreground">Presets change controls only; run again to compute them. The current run stays visible and is marked stale until then.</p>
              </fieldset>

              <div className="mt-5 space-y-4">
                <label className="block text-sm" htmlFor="steps-control">
                  <span className="mb-1 flex justify-between"><span>Diffusion steps</span><span className="font-mono">{steps}</span></span>
                  <input id="steps-control" type="range" min="8" max="100" step="1" value={steps} onChange={(event) => setSteps(Number(event.target.value))} className="w-full accent-foreground" />
                </label>
                <label className="block text-sm" htmlFor="beta-control">
                  <span className="mb-1 flex justify-between"><span>Final β</span><span className="font-mono">{betaEnd.toFixed(3)}</span></span>
                  <input id="beta-control" type="range" min="0.08" max="0.3" step="0.005" value={betaEnd} onChange={(event) => setBetaEnd(Number(event.target.value))} className="w-full accent-foreground" />
                </label>
                <label className="block text-sm" htmlFor="sample-control">
                  <span className="mb-1 flex justify-between"><span>Samples per distribution</span><span className="font-mono">{sampleCount}</span></span>
                  <input id="sample-control" type="range" min="64" max="512" step="64" value={sampleCount} onChange={(event) => setSampleCount(Number(event.target.value))} className="w-full accent-foreground" />
                </label>
                <label className="block text-sm" htmlFor="seed-control">
                  <span className="mb-1 block">Seed</span>
                  <input id="seed-control" type="number" min="0" max="2147483647" value={seed} onChange={(event) => setSeed(Math.max(0, Math.min(2147483647, Number(event.target.value) || 0)))} className="w-full rounded border border-border bg-background px-3 py-2 font-mono" />
                </label>
              </div>
              <div className="mt-5 flex gap-2">
                <button type="button" onClick={run} disabled={isRunning} className="min-h-10 flex-1 rounded bg-primary px-4 py-2 text-sm font-medium text-primary-foreground disabled:opacity-50">
                  {isRunning ? "Computing…" : result ? "Run again" : "Run experiment"}
                </button>
                {isRunning && <button type="button" onClick={() => cancelRun()} className="min-h-10 rounded border border-border px-3 py-2 text-sm">Cancel</button>}
              </div>
              {result && <><button type="button" onClick={exportRun} className="mt-2 min-h-9 w-full rounded border border-border px-3 py-2 text-xs">{isStale ? "Export previous run JSON" : "Export run JSON"}</button><button type="button" onClick={exportPython} disabled={!selectedTheory} className="mt-2 min-h-9 w-full rounded border border-border px-3 py-2 text-xs disabled:cursor-not-allowed disabled:opacity-50">Export Python</button>{runtimeProvenance && <SaveGuestLabArtifactButton buildEnvelope={async () => { const artifact = createDiffusionRunArtifact(result, completedAt ?? new Date().toISOString(), { runId: runId ?? undefined, completedAt: completedAt ?? undefined }); return createRunArtifactEnvelope({ run_id: runId ?? `diffusion-seed-${result.seed}`, module_id: "generative-diffusion", execution_mode: "deterministic-simulation", created_at: artifact.createdAt, engine_id: "JavaScriptEngine", provenance: runtimeProvenance as unknown as Record<string, unknown>, config_field: "configuration", payload: artifact as unknown as Record<string, unknown> }); }} title="Generative diffusion" />}</>}
              <p role="status" aria-live="polite" className="mt-3 min-h-5 text-xs text-muted-foreground">
                {isRunning ? "Running bounded local sampling in a dedicated Web Worker." : wasCancelled ? (result ? "Run cancelled. The previous completed run remains visible with its original configuration." : "Run cancelled. No result was committed.") : result ? (isStale ? "Controls changed. Charts still show the previous completed run." : "Computed locally · " + (runId ?? "local run") + " · " + (completedAt ?? "completion time unavailable") + " · seed " + result.seed + " · " + result.sampleCount + " samples · " + result.schedule.steps + " steps.") : "No run yet. Starting a run does not upload data or use a model service."}
              </p>
              {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
              {error && <p role="alert" className="mt-2 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800">{error}</p>}
            </section>

            <section aria-labelledby="equation-heading" className="rounded-lg border border-border bg-card p-5">
              <h2 id="equation-heading" className="text-lg font-semibold">The process</h2>
              <div className="mt-4 space-y-4 text-sm leading-6">
                <div><p className="font-medium">Forward Markov step</p><p className="mt-1 overflow-x-auto rounded bg-surface px-3 py-2 text-sm" role="math" aria-label="forward Markov step" dangerouslySetInnerHTML={{ __html: equationHtml.forward }} /></div>
                <div><p className="font-medium">Marginal at step t</p><p className="mt-1 overflow-x-auto rounded bg-surface px-3 py-2 text-sm" role="math" aria-label="forward marginal" dangerouslySetInnerHTML={{ __html: equationHtml.marginal }} /></div>
                <div><p className="font-medium">Exact component posterior</p><p className="mt-1 overflow-x-auto rounded bg-surface px-3 py-2 text-sm" role="math" aria-label="component posterior" dangerouslySetInnerHTML={{ __html: equationHtml.posterior }} /></div>
                <div><p className="font-medium">Reverse conditional</p><p className="mt-1 overflow-x-auto rounded bg-surface px-3 py-2 text-sm" role="math" aria-label="reverse conditional" dangerouslySetInnerHTML={{ __html: equationHtml.reverse }} /></div>
                <p className="text-xs text-muted-foreground">The mixture posterior samples a component, then its Gaussian conditional. It is not a learned noise predictor.</p>
                <details className="rounded border border-border p-3 text-xs">
                  <summary className="cursor-pointer font-medium text-sm">Derivation (expandable): composing the steps, then Bayes and Gaussian conditioning</summary>
                  <p className="mt-2 leading-5 text-muted-foreground">
                    Unroll the forward step: xₜ is a sum of scaled copies of x₀ plus independent scaled noises. Signal scales multiply — after t steps x₀ carries the factor √(α₁⋯αₜ) = √ᾱₜ — while the noise variances accumulate as βₜ + αₜβₜ₋₁ + αₜαₜ₋₁βₜ₋₂ + ⋯, which telescopes to exactly 1−ᾱₜ because each αᵢ+βᵢ=1. That is the marginal: a scaled copy of the original mixture plus unit Gaussian noise of the complementary weight, so Var(xₜ) = ᾱₜ·Var(x₀) + (1−ᾱₜ) with no approximation. For the reverse step, condition on component k: both xₜ₋₁ and xₜ are then jointly Gaussian given k, so p(xₜ₋₁|xₜ,k) is the usual Gaussian conditioning formula (complete the square in the product of the two densities — posterior mean is a precision-weighted blend of the prior mean √ᾱₜ₋₁mₖ and the observation xₜ/√αₜ). The component itself is chosen by Bayes&apos; rule from the three forward marginals, which is exactly the responsibility readout beside the trajectory. Real diffusion models must learn this conditional from data; here it is available in closed form because the target is known.
                  </p>
                </details>
              </div>
            </section>

            <section className="rounded-lg border border-amber-400/70 bg-amber-50/60 p-4 text-sm leading-6 dark:bg-amber-950/20">
              <h2 className="font-semibold">Why the prior is unusual here</h2>
              <p className="mt-1 text-muted-foreground">Reverse sampling starts from the exact analytic terminal marginal p(xT), including its remaining mixture structure. Real diffusion models usually start from a simple Gaussian and learn a reverse process. This toy isolates the posterior math without pretending to train that model.</p>
            </section>
          </aside>

          <div className="min-w-0 space-y-5">
            {isStale && <p role="status" className="rounded-lg border border-amber-500/60 bg-amber-50 px-4 py-3 text-sm leading-6 text-amber-950 dark:bg-amber-950/20 dark:text-amber-100">The charts show the previous completed run ({runId ?? "local run"}, completed {completedAt ?? "time unavailable"}, seed {result?.seed}, {result?.sampleCount} samples, {result?.schedule.steps} steps). Run again to compute the current controls.</p>}
            {!result && (
              <section className="flex min-h-64 items-center justify-center rounded-lg border border-dashed border-border bg-card p-8 text-center">
                <div className="max-w-md"><p className="text-lg font-medium">A computed experiment will appear here</p><p className="mt-2 text-sm leading-6 text-muted-foreground">Adjust the schedule and sample budget, then run. You can inspect every forward step and compare finite samples with analytic moments.</p></div>
              </section>
            )}
            <section aria-labelledby="challenge-heading" className="rounded-lg border border-border bg-card p-5">
              <h2 id="challenge-heading" className="text-lg font-semibold">Try it: predict signal retention</h2>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">At the final step, is ᾱ<sub>T</sub> above 0.5? Here ᾱ is the fraction multiplying the original signal variance in the marginal variance formula. Make a prediction before running the current controls.</p>
              <div role="group" aria-label="Choose whether final signal retention is above one half" className="mt-3 flex flex-wrap gap-2">
                <button type="button" aria-pressed={challengeAnswer === true} onClick={() => setChallengeAnswer(true)} className="min-h-9 rounded border border-border px-3 text-sm">Yes, above 0.5</button>
                <button type="button" aria-pressed={challengeAnswer === false} onClick={() => setChallengeAnswer(false)} className="min-h-9 rounded border border-border px-3 text-sm">No, at or below 0.5</button>
              </div>
              <p role="status" aria-live="polite" className="mt-3 text-sm">
                {isStale ? "Run the current controls to check your prediction." : !result ? "Run the experiment to reveal the computed ᾱT and check your prediction." : challengeAnswer === null ? "Choose an answer, then compare it with the computed terminal signal retention." : challengeResult?.correct ? `Correct. ᾱT = ${result.schedule.alphaBar[result.schedule.steps].toFixed(4)}.` : `Not quite. ᾱT = ${result.schedule.alphaBar[result.schedule.steps].toFixed(4)}, so the answer is ${challengeResult?.expected ? "above" : "at or below"} 0.5.`}
              </p>
              <p className="mt-2 text-xs text-muted-foreground">Next concept: inspect how learned parameters change a model in the <a className="underline underline-offset-4" href="/labs/neural">neural-network lab</a>. That lab trains a small model; this analytic diffusion toy does not.</p>
            </section>
            {result && (
              <>
                <section aria-labelledby="distribution-heading" className="rounded-lg border border-border bg-card p-5">
                  <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
                    <div><h2 id="distribution-heading" className="text-lg font-semibold">Distribution at the selected step</h2><p className="mt-1 text-sm text-muted-foreground">Sample histograms at equal sample counts; lines are not fitted curves.</p></div>
                    <div className="flex items-center gap-2">
                      <button type="button" disabled={isPlaying} onClick={() => setTimestep((current) => Math.max(0, current - 1))} aria-label="Previous diffusion step" className="min-h-9 rounded border border-border px-3 text-sm disabled:opacity-50">← Step</button>
                      <button type="button" disabled={prefersReducedMotion} onClick={() => setIsPlaying((current) => !current)} aria-pressed={isPlaying} className="min-h-9 rounded border border-border px-3 text-sm disabled:opacity-50">{prefersReducedMotion ? "Step controls" : isPlaying ? "Pause" : "Play steps"}</button>
                      <button type="button" disabled={isPlaying} onClick={() => setTimestep((current) => Math.min(result.schedule.steps, current + 1))} aria-label="Next diffusion step" className="min-h-9 rounded border border-border px-3 text-sm disabled:opacity-50">Step →</button>
                    </div>
                  </div>
                  <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
                    <label htmlFor="playback-speed">Playback speed</label>
                    <select id="playback-speed" value={playbackSpeed} disabled={prefersReducedMotion} onChange={(event) => setPlaybackSpeed(Number(event.target.value))} className="rounded border border-border bg-background px-2 py-1 disabled:opacity-50">
                      <option value={0.5}>0.5×</option><option value={1}>1×</option><option value={2}>2×</option>
                    </select>
                    {prefersReducedMotion && <span className="text-muted-foreground">Reduced motion is active; use previous/next or the timestep slider.</span>}
                  </div>
                  <label htmlFor="timestep-control" className="mb-2 flex justify-between text-sm"><span>Inspect timestep</span><span className="font-mono">t = {timestep} / {result.schedule.steps}</span></label>
                  <input id="timestep-control" type="range" min="0" max={result.schedule.steps} step="1" value={timestep} onChange={(event) => { setIsPlaying(false); setTimestep(Number(event.target.value)); }} className="mb-4 w-full accent-foreground" />
                  <HistogramChart result={result} timestep={timestep} />
                </section>

                <section aria-labelledby="schedule-heading" className="rounded-lg border border-border bg-card p-5">
                  <div className="mb-4"><h2 id="schedule-heading" className="text-lg font-semibold">Noise schedule and linked sample paths</h2><p className="mt-1 text-sm text-muted-foreground">The highlighted β and ᾱ correspond to the selected t. Paths are sampled states, not smoothed interpolations.</p></div>
                  <ScheduleBars result={result} timestep={timestep} />
                  <div className="my-5 border-t border-border" />
                  <TrajectoryChart result={result} timestep={timestep} />
                  <div className="mt-4 grid gap-3 sm:grid-cols-3">
                    <div className="rounded bg-surface p-3"><p className="text-xs text-muted-foreground">Selected forward state xₜ</p><p className="mt-1 font-mono text-sm">{selectedPathValue.toFixed(4)}</p></div>
                    <div className="rounded bg-surface p-3"><p className="text-xs text-muted-foreground">Posterior mean E[xₜ₋₁ | xₜ]</p><p className="mt-1 font-mono text-sm">{selectedPreviousEstimate === null ? "— at t=0" : selectedPreviousEstimate.toFixed(4)}</p></div>
                    <div className="rounded bg-surface p-3"><p className="text-xs text-muted-foreground">Posterior-component probabilities</p><p className="mt-1 font-mono text-sm">{selectedResponsibilities === null ? "— at t=0" : selectedResponsibilities.map((value) => value.toFixed(2)).join(" · ")}</p></div>
                  </div>
                  <p className="mt-2 text-xs text-muted-foreground">For t=0, there is no previous step. Component probabilities are ordered by target means −3, 0, +3.</p>
                </section>

                <section aria-labelledby="moments-heading" className="rounded-lg border border-border bg-card p-5">
                  <h2 id="moments-heading" className="text-lg font-semibold">Numerical check: analytic moments vs samples</h2>
                  <p className="mt-1 text-sm text-muted-foreground">Analytic values come from the declared mixture and schedule; observed values come from this seeded finite run. Differences are descriptive Monte Carlo variation, not a model quality score.</p>
                  <p className="mt-3 rounded bg-surface p-3 text-sm leading-6"><strong>What to notice at t={timestep}:</strong> ᾱₜ retains {(result.schedule.alphaBar[timestep] * 100).toFixed(1)}% of the initial signal variance. The computed sample mean differs from its analytic expectation by {(selectedNoisySummary!.mean - selectedTheory!.mean).toFixed(3)}; finite samples fluctuate around the theoretical moments.</p>
                  <div className="mt-4 overflow-x-auto">
                    <table className="w-full min-w-[560px] border-collapse text-left text-sm">
                      <caption className="sr-only">Mean and population variance for the target, selected forward marginal, analytic prediction, and reverse-generated samples.</caption>
                      <thead><tr className="border-b border-border text-xs text-muted-foreground"><th scope="col" className="py-2 pr-4 font-medium">Distribution</th><th scope="col" className="py-2 pr-4 font-medium">Samples</th><th scope="col" className="py-2 pr-4 font-medium">Mean</th><th scope="col" className="py-2 pr-4 font-medium">Variance</th></tr></thead>
                      <tbody>
                        <MetricRow label="Target x₀ · observed" summary={result.targetSummary} />
                        <MetricRow label={"Forward xₜ · observed at t=" + timestep} summary={selectedNoisySummary!} />
                        <tr className="border-b border-border/70"><th scope="row" className="py-2 pr-4 font-medium">Forward xₜ · analytic</th><td className="py-2 pr-4">—</td><td className="py-2 pr-4 font-mono">{format(selectedTheory!.mean)}</td><td className="py-2 pr-4 font-mono">{format(selectedTheory!.variance)}</td></tr>
                        <MetricRow label="Reverse x₀ · generated" summary={result.generatedSummary} />
                      </tbody>
                    </table>
                  </div>
                  <p className="mt-3 text-xs text-muted-foreground">Population variance uses denominator N. Histogram counts and table summaries are computed from the displayed run.</p>
                </section>

                <details className="rounded-lg border border-border bg-card p-5">
                  <summary className="cursor-pointer font-semibold">Numerical definitions and provenance</summary>
                  <div className="mt-3 space-y-2 text-sm leading-6 text-muted-foreground">
                    <p>Mixture: weights (0.25, 0.50, 0.25), means (−3, 0, +3), and within-component standard deviation 0.45. Sampling uses a seeded local pseudorandom generator and Box–Muller standard-normal draws.</p>
                    <p>Schedule: βₜ is linearly interpolated from 0.02 to the selected final β; αₜ = 1−βₜ and ᾱₜ = ∏ᵢ₌₁ᵗ αᵢ. Forward Markov transitions use independent Gaussian noise per step.</p>
                    <p>At each reverse step, p(k|xₜ) is evaluated from each component&apos;s forward marginal. Given component k, a scalar Gaussian conditioning formula provides p(xₜ₋₁|xₜ,k); both the component and conditional value are sampled. The reverse run starts from the exact known p(xT), not N(0,1).</p>
                    <p>All outputs are deterministic for the chosen seed and fixed implementation. This experiment does not train or call a neural network, load model weights, or estimate a learned score.</p>
                  </div>
                </details>
                <section aria-labelledby="references-heading" className="rounded-lg border border-border bg-card p-5">
                  <h2 id="references-heading" className="font-semibold">Primary references</h2>
                  <ul className="mt-2 list-disc space-y-2 pl-5 text-sm leading-6 text-muted-foreground">
                    <li><a className="underline underline-offset-4" href="https://arxiv.org/abs/1503.03585" target="_blank" rel="noreferrer">Sohl-Dickstein et al. (2015), Deep Unsupervised Learning using Nonequilibrium Thermodynamics</a> introduces the iterative forward-noising and learned reverse-process framing.</li>
                    <li><a className="underline underline-offset-4" href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noreferrer">Ho, Jain, and Abbeel (2020), Denoising Diffusion Probabilistic Models</a> describes a learned reverse model. This lab instead uses exact Gaussian-mixture posterior conditionals.</li>
                  </ul>
                </section>
              </>
            )}
            <FlowMatchingSection />
            <VaeSection />
            <GanSection />
            <GuidanceSection />
            <SamplerSection />
            <ImageDiffusionSection />
            <PretrainedReplaySection />
          </div>
        </div>
        <p className="mt-8 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the main diffusion lesson: KaTeX forward/marginal/posterior/reverse formulas, step strip, expandable composition derivation, histogram legend highlighting, SVG figure + Python schedule exports) · live computation uses only the current browser page. Flow-matching, VAE/GAN, guidance, sampler, and image-diffusion subsections are follow-up audits.</p>
      </div>
    </main>
  );
}

function MetricRow({ label, summary }: { label: string; summary: { count: number; mean: number; variance: number } }) {
  return <tr className="border-b border-border/70"><th scope="row" className="py-2 pr-4 font-medium">{label}</th><td className="py-2 pr-4">{summary.count}</td><td className="py-2 pr-4 font-mono">{format(summary.mean)}</td><td className="py-2 pr-4 font-mono">{format(summary.variance)}</td></tr>;
}
