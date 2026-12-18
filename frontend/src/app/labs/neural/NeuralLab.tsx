"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent, PointerEvent as ReactPointerEvent } from "react";
import { AppNavbar } from "@/components/layout/AppNavbar";
import inspection from "./neural-inspection.cjs";
import { NeuralBuilderSection } from "./NeuralBuilderSection";
import { NeuralSequenceSection } from "./NeuralSequenceSection";
import representationDebugger from "./representation-debugger.cjs";
import lessonManifest from "./xor-lesson-manifest.cjs";
import type { LessonManifest } from "./lesson-contract.cjs";
import katex from "katex";
import "katex/dist/katex.min.css";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { ComputeEngineRegistry, createLocalExperimentIdentity, TensorFlowEngine } from "@confluence/compute-core/experiment-engine";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";

type Label = 0 | 1;
type ActivationId = "tanh" | "relu" | "leaky_relu" | "sigmoid";
type Sample = { id: number; x: number; y: number; label: Label; split?: "train" | "validation" | "unknown" };
type WeightTensor = { shape: number[]; values: number[] };
type LayerWeights = { name: string; weights: WeightTensor[] };
type EpochSnapshot = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  weights: LayerWeights[];
  decision_grid?: Float32Array;
};
type TrainingConfig = {
  hiddenUnits: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  optimizer: "adam" | "sgd";
  seed: number;
  sampleCount: number;
};
type Provenance = {
  mode: "live-local";
  engine: "TensorFlow.js";
  version: string;
  backend: string;
  started_at: string;
  seed: number;
};
type FinalResult = {
  train_count: number;
  validation_count: number;
  weights: LayerWeights[];
  selected_sample: Sample;
  selected_forward: {
    hiddenPreactivation: number[];
    hiddenActivation: number[];
    logit: number;
    probability: number;
    target: number;
    loss: number;
  };
  selected_gradient_norms: number[];
  duration_ms?: number;
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
};
type RunStatus = "idle" | "running" | "canceling" | "completed" | "canceled" | "failed";
const lesson = lessonManifest as LessonManifest;

/** Symbol → intuition entries/views highlighted when clicked (§4.1 math linking). */
const SYMBOL_TARGETS: Record<string, { io?: string[]; encoding?: string[]; anchor?: string }> = {
  "x": { io: ["x₁, x₂"] },
  "W₁, b₁": { anchor: "#representation-debugger" },
  "h": { anchor: "#representation-debugger" },
  "W₂, b₂": { anchor: "#learned-boundary" },
  "σ, ŷ": { io: ["ŷ"] },
  "y, L": { anchor: "#loss-over-epochs" },
};

const DEFAULT_CONFIG: TrainingConfig = {
  hiddenUnits: 4,
  epochs: 120,
  batchSize: 16,
  learningRate: 0.08,
  optimizer: "adam",
  seed: 42,
  sampleCount: 160,
};
const plot = { left: 52, top: 18, width: 510, height: 292 };

function pretty(value: number, digits = 4) {
  if (!Number.isFinite(value)) return "not finite";
  return value.toFixed(digits);
}

function decisionColor(probability: number) {
  const classColor = probability >= 0.5 ? "var(--data-amber)" : "var(--data-blue)";
  const opacity = 0.12 + Math.min(1, Math.abs(probability - 0.5) * 2) * 0.38;
  return { classColor, opacity };
}

function DecisionPlot({
  samples,
  grid,
  selectedSampleId,
  onSelectSample,
}: {
  samples: Sample[];
  grid: Float32Array | undefined;
  selectedSampleId: number | null;
  onSelectSample: (sample: Sample) => void;
}) {
  const resolution = 32;
  const cellWidth = plot.width / resolution;
  const cellHeight = plot.height / resolution;
  const x = (value: number) => plot.left + ((value + 1.5) / 3) * plot.width;
  const y = (value: number) => plot.top + ((1.5 - value) / 3) * plot.height;
  const surfaceHighlightRef = useRef<SVGRectElement | null>(null);
  const surfaceReadoutRef = useRef<SVGTextElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "590");
    clone.setAttribute("height", "370");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "neural-decision-surface.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const clearSurfaceHover = () => {
    surfaceHighlightRef.current?.setAttribute("opacity", "0");
    surfaceReadoutRef.current?.setAttribute("opacity", "0");
  };
  const inspectSurface = (event: ReactPointerEvent<SVGSVGElement>) => {
    const highlight = surfaceHighlightRef.current;
    const readout = surfaceReadoutRef.current;
    if (!highlight || !readout || !grid) { clearSurfaceHover(); return; }
    const bounds = event.currentTarget.getBoundingClientRect();
    if (bounds.width === 0 || bounds.height === 0) { clearSurfaceHover(); return; }
    const svgX = ((event.clientX - bounds.left) / bounds.width) * 590;
    const svgY = ((event.clientY - bounds.top) / bounds.height) * 370;
    const column = Math.floor((svgX - plot.left) / cellWidth);
    const row = Math.floor((svgY - plot.top) / cellHeight);
    if (column < 0 || column >= resolution || row < 0 || row >= resolution) { clearSurfaceHover(); return; }
    const probability = grid[row * resolution + column];
    highlight.setAttribute("x", String(plot.left + column * cellWidth));
    highlight.setAttribute("y", String(plot.top + row * cellHeight));
    highlight.setAttribute("width", String(cellWidth));
    highlight.setAttribute("height", String(cellHeight));
    highlight.setAttribute("opacity", "1");
    const xValue = -1.5 + ((column + 0.5) * cellWidth / plot.width) * 3;
    const yValue = 1.5 - ((row + 0.5) * cellHeight / plot.height) * 3;
    readout.textContent = `P(class 1) ${pretty(probability, 2)} · x₁ ${pretty(xValue, 2)}, x₂ ${pretty(yValue, 2)}`;
    readout.setAttribute("opacity", "1");
  };

  return (
    <div className="overflow-x-auto">
      <svg ref={svgRef} viewBox="0 0 590 370" role="img" aria-label="XOR samples over the neural network&apos;s measured decision surface" className="mx-auto w-full min-w-[440px] max-w-[720px]" onPointerMove={inspectSurface} onPointerLeave={clearSurfaceHover}>
        <title>Decision surface computed from the current trained network</title>
        <desc>Blue circles are class zero and amber diamonds are class one. Surface cells show the trained network&apos;s probability for class one. Select a sample in the inspector to examine its forward pass.</desc>
        <rect x={plot.left} y={plot.top} width={plot.width} height={plot.height} fill="var(--surface-2)" />
        {grid && Array.from(grid).map((probability, index) => {
          const row = Math.floor(index / resolution);
          const column = index % resolution;
          const color = decisionColor(probability);
          return <rect key={`g${index}`} x={plot.left + column * cellWidth} y={plot.top + row * cellHeight} width={cellWidth + 0.4} height={cellHeight + 0.4} fill={color.classColor} opacity={color.opacity} />;
        })}
        <rect ref={surfaceHighlightRef} x={plot.left} y={plot.top} width={cellWidth} height={cellHeight} fill="none" stroke="var(--foreground)" strokeWidth="1.5" opacity={0} pointerEvents="none" />
        <text ref={surfaceReadoutRef} x={plot.left + 8} y={plot.top + 16} fill="var(--foreground)" stroke="var(--background)" strokeWidth="3" style={{ paintOrder: "stroke" }} fontSize="11" opacity={0} pointerEvents="none"></text>
        {[ -1, 0, 1 ].map((tick) => (
          <g key={`axis${tick}`}>
            <line x1={x(tick)} x2={x(tick)} y1={plot.top} y2={plot.top + plot.height} stroke="var(--border)" strokeDasharray={tick === 0 ? "3 4" : undefined} />
            <line x1={plot.left} x2={plot.left + plot.width} y1={y(tick)} y2={y(tick)} stroke="var(--border)" strokeDasharray={tick === 0 ? "3 4" : undefined} />
            <text x={x(tick)} y={plot.top + plot.height + 18} textAnchor="middle" fill="var(--muted-foreground)" fontSize="11">{tick}</text>
            <text x={plot.left - 12} y={y(tick) + 4} textAnchor="end" fill="var(--muted-foreground)" fontSize="11">{tick}</text>
          </g>
        ))}
        {samples.map((sample) => {
          const selected = sample.id === selectedSampleId;
          const cx = x(sample.x);
          const cy = y(sample.y);
          const common = { stroke: selected ? "var(--foreground)" : "var(--background)", strokeWidth: selected ? 2.4 : 1.2 };
          return sample.label === 0 ? (
            <circle key={sample.id} cx={cx} cy={cy} r={selected ? 5.5 : 4.3} fill="var(--data-blue)" className="cursor-pointer transition-opacity duration-150 hover:opacity-75 focus-visible:opacity-75 motion-reduce:transition-none" {...common} role="button" tabIndex={0} aria-label={`Select sample ${sample.id}, class zero`} onClick={() => onSelectSample(sample)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") onSelectSample(sample); }}>
              <title>{`Sample ${sample.id}: class 0, x₁ ${pretty(sample.x, 2)}, x₂ ${pretty(sample.y, 2)}`}</title>
            </circle>
          ) : (
            <rect key={sample.id} x={cx - (selected ? 5 : 4)} y={cy - (selected ? 5 : 4)} width={selected ? 10 : 8} height={selected ? 10 : 8} transform={`rotate(45 ${cx} ${cy})`} fill="var(--data-amber)" rx="1" className="cursor-pointer transition-opacity duration-150 hover:opacity-75 focus-visible:opacity-75 motion-reduce:transition-none" {...common} role="button" tabIndex={0} aria-label={`Select sample ${sample.id}, class one`} onClick={() => onSelectSample(sample)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") onSelectSample(sample); }}>
              <title>{`Sample ${sample.id}: class 1, x₁ ${pretty(sample.x, 2)}, x₂ ${pretty(sample.y, 2)}`}</title>
            </rect>
          );
        })}
        <line x1={plot.left} y1={plot.top + plot.height} x2={plot.left + plot.width} y2={plot.top + plot.height} stroke="var(--foreground)" />
        <line x1={plot.left} y1={plot.top} x2={plot.left} y2={plot.top + plot.height} stroke="var(--foreground)" />
        <text x={plot.left + plot.width / 2} y="354" textAnchor="middle" fill="var(--foreground)" fontSize="12">x₁ · first input feature</text>
        <text x="14" y={plot.top + plot.height / 2} textAnchor="middle" fill="var(--foreground)" fontSize="12" transform={`rotate(-90 14 ${plot.top + plot.height / 2})`}>x₂ · second input feature</text>
        {samples.length === 0 && <text x="307" y="165" textAnchor="middle" fill="var(--muted-foreground)" fontSize="14">Run training to generate the seeded sample set.</text>}
      </svg>
      <button type="button" onClick={exportFigureSvg} disabled={samples.length === 0 || !grid} className="mt-2 rounded border border-border px-2.5 py-1.5 text-xs hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50">Export figure SVG</button>
    </div>
  );
}

function LossPlot({ history }: { history: EpochSnapshot[] }) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  if (history.length < 2) {
    return <div className="flex h-44 items-center justify-center text-sm text-muted-foreground">Actual train and validation loss will appear as epochs finish.</div>;
  }
  const width = 560;
  const height = 190;
  const margins = { left: 44, right: 18, top: 14, bottom: 30 };
  const values = history.flatMap((snapshot) => [snapshot.train_loss, snapshot.validation_loss]);
  const maxLoss = Math.max(0.1, ...values) * 1.08;
  const px = (index: number) => margins.left + (index / (history.length - 1)) * (width - margins.left - margins.right);
  const py = (loss: number) => margins.top + (1 - loss / maxLoss) * (height - margins.top - margins.bottom);
  const pathFor = (key: "train_loss" | "validation_loss") => history.map((snapshot, index) => `${index === 0 ? "M" : "L"} ${px(index).toFixed(1)} ${py(snapshot[key]).toFixed(1)}`).join(" ");
  const inspectEpoch = (event: ReactPointerEvent<SVGSVGElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    if (bounds.width === 0) return;
    const svgX = ((event.clientX - bounds.left) / bounds.width) * width;
    const ratio = (svgX - margins.left) / (width - margins.left - margins.right);
    setHoverIndex(Math.max(0, Math.min(history.length - 1, Math.round(ratio * (history.length - 1)))));
  };
  const hovered = hoverIndex === null ? null : history[hoverIndex];
  const lastIndex = history.length - 1;
  return (
    <div className="overflow-x-auto">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Measured binary cross-entropy loss across completed epochs" className="mx-auto w-full min-w-[420px]" onPointerMove={inspectEpoch} onPointerLeave={() => setHoverIndex(null)}>
        <title>Training and validation binary cross-entropy</title>
        {[0, 0.5, 1].map((fraction) => {
          const guideY = margins.top + fraction * (height - margins.top - margins.bottom);
          return <g key={fraction}><line x1={margins.left} x2={width - margins.right} y1={guideY} y2={guideY} stroke="var(--border)" /><text x={margins.left - 8} y={guideY + 4} textAnchor="end" fill="var(--muted-foreground)" fontSize="10">{pretty(maxLoss * (1 - fraction), 2)}</text></g>;
        })}
        <path d={pathFor("train_loss")} fill="none" stroke="var(--data-blue)" strokeWidth="2.5" />
        <path d={pathFor("validation_loss")} fill="none" stroke="var(--data-amber)" strokeWidth="2.5" />
        <circle cx={px(lastIndex)} cy={py(history[lastIndex].train_loss)} r="3" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" pointerEvents="none" />
        <circle cx={px(lastIndex)} cy={py(history[lastIndex].validation_loss)} r="3" fill="var(--data-amber)" stroke="var(--background)" strokeWidth="1" pointerEvents="none" />
        {hovered && hoverIndex !== null && (
          <g pointerEvents="none">
            <line x1={px(hoverIndex)} x2={px(hoverIndex)} y1={margins.top} y2={height - margins.bottom} stroke="var(--border-strong)" strokeWidth="1" />
            <circle cx={px(hoverIndex)} cy={py(hovered.train_loss)} r="3.5" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1.5" />
            <circle cx={px(hoverIndex)} cy={py(hovered.validation_loss)} r="3.5" fill="var(--data-amber)" stroke="var(--background)" strokeWidth="1.5" />
          </g>
        )}
        <text x={margins.left} y={height - 5} fill="var(--muted-foreground)" fontSize="10">epoch 1</text>
        <text x={width - margins.right} y={height - 5} textAnchor="end" fill="var(--muted-foreground)" fontSize="10">epoch {history.at(-1)?.epoch}</text>
      </svg>
      <p className="mt-1 flex min-h-4 items-center justify-center gap-4 font-mono text-[11px] tabular-nums text-muted-foreground" aria-hidden={hovered ? undefined : true}>{hovered ? <>epoch {hovered.epoch} · train {pretty(hovered.train_loss)} · validation {pretty(hovered.validation_loss)}</> : null}</p>
      <div className="mt-1 flex justify-center gap-5 text-[11px]">
        <span className="flex items-center gap-1.5"><i className="h-2 w-2 rounded-full bg-[var(--data-blue)]" /> Training loss</span>
        <span className="flex items-center gap-1.5"><i className="h-2 w-2 rounded-full bg-[var(--data-amber)]" /> Validation loss</span>
      </div>
    </div>
  );
}

function RepresentationDebugger({
  analysis,
  selectedUnit,
  onSelectUnit,
  selectedSampleId,
  onSelectSample,
  epoch,
  trainingMetrics,
  batchSize,
  onExport,
  onExportRun,
  exportAvailable,
}: {
  analysis: ReturnType<typeof representationDebugger.analyzeRepresentations> | null;
  selectedUnit: number;
  onSelectUnit: (unit: number) => void;
  selectedSampleId: number | null;
  onSelectSample: (sampleId: number) => void;
  epoch: number | null;
  trainingMetrics: Pick<EpochSnapshot, "train_loss" | "validation_loss" | "train_accuracy" | "validation_accuracy"> | null;
  batchSize: number;
  onExport: () => void;
  onExportRun: () => void;
  exportAvailable: boolean;
}) {
  if (!analysis || epoch === null) {
    return <section className="border-t border-border pt-4" aria-labelledby="representation-title"><h2 id="representation-title" className="text-sm font-semibold">Representation debugger</h2><p className="mt-1 text-xs text-muted-foreground">Train the network to inspect activations, gradients and layer-wise class structure from a recorded checkpoint.</p></section>;
  }
  if (analysis.units.length === 0) {
    return <section className="border-t border-border pt-4" aria-labelledby="representation-title"><div className="flex flex-wrap items-center justify-between gap-3"><div><h2 id="representation-title" className="text-sm font-semibold">Representation debugger</h2><p className="mt-1 text-xs text-muted-foreground">No finite checkpoint activations are available to plot at epoch {epoch}.</p></div><span className="text-xs text-destructive">{analysis.non_finite_weight_count} non-finite weight(s) · {analysis.invalid_samples.length} invalid sample(s)</span></div></section>;
  }
  const activeUnit = Math.max(0, Math.min(selectedUnit, analysis.units.length - 1));
  const unit = analysis.units[activeUnit];
  const secondUnit = analysis.units.length > 1 ? (activeUnit + 1) % analysis.units.length : activeUnit;
  const histogramBins = 12;
  const histogram = Array.from({ length: histogramBins }, () => 0);
  for (const point of analysis.points) {
    const value = point.hidden_activation[activeUnit];
    const bin = Math.min(histogramBins - 1, Math.max(0, Math.floor(((value + 1) / 2) * histogramBins)));
    histogram[bin]++;
  }
  const maxBin = Math.max(1, ...histogram);
  const lossGap = trainingMetrics ? trainingMetrics.validation_loss - trainingMetrics.train_loss : null;
  const underfitSignal = Boolean(trainingMetrics && trainingMetrics.train_accuracy < 0.65 && trainingMetrics.validation_accuracy < 0.65);
  const overfitSignal = Boolean(trainingMetrics && lossGap !== null && lossGap > 0.2 && trainingMetrics.train_accuracy > trainingMetrics.validation_accuracy);
  const remediation = unit.saturation_rate >= 0.5
    ? "Compare with a 2× lower learning rate using the same seed and split; check whether saturation and held-out loss change. This is a test, not a guaranteed fix."
    : underfitSignal
      ? "Try a larger hidden layer or more epochs while keeping the seed and split fixed, then compare held-out loss."
      : overfitSignal
        ? "Try fewer epochs or a smaller hidden layer on this same split, then compare the held-out curve."
        : "No simple under/overfitting signal crossed the stated thresholds. Change one setting at a time and keep the seed and split fixed.";
  const parameterCount = 3 * analysis.units.length + 1;
  const fp32WeightBytes = parameterCount * 4;
  const batchActivationBytes = batchSize * (analysis.units.length + 3) * 4;
  const multiplyAccumulatesPerSample = 3 * analysis.units.length;
  const biasAddsPerSample = analysis.units.length + 1;
  const width = 460;
  const height = 210;
  const pointX = (value: number) => 38 + ((value + 1) / 2) * 390;
  const pointY = (value: number) => 18 + ((1 - value) / 2) * 155;
  const barWidth = 380 / histogramBins;
  return (
    <section className="border-t border-border pt-4" aria-labelledby="representation-title">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div><h2 id="representation-title" className="text-sm font-semibold">Representation debugger</h2><p className="mt-1 text-xs leading-5 text-muted-foreground">Actual tanh activations and analytic sample gradients, recomputed over {analysis.analyzed_count} samples from epoch {epoch}. This view uses the first two hidden units as axes; it is not PCA and may omit information in other units.</p></div>
        <div className="flex flex-wrap gap-2"><button type="button" disabled={!exportAvailable} onClick={onExportRun} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50">Export measured run JSON</button><button type="button" disabled={!exportAvailable} onClick={onExport} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50">Export PyTorch reference + checkpoint</button></div>
      </div>
      {(analysis.invalid_samples.length > 0 || analysis.non_finite_weight_count > 0 || (analysis.non_finite_result_count ?? 0) > 0) && (
        <p role="alert" className="mt-3 rounded border border-destructive/40 px-3 py-2 text-xs text-destructive">Input/checkpoint diagnostics: {analysis.invalid_samples.length} invalid sample(s), {analysis.non_finite_weight_count} non-finite weight(s), and {analysis.non_finite_result_count ?? 0} sample(s) with non-finite activations, gradients, or outputs. Invalid samples are excluded from summaries.</p>
      )}
      <div className="mt-4 grid gap-5 lg:grid-cols-2">
        <div>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold">Hidden representation</h3>
            <label className="text-xs text-muted-foreground">Histogram neuron
              <select aria-label="Histogram neuron" value={activeUnit} onChange={(event) => onSelectUnit(Number(event.target.value))} className="ml-2 rounded border border-border bg-card px-2 py-1 text-foreground">
                {analysis.units.map((item) => <option key={item.unit} value={item.unit}>h{item.unit + 1}</option>)}
              </select>
            </label>
          </div>
          <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`Actual hidden representation for ${analysis.analyzed_count} samples. Horizontal axis hidden unit 1, vertical axis hidden unit ${secondUnit + 1}.`} className="mt-2 w-full rounded border border-border bg-card">
            <title>Recorded sample positions after the tanh hidden layer</title>
            <desc>Every point comes from the selected epoch weights. Blue circles are class zero and amber diamonds are class one. The two axes are hidden neurons, not a PCA projection.</desc>
            <line x1="38" x2="428" y1="95.5" y2="95.5" stroke="var(--border)" />
            <line x1="233" x2="233" y1="18" y2="173" stroke="var(--border)" />
            {analysis.points.map((point) => {
              const cx = pointX(point.hidden_activation[0]);
              const cy = pointY(point.hidden_activation[secondUnit]);
              const selected = point.id === selectedSampleId;
              const selectWithKeyboard = (event: KeyboardEvent<SVGElement>) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onSelectSample(point.id);
                }
              };
              return point.label === 0
                ? <circle key={point.id} cx={cx} cy={cy} r={selected ? 5 : 4} fill="var(--data-blue)" className="cursor-pointer transition-opacity duration-150 hover:opacity-75 focus-visible:opacity-75 motion-reduce:transition-none" stroke={selected ? "var(--foreground)" : "var(--background)"} strokeWidth={selected ? 2 : 1} role="button" tabIndex={0} aria-label={`Select sample ${point.id}, class 0 in hidden representation`} onClick={() => onSelectSample(point.id)} onKeyDown={selectWithKeyboard}><title>{`Sample ${point.id}, class 0, h1 ${pretty(point.hidden_activation[0], 3)}, h${secondUnit + 1} ${pretty(point.hidden_activation[secondUnit], 3)}`}</title></circle>
                : <rect key={point.id} x={cx - (selected ? 4.5 : 3.5)} y={cy - (selected ? 4.5 : 3.5)} width={selected ? 9 : 7} height={selected ? 9 : 7} transform={`rotate(45 ${cx} ${cy})`} fill="var(--data-amber)" className="cursor-pointer transition-opacity duration-150 hover:opacity-75 focus-visible:opacity-75 motion-reduce:transition-none" stroke={selected ? "var(--foreground)" : "var(--background)"} strokeWidth={selected ? 2 : 1} role="button" tabIndex={0} aria-label={`Select sample ${point.id}, class 1 in hidden representation`} onClick={() => onSelectSample(point.id)} onKeyDown={selectWithKeyboard}><title>{`Sample ${point.id}, class 1, h1 ${pretty(point.hidden_activation[0], 3)}, h${secondUnit + 1} ${pretty(point.hidden_activation[secondUnit], 3)}`}</title></rect>;
            })}
            <text x="233" y="198" textAnchor="middle" fontSize="10" fill="var(--foreground)">hidden unit h1 · tanh output</text>
            <text x="12" y="95" textAnchor="middle" fontSize="10" fill="var(--foreground)" transform="rotate(-90 12 95)">h{secondUnit + 1} · tanh output</text>
          </svg>
          <div className="mt-2 flex gap-4 text-[11px] text-foreground"><span className="flex items-center gap-1.5"><i className="h-2 w-2 rounded-full bg-[var(--data-blue)]" aria-hidden="true" />Class 0</span><span className="flex items-center gap-1.5"><i className="h-2 w-2 rotate-45 bg-[var(--data-amber)]" aria-hidden="true" />Class 1</span><span className="text-muted-foreground">Blue circles / amber diamonds</span></div>
          <p className="mt-2 text-[11px] text-muted-foreground">Hidden-space class centroid distance: {analysis.class_separation ? pretty(analysis.class_separation.centroid_distance, 4) : "unavailable"} · centroid / pooled RMS-radius ratio: {analysis.class_separation?.ratio === null ? "undefined (zero within-class spread)" : analysis.class_separation ? pretty(analysis.class_separation.ratio, 4) : "unavailable"}. {analysis.class_separation?.definition}</p>
          <p className="mt-1 text-[10px] text-muted-foreground">Input audit: {analysis.analyzed_count}/{analysis.sample_count} finite two-feature samples · class 0: {analysis.class_counts?.[0] ?? 0} · class 1: {analysis.class_counts?.[1] ?? 0}.</p>
          <p className="mt-1 text-[10px] text-muted-foreground">Fit indicator: {underfitSignal ? "possible underfit: both accuracies below 65%" : overfitSignal ? `possible generalization gap: validation loss exceeds train loss by ${pretty(lossGap ?? 0, 3)}` : "no underfit/gap threshold crossed"}. Heuristics for this one small synthetic run; repeat seeds before drawing conclusions.</p>
        </div>
        <div>
          <h3 className="text-xs font-semibold">Activation distribution · h{activeUnit + 1} · epoch {epoch}</h3>
          <svg viewBox="0 0 460 210" role="img" aria-label={`Histogram of measured tanh activation values for hidden unit ${activeUnit + 1}`} className="mt-2 w-full rounded border border-border bg-card">
            <title>Activation histogram computed from the run&apos;s samples</title>
            <desc>Equal-width bins span tanh&apos;s possible output range from minus one to one. Counts are from the samples in this recorded run.</desc>
            {[0, 0.5, 1].map((fraction) => <line key={fraction} x1="38" x2="428" y1={173 - fraction * 145} y2={173 - fraction * 145} stroke="var(--border)" />)}
            {histogram.map((count, index) => {
              const barHeight = (count / maxBin) * 145;
              return <rect key={index} x={40 + index * barWidth} y={173 - barHeight} width={barWidth - 2} height={barHeight} rx={barHeight > 0 ? 2 : 0} fill="var(--data-blue)" opacity="0.76" className="transition-opacity duration-150 hover:opacity-100 motion-reduce:transition-none"><title>{`Activation bin ${index + 1}: ${count} samples`}</title></rect>;
            })}
            <text x="38" y="196" fontSize="10" fill="var(--foreground)">−1</text><text x="233" y="196" textAnchor="middle" fontSize="10" fill="var(--foreground)">0</text><text x="428" y="196" textAnchor="end" fontSize="10" fill="var(--foreground)">1</text>
          </svg>
          <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 text-[11px]">
            <div><dt className="text-muted-foreground">Mean ± population SD</dt><dd className="font-mono">{pretty(unit.mean, 4)} ± {pretty(unit.standard_deviation, 4)}</dd></div>
            <div><dt className="text-muted-foreground">Saturated |a| ≥ 0.95</dt><dd className="font-mono">{pretty(unit.saturation_rate * 100, 1)}%</dd></div>
            <div><dt className="text-muted-foreground">Low response |a| &lt; 0.05</dt><dd className="font-mono">{pretty(unit.low_response_rate * 100, 1)}%</dd></div>
            <div><dt className="text-muted-foreground">Class means · 0 / 1</dt><dd className="font-mono">{unit.class_mean.map((value) => value === null ? "—" : pretty(value, 3)).join(" / ")}</dd></div>
          </dl>
          <p className="mt-2 text-[10px] leading-4 text-muted-foreground">Thresholds are inspection heuristics. This network uses tanh; low-response is not labeled a dead ReLU. Gradient RMS is computed per sample for this checkpoint, not the optimizer&apos;s batch gradient.</p>
          <p className="mt-2 border-l-2 border-[var(--data-amber)] pl-2 text-[10px] leading-4 text-muted-foreground"><span className="font-semibold text-foreground">Reproducible next test: </span>{remediation}</p>
        </div>
      </div>
      <div className="mt-4 border-t border-border pt-3">
        <h3 className="text-xs font-semibold">Per-layer sample gradient norm · root mean square</h3>
        <div className="mt-2 grid gap-2 sm:grid-cols-2">
          {analysis.gradient_rms_by_layer.map((layer) => <div key={layer.layer} className="flex items-center gap-3 rounded border border-border px-3 py-2 text-xs"><span className="w-28 text-muted-foreground">{layer.label}</span><span className="font-mono">{pretty(layer.rms, 5)}</span><span className="ml-auto text-[10px] text-muted-foreground">max {pretty(layer.maximum, 5)}</span></div>)}
        </div>
      </div>
      <div className="mt-4 border-t border-border pt-3">
        <h3 className="text-xs font-semibold">Model cost estimate · explicit assumptions</h3>
        <dl className="mt-2 grid gap-x-4 gap-y-2 text-[11px] sm:grid-cols-2 lg:grid-cols-4">
          <div><dt className="text-muted-foreground">Trainable parameters</dt><dd className="font-mono">{parameterCount}</dd></div>
          <div><dt className="text-muted-foreground">FP32 weight storage</dt><dd className="font-mono">{fp32WeightBytes} bytes</dd></div>
          <div><dt className="text-muted-foreground">Dense forward arithmetic / sample</dt><dd className="font-mono">≈ {multiplyAccumulatesPerSample} MAC + {biasAddsPerSample} bias adds</dd></div>
          <div><dt className="text-muted-foreground">Batch activation values</dt><dd className="font-mono">≈ {batchActivationBytes} bytes</dd></div>
        </dl>
        <p className="mt-2 text-[10px] leading-4 text-muted-foreground">Estimate assumes 32-bit parameter and activation values and counts only dense layer weights/biases. Activation functions, gradients, optimizer slots, tensors retained by the framework and JavaScript overhead are excluded; this is not a measured device-memory report.</p>
      </div>
      <table className="sr-only"><caption>Computed hidden activations for the selected checkpoint</caption><thead><tr><th>Sample ID</th><th>Class</th>{analysis.units.map((item) => <th key={item.unit}>Hidden unit {item.unit + 1}</th>)}</tr></thead><tbody>{analysis.points.map((point) => <tr key={point.id}><td>{point.id}</td><td>{point.label}</td>{point.hidden_activation.map((value, index) => <td key={index}>{value}</td>)}</tr>)}</tbody></table>
    </section>
  );
}

function NetworkDiagram({ weights, sample }: { weights: LayerWeights[]; sample: Sample | null }) {
  const hiddenCount = weights[0]?.weights[1]?.values.length ?? 4;
  const inputWeights = weights[0]?.weights[0]?.values ?? [];
  const hiddenBias = weights[0]?.weights[1]?.values ?? [];
  const outputWeights = weights[1]?.weights[0]?.values ?? [];
  const outputBias = weights[1]?.weights[1]?.values[0] ?? 0;
  const inputY = [58, 126];
  const hiddenYs = Array.from({ length: hiddenCount }, (_, index) => 33 + index * (152 / Math.max(1, hiddenCount - 1)));
  const connection = (weight: number) => ({ stroke: weight >= 0 ? "var(--data-blue)" : "var(--data-amber)", opacity: 0.3 + Math.min(0.65, Math.abs(weight) * 0.45), width: 0.8 + Math.min(3.4, Math.abs(weight)) });
  return (
    <svg viewBox="0 0 310 210" role="img" aria-label={`${sample ? `Network for sample ${sample.id}` : "Neural network architecture"}: two inputs, ${hiddenCount} tanh hidden units, and one sigmoid output`} className="w-full">
      <title>{`Dense 2–${hiddenCount}–1 network. Edge color and width reflect the selected snapshot's actual weight.`}</title>
      {inputY.flatMap((yValue, inputIndex) => hiddenYs.map((hiddenY, unit) => {
        const weight = inputWeights[inputIndex * hiddenCount + unit] ?? 0;
        const style = connection(weight);
        return <line key={`in${inputIndex}-${unit}`} x1="48" y1={yValue} x2="181" y2={hiddenY + 15} stroke={style.stroke} strokeOpacity={style.opacity} strokeWidth={style.width}><title>{`${inputIndex === 0 ? "x₁" : "x₂"} → h${unit + 1} weight ${pretty(weight, 3)}`}</title></line>;
      }))}
      {hiddenYs.map((hiddenY, unit) => {
        const weight = outputWeights[unit] ?? 0;
        const style = connection(weight);
        return <line key={`out${unit}`} x1="211" y1={hiddenY + 15} x2="264" y2="92" stroke={style.stroke} strokeOpacity={style.opacity} strokeWidth={style.width}><title>{`h${unit + 1} → ŷ weight ${pretty(weight, 3)}`}</title></line>;
      })}
      {inputY.map((yValue, inputIndex) => <g key={`input${inputIndex}`}><circle cx="34" cy={yValue} r="13" fill="var(--card)" stroke="var(--border-strong)" strokeWidth="1.5" /><text x="34" y={yValue + 4} fontSize="11" textAnchor="middle" fill="var(--foreground)">{inputIndex === 0 ? (sample ? pretty(sample.x, 1) : "x₁") : (sample ? pretty(sample.y, 1) : "x₂")}</text></g>)}
      {hiddenYs.map((hiddenY, unit) => <g key={`hidden${unit}`}><circle cx="196" cy={hiddenY + 15} r="14" fill="var(--card)" stroke="var(--border-strong)" strokeWidth="1.5" /><text x="196" y={hiddenY + 19} fontSize="10" textAnchor="middle" fill="var(--foreground)">h{unit + 1}</text><title>{`Hidden unit ${unit + 1}, tanh activation, bias ${pretty(hiddenBias[unit] ?? 0, 3)}`}</title></g>)}
      <g><circle cx="278" cy="92" r="15" fill="var(--card)" stroke="var(--border-strong)" strokeWidth="1.5" /><text x="278" y="96" fontSize="10" textAnchor="middle" fill="var(--foreground)">ŷ</text><title>{`Sigmoid output; bias ${pretty(outputBias, 3)}`}</title></g>
      <text x="34" y="180" textAnchor="middle" fill="var(--muted-foreground)" fontSize="10">Inputs</text>
      <text x="196" y="180" textAnchor="middle" fill="var(--muted-foreground)" fontSize="10">tanh</text>
      <text x="278" y="180" textAnchor="middle" fill="var(--muted-foreground)" fontSize="10">sigmoid</text>
      <text x="155" y="202" textAnchor="middle" fill="var(--muted-foreground)" fontSize="9">Blue = positive weight · amber = negative weight</text>
    </svg>
  );
}

export function NeuralLab() {
  const [config, setConfig] = useState<TrainingConfig>(DEFAULT_CONFIG);
  const [status, setStatus] = useState<RunStatus>("idle");
  const [statusMessage, setStatusMessage] = useState("No run yet. Training is local and starts only when you press Run.");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [error, setError] = useState("");
  const [samples, setSamples] = useState<Sample[]>([]);
  const [trainCount, setTrainCount] = useState(0);
  const [validationCount, setValidationCount] = useState(0);
  const [history, setHistory] = useState<EpochSnapshot[]>([]);
  const [selectedEpoch, setSelectedEpoch] = useState<number | null>(null);
  const [activeSymbol, setActiveSymbol] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<"under60" | "60to90" | "over90" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const toggleSymbol = (symbol: string) => setActiveSymbol((current) => (current === symbol ? null : symbol));
  const equationHtml = useMemo(
    () => (lesson.math.equationTex ? katex.renderToString(lesson.math.equationTex, { throwOnError: false }) : null),
    [],
  );
  const [selectedSampleId, setSelectedSampleId] = useState<number | null>(null);
  const [selectedUnit, setSelectedUnit] = useState(0);
  const [comparisonActivation, setComparisonActivation] = useState<ActivationId>("relu");
  const [provenance, setProvenance] = useState<Provenance | null>(null);
  const [durationMs, setDurationMs] = useState<number | null>(null);
  const [finalResult, setFinalResult] = useState<FinalResult | null>(null);
  const [completedRunId, setCompletedRunId] = useState<string | null>(null);
  const [completedConfig, setCompletedConfig] = useState<TrainingConfig | null>(null);
  const estimateEngine = useMemo(() => new TensorFlowEngine(() => new Worker(new URL("./training.worker.ts", import.meta.url), {
    type: "module",
    name: "confluence-neural-training-estimate",
  })), []);
  const engineRef = useRef<TensorFlowEngine | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const runIdRef = useRef<string | null>(null);
  const computePhaseRef = useRef<"probing" | "executing" | null>(null);
  const running = status === "running" || status === "canceling";

  useEffect(() => {
    let current = true;
    const experiment = {
      moduleId: "neural-network",
      runId: "neural-estimate",
      attemptId: "neural-estimate",
      request: { config },
      preference: "local-only" as const,
    };
    void estimateEngine.estimate(experiment).then((estimate) => {
      if (current) setComputeEstimate(estimate);
    }).catch(() => {
      if (current) setComputeEstimate(null);
    });
    return () => { current = false; };
  }, [config, estimateEngine]);

  const stopWorker = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    engineRef.current = null;
    runIdRef.current = null;
    computePhaseRef.current = null;
  }, []);

  useEffect(() => () => stopWorker(), [stopWorker]);

  const startTraining = useCallback((event?: FormEvent) => {
    event?.preventDefault();
    stopWorker();
    setError("");
    setSamples([]);
    setHistory([]);
    setSelectedEpoch(null);
    setSelectedSampleId(null);
    setSelectedUnit(0);
    setFinalResult(null);
    setCompletedRunId(null);
    setCompletedConfig(null);
    setProvenance(null);
    setDurationMs(null);
    setTrainCount(0);
    setValidationCount(0);
    setStatus("running");
    setStatusMessage("Checking the TensorFlow.js CPU worker before training…");

    const runId = createLocalExperimentIdentity("run");
    const attemptId = createLocalExperimentIdentity("attempt");
    const controller = new AbortController();
    const engine = new TensorFlowEngine(() => new Worker(new URL("./training.worker.ts", import.meta.url), {
      type: "module",
      name: "confluence-neural-training",
    }));
    engineRef.current = engine;
    abortRef.current = controller;
    runIdRef.current = runId;
    computePhaseRef.current = "probing";

    void (async () => {
      try {
        await engine.probeRuntime(controller.signal);
        if (controller.signal.aborted || runIdRef.current !== runId) return;
        const experiment = {
          moduleId: "neural-network",
          runId,
          attemptId,
          request: { config },
          preference: "local-only" as const,
        };
        const registry = new ComputeEngineRegistry();
        registry.register(engine);
        const route = await registry.route(experiment, {
          javascript: true,
          worker: typeof Worker !== "undefined",
          webAssembly: typeof WebAssembly !== "undefined",
          pyodideProbePassed: false,
          tensorflowProbePassed: true,
        });
        if (route.engine !== engine) throw new Error(route.support.reason);
        const estimate = await engine.estimate(experiment);
        setComputeEstimate(estimate);
        setStatusMessage(`CPU worker ready. ${estimate.explanation} Training starts locally now.`);

        computePhaseRef.current = "executing";
        for await (const workerEvent of engine.execute(experiment, controller.signal)) {
          if (runIdRef.current !== runId) return;
          if (workerEvent.type === "started") {
            setStatusMessage("Training the seeded XOR network on the TensorFlow.js CPU backend.");
          } else if (workerEvent.type === "progress") {
            setStatusMessage(workerEvent.message);
          } else if (workerEvent.type === "checkpoint" && workerEvent.checkpoint_kind === "dataset") {
            const eventSamples = Array.isArray(workerEvent.payload.samples) ? workerEvent.payload.samples as Sample[] : [];
            const trainingIds = new Set(Array.isArray(workerEvent.payload.training_ids) ? workerEvent.payload.training_ids as number[] : []);
            const validationIds = new Set(Array.isArray(workerEvent.payload.validation_ids) ? workerEvent.payload.validation_ids as number[] : []);
            setSamples(eventSamples.map((sample) => ({
              ...sample,
              split: trainingIds.has(sample.id) ? "train" : validationIds.has(sample.id) ? "validation" : "unknown",
            })));
            setTrainCount(typeof workerEvent.payload.train_count === "number" ? workerEvent.payload.train_count : 0);
            setValidationCount(typeof workerEvent.payload.validation_count === "number" ? workerEvent.payload.validation_count : 0);
            if (eventSamples[0]) setSelectedSampleId(eventSamples[0].id);
          } else if (workerEvent.type === "checkpoint" && workerEvent.checkpoint_kind === "epoch") {
            const measuredSnapshot = workerEvent.payload.snapshot as EpochSnapshot | undefined;
            if (!measuredSnapshot) throw new Error("The TensorFlow.js worker omitted an epoch checkpoint.");
            const snapshot = { ...measuredSnapshot, decision_grid: workerEvent.payload.decision_grid as Float32Array | undefined };
            setHistory((current) => [...current, snapshot]);
            if (snapshot.decision_grid) setSelectedEpoch(snapshot.epoch);
            setStatusMessage(`Epoch ${snapshot.epoch} of ${config.epochs} · training loss ${pretty(snapshot.train_loss)} · validation loss ${pretty(snapshot.validation_loss)}.`);
          } else if (workerEvent.type === "result" && workerEvent.source === "TensorFlow.js Web Worker") {
            const result = workerEvent.result as unknown as FinalResult;
            setFinalResult(result);
            setProvenance(workerEvent.provenance);
            setCompletedRunId(runId);
            setCompletedConfig(config);
            setDurationMs(workerEvent.provenance.worker_elapsed_ms ?? result.duration_ms ?? null);
            setStatus("completed");
            setStatusMessage(`Completed ${config.epochs} epochs. The run and its checkpoints exist only in this tab's memory.`);
          } else if (workerEvent.type === "cancel_requested") {
            setStatus("canceling");
            setStatusMessage("Stop requested. The worker will finish its current batch, dispose tensors, then report cancellation.");
          } else if (workerEvent.type === "canceled") {
            setStatus("canceled");
            setStatusMessage("Training canceled at an epoch boundary; the worker released its tensors.");
          } else if (workerEvent.type === "error") {
            setError(workerEvent.message);
            setStatus("failed");
            setStatusMessage("Training stopped with an error. No result was recorded.");
          }
        }
      } catch (trainingError) {
        if (runIdRef.current !== runId || controller.signal.aborted) return;
        setError(trainingError instanceof Error ? trainingError.message : "The TensorFlow.js local run failed.");
        setStatus("failed");
        setStatusMessage("The local run stopped without a verified result. Retry the run or use the existing ML visualizer.");
      } finally {
        if (runIdRef.current === runId) {
          setStatus((current) => current === "canceling" ? "canceled" : current);
          setStatusMessage((current) => current.startsWith("Stop requested.") ? "Local setup or training was canceled; worker resources were released." : current);
          runIdRef.current = null;
          abortRef.current = null;
          engineRef.current = null;
          computePhaseRef.current = null;
        }
      }
    })();
  }, [config, stopWorker]);

  const cancelTraining = useCallback(() => {
    const runId = runIdRef.current;
    if (!runId || !engineRef.current || !abortRef.current) return;
    if (computePhaseRef.current === "executing") void engineRef.current.cancel(runId);
    else abortRef.current.abort();
    setStatus("canceling");
    setStatusMessage("Stop requested. The worker will finish its current batch, dispose tensors, then report cancellation.");
  }, []);

  const selectedSnapshot = useMemo(() => {
    if (history.length === 0) return null;
    if (selectedEpoch === null) return history.at(-1) ?? null;
    return history.find((snapshot) => snapshot.epoch === selectedEpoch) ?? history.at(-1) ?? null;
  }, [history, selectedEpoch]);
  const selectedSample = useMemo(() => samples.find((sample) => sample.id === selectedSampleId) ?? null, [samples, selectedSampleId]);
  const forwardPass = useMemo(() => {
    if (!selectedSnapshot || !selectedSample) return null;
    try { return inspection.inspectSample(selectedSnapshot.weights, selectedSample); } catch { return null; }
  }, [selectedSnapshot, selectedSample]);
  const activationSubstitution = useMemo(() => {
    if (!selectedSnapshot || !selectedSample) return null;
    try { return inspection.inspectActivationSubstitution(selectedSnapshot.weights, selectedSample, comparisonActivation); } catch { return null; }
  }, [comparisonActivation, selectedSnapshot, selectedSample]);
  const representation = useMemo(() => {
    if (!selectedSnapshot || samples.length === 0) return null;
    try { return representationDebugger.analyzeRepresentations(selectedSnapshot.weights, samples); } catch { return null; }
  }, [samples, selectedSnapshot]);
  const parameterCount = config.hiddenUnits * 3 + 1;
  const latest = history.at(-1) ?? null;
  const gridValues = selectedSnapshot?.decision_grid;

  const exportPyTorchReference = useCallback(() => {
    if (!selectedSnapshot || !representation || !latest || !completedConfig) return;
    const trainIds = samples.filter((sample) => sample.split === "train").map((sample) => sample.id);
    const validationIds = samples.filter((sample) => sample.split === "validation").map((sample) => sample.id);
    const predictions = new Map(representation.points.map((point) => [point.id, point.probability]));
    const source = representationDebugger.buildPyTorchReference({
      weights: selectedSnapshot.weights,
      samples,
      trainIds,
      validationIds,
      config: completedConfig,
      epoch: selectedSnapshot.epoch,
      metrics: {
        train_loss: selectedSnapshot.train_loss,
        validation_loss: selectedSnapshot.validation_loss,
        train_accuracy: selectedSnapshot.train_accuracy,
        validation_accuracy: selectedSnapshot.validation_accuracy,
      },
      predictions: samples.map((sample) => predictions.get(sample.id) ?? Number.NaN),
    });
    const url = URL.createObjectURL(new Blob([source], { type: "text/x-python;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `confluence-neural-epoch-${selectedSnapshot.epoch}.py`;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }, [completedConfig, latest, representation, samples, selectedSnapshot]);

  const exportMeasuredRun = useCallback(async () => {
    if (!selectedSnapshot || !finalResult || !provenance || !completedRunId || !completedConfig) return;
    try {
      const payload = {
        schema_version: 1,
        config: completedConfig,
        run: { started_at: provenance.started_at, selected_epoch: selectedSnapshot.epoch },
        dataset: {
          id: "seeded-xor",
          samples: samples.map(({ id, x, y, label, split }) => ({ id, x, y, label, split: split ?? "unknown" })),
        },
        checkpoint: {
          epoch: selectedSnapshot.epoch,
          weights: selectedSnapshot.weights,
          train_loss: selectedSnapshot.train_loss,
          validation_loss: selectedSnapshot.validation_loss,
          train_accuracy: selectedSnapshot.train_accuracy,
          validation_accuracy: selectedSnapshot.validation_accuracy,
        },
        training: {
          train_count: finalResult.train_count,
          validation_count: finalResult.validation_count,
          duration_ms: durationMs,
          runtime: finalResult.runtime,
        },
        trace: history.map(({ epoch, train_loss, validation_loss, train_accuracy, validation_accuracy }) => ({
          epoch, train_loss, validation_loss, train_accuracy, validation_accuracy,
        })),
      };
      const envelope = await createRunArtifactEnvelope({
        run_id: completedRunId,
        module_id: "neural-network",
        execution_mode: "live-local",
        created_at: new Date().toISOString(),
        engine_id: "TensorFlowEngine",
        config_field: "config",
        provenance: {
          engine: provenance.engine,
          mode: provenance.mode,
          version: provenance.version,
          backend: provenance.backend,
          started_at: provenance.started_at,
          seed: provenance.seed,
          ...(Number.isInteger(durationMs) && durationMs !== null ? { worker_elapsed_ms: Math.round(durationMs) } : {}),
        },
        payload,
      });
      const url = URL.createObjectURL(new Blob([JSON.stringify(envelope, null, 2)], { type: "application/json;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `confluence-neural-run-${completedRunId.slice(0, 8)}.json`;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
      setError("");
    } catch (exportError) {
      setError(exportError instanceof Error ? exportError.message : "The measured neural run could not be exported.");
    }
  }, [completedConfig, completedRunId, durationMs, finalResult, history, provenance, samples, selectedSnapshot]);

  const updateConfig = <K extends keyof TrainingConfig>(key: K, value: TrainingConfig[K]) => {
    setPredictionChecked(false);
    setConfig((current) => ({ ...current, [key]: value }));
  };
  const applyLessonPreset = (preset: LessonManifest["experiment"]["preset"]) => {
    if (running) return;
    setPredictionChecked(false);
    reset();
    setConfig((current) => ({ ...current, ...preset.values }) as TrainingConfig);
    setStatusMessage(`${preset.id} controls loaded and prior displayed run cleared. Press Run network to compute a new result.`);
  };
  const reset = () => {
    if (running) cancelTraining();
    stopWorker();
    setConfig(DEFAULT_CONFIG);
    setError("");
    setStatus("idle");
    setStatusMessage("Controls reset. No computation runs until you press Run.");
    setSamples([]);
    setHistory([]);
    setSelectedEpoch(null);
    setSelectedSampleId(null);
    setProvenance(null);
    setFinalResult(null);
    setCompletedRunId(null);
    setCompletedConfig(null);
    setDurationMs(null);
    setPredictionChecked(false);
  };

  return (
    <div className="min-h-dvh bg-background text-foreground">
      <AppNavbar />
      <main className="mx-auto w-full max-w-[1640px] px-4 py-5 md:px-7 md:py-8">
        <header className="mb-6 grid gap-5 border-b border-border pb-6 md:grid-cols-[minmax(0,1fr)_minmax(260px,440px)] md:items-end">
          <div>
            <div className="mb-3 flex flex-wrap items-center gap-2 text-[11px] font-medium uppercase tracking-[0.13em] text-muted-foreground">
              <span>Deep learning</span><span aria-hidden="true">/</span><span>Neural network lab</span>
              <span className="rounded-full border border-border px-2 py-0.5 text-[9px] tracking-[0.1em]">Live · local · CPU</span>
            </div>
            <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Give XOR a hidden layer.</h1>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground md:text-base">
              A single linear boundary cannot separate the diagonal XOR groups. Train a small nonlinear network, then inspect its actual weights, validation loss and sample-level gradients.
            </p>
          </div>
          <p className="border-l-2 border-foreground/20 pl-4 text-sm leading-6 text-muted-foreground">
            <strong className="font-medium text-foreground">One measured run, not a benchmark.</strong> The worker uses a seeded 80/20 stratified split. A single seed shows this run&apos;s behavior; it does not establish that one architecture or optimizer is generally better.
          </p>
        </header>

        <section className="mb-7 border-b border-border pb-6" aria-labelledby="lesson-title">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div><p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">Lesson · {lesson.version} · reviewed {lesson.reviewedOn}</p><h2 id="lesson-title" className="mt-1 text-xl font-semibold">{lesson.title}</h2></div>
            <span className="text-xs text-muted-foreground">{lesson.id}</span>
          </div>
          <div className="mt-4 grid gap-5 lg:grid-cols-3">
            <article><h3 className="text-sm font-semibold">The problem</h3><p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.context.problem} {lesson.context.whyItMatters}</p><p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">When used:</strong> {lesson.context.whenUsed}</p><p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Example:</strong> {lesson.context.example}</p></article>
            <article><h3 className="text-sm font-semibold">A new representation</h3><p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.intuition.story}</p><dl className="mt-2 space-y-1 text-xs">{lesson.intuition.inputs.map((entry) => <div key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.io?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><dt className="inline font-mono font-medium">{entry.label}: </dt><dd className="inline text-muted-foreground">{entry.description}</dd></div>)}{lesson.intuition.outputs.map((entry) => <div key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.io?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><dt className="inline font-mono font-medium">{entry.label}: </dt><dd className="inline text-muted-foreground">{entry.description}</dd></div>)}</dl><ul className="mt-2 space-y-1 text-xs text-muted-foreground">{lesson.intuition.visualEncoding.map((entry) => <li key={entry.label} className={activeSymbol && SYMBOL_TARGETS[activeSymbol]?.encoding?.includes(entry.label ?? "") ? "rounded bg-primary/10 px-1" : undefined}><strong className="text-foreground">{entry.label}:</strong> {entry.meaning}</li>)}</ul></article>
            <article id="lesson-experiment"><h3 className="text-sm font-semibold">Predict, then run</h3><p className="mt-1 text-sm leading-6 text-muted-foreground">{lesson.experiment.predictionPrompt}</p><p className="mt-2 text-xs leading-5 text-muted-foreground">{lesson.experiment.presetDescription}</p><button type="button" disabled={running} onClick={() => applyLessonPreset(lesson.experiment.preset)} className="mt-3 rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:opacity-50">Load {lesson.experiment.presetLabel}</button><a href="#experiment-controls" className="ml-3 text-xs underline underline-offset-4">Go to controls</a><div className="mt-3 border-t border-border pt-3" role="group" aria-label="Validation accuracy prediction"><p className="text-xs text-muted-foreground">Predict the final validation accuracy band for this run, then check against the measured latest epoch:</p><div className="mt-2 flex flex-wrap items-center gap-2">{([["under60", "under 60%"], ["60to90", "60–90%"], ["over90", "over 90%"]] as const).map(([option, label]) => (<button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-accent ${prediction === option ? "bg-primary/10" : ""}`}>{label}</button>))}<button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !latest} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button></div>{predictionChecked && latest && (prediction === (latest.validation_accuracy < 0.6 ? "under60" : latest.validation_accuracy <= 0.9 ? "60to90" : "over90") ? <p role="status" className="mt-2 text-xs">Correct: latest validation accuracy is {(latest.validation_accuracy * 100).toFixed(1)}% at epoch {latest.epoch}.</p> : <p role="status" className="mt-2 text-xs">Not this time: latest validation accuracy is {(latest.validation_accuracy * 100).toFixed(1)}% at epoch {latest.epoch}. Compare train vs validation gap before re-predicting.</p>)}{!latest && <p className="mt-2 text-xs text-muted-foreground">Run the network first — the check grades against a measured epoch, never an expectation.</p>}</div></article>
          </div>
          <details className="mt-4 border-t border-border pt-3">
            <summary className="cursor-pointer text-sm font-semibold">Training steps, math, evidence, and references</summary>
            <div className="mt-4 grid gap-6 lg:grid-cols-2">
              <div><h3 className="text-sm font-semibold">{lesson.steps.kind === "temporal" ? "Actual training sequence" : "Linked inspection"}</h3><p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.steps.description}</p><ol className="mt-3 space-y-2">{lesson.steps.items.map((step, index) => <li key={step.title} className="text-xs leading-5"><span className="font-semibold">{index + 1}. {step.title} — </span><span className="text-muted-foreground">{step.evidence} </span>{step.view && <a className="underline underline-offset-2" href={`#${step.view}`}>Inspect view</a>}</li>)}</ol>
                <h3 className="mt-5 text-sm font-semibold">Math for this network</h3>{equationHtml ? <div className="mt-2 overflow-x-auto rounded bg-muted/40 px-3 py-2 text-sm" role="math" aria-label={lesson.math.equation} dangerouslySetInnerHTML={{ __html: equationHtml }} /> : <p className="mt-2 overflow-x-auto rounded bg-muted/40 px-3 py-2 font-mono text-xs leading-6">{lesson.math.equation}</p>}<dl className="mt-2 grid gap-1 sm:grid-cols-2">{lesson.math.symbols.map((symbol) => {
                  const target = symbol.name ? SYMBOL_TARGETS[symbol.name] : undefined;
                  const isActive = activeSymbol === symbol.name;
                  const symbolControl = target?.anchor
                    ? <a href={target.anchor} className="font-mono font-medium underline decoration-dotted underline-offset-2">{symbol.name}</a>
                    : target
                      ? <button type="button" aria-pressed={isActive} onClick={() => toggleSymbol(symbol.name ?? "")} className={`font-mono font-medium underline decoration-dotted underline-offset-2 ${isActive ? "text-primary" : ""}`}>{symbol.name}</button>
                      : <span className="font-mono font-medium">{symbol.name}</span>;
                  return <div key={symbol.name} className={`text-xs ${isActive ? "rounded bg-primary/10 px-1" : ""}`}><dt className="inline">{symbolControl}: </dt><dd className="inline text-muted-foreground">{symbol.description}</dd></div>;
                })}</dl><p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Numeric example:</strong> {lesson.math.numericExample}</p><details className="mt-2 rounded-lg border border-border p-3"><summary className="cursor-pointer text-xs font-semibold">Derivation (expandable)</summary><p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.math.derivation}</p></details>
              </div>
              <div><h3 className="text-sm font-semibold">What to notice in your run</h3><p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.evidence.observation}</p>{latest ? <dl className="mt-2 grid grid-cols-2 gap-2 text-xs"><div className="rounded border border-border p-2"><dt className="text-muted-foreground">Train BCE · epoch {latest.epoch}</dt><dd className="mt-1 font-mono">{pretty(latest.train_loss)}</dd></div><div className="rounded border border-border p-2"><dt className="text-muted-foreground">Validation BCE · epoch {latest.epoch}</dt><dd className="mt-1 font-mono">{pretty(latest.validation_loss)}</dd></div><div className="rounded border border-border p-2"><dt className="text-muted-foreground">Train accuracy</dt><dd className="mt-1 font-mono">{(latest.train_accuracy * 100).toFixed(1)}%</dd></div><div className="rounded border border-border p-2"><dt className="text-muted-foreground">Validation accuracy</dt><dd className="mt-1 font-mono">{(latest.validation_accuracy * 100).toFixed(1)}%</dd></div></dl> : <p className="mt-2 rounded border border-border p-2 text-xs text-muted-foreground">No run evidence yet. Values will appear from the next completed epoch; no example result is substituted.</p>}<p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Limitations:</strong> {lesson.evidence.limitations}</p><p className="mt-2 text-xs leading-5 text-muted-foreground"><strong className="text-foreground">Provenance:</strong> {lesson.evidence.provenance}</p>
                <h3 className="mt-5 text-sm font-semibold">Professional inspection</h3><p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.inspection.description}</p><p className="mt-2 text-xs leading-5 text-muted-foreground">{lesson.references.methodology}</p>
              </div>
            </div>
            <div className="mt-5 border-t border-border pt-4"><h3 className="text-sm font-semibold">Try a contrast</h3><p className="mt-1 text-xs leading-5 text-muted-foreground">{lesson.challenge.prompt}</p><p className="mt-1 text-xs text-muted-foreground">{lesson.challenge.contrastingPresetDescription}</p><button type="button" disabled={running} onClick={() => applyLessonPreset(lesson.challenge.contrastingPreset)} className="mt-2 rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:opacity-50">Load {lesson.challenge.contrastingPresetLabel}</button><button type="button" disabled={running} onClick={reset} className="ml-2 mt-2 rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-accent disabled:opacity-50">{lesson.challenge.resetLabel}</button><ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">{lesson.challenge.actions.map((action) => <li key={action.label}><a className="underline underline-offset-2" href={`#${action.view}`}>{action.label}</a><span className="text-muted-foreground"> — {action.description}</span></li>)}</ul></div>
            <div className="mt-5 border-t border-border pt-4"><h3 className="text-sm font-semibold">References and content review</h3><ul className="mt-2 flex flex-wrap gap-x-5 gap-y-2 text-xs">{lesson.references.sources.map((source) => <li key={source.url}><a className="underline underline-offset-2" href={source.url} target="_blank" rel="noreferrer">{source.label}</a><span className="ml-1 text-muted-foreground">{source.description}</span></li>)}</ul><p className="mt-2 text-[11px] text-muted-foreground">{lesson.references.reviewNote}</p></div>
            <nav className="mt-4 border-t border-border pt-3" aria-label="Lesson links"><ul className="flex flex-wrap gap-x-4 gap-y-2 text-xs">{lesson.links.map((link) => <li key={link.view}><a className="underline underline-offset-2" href={`#${link.view}`}>{link.label}</a><span className="ml-1 text-muted-foreground">— {link.description}</span></li>)}</ul></nav>
          </details>
        </section>

        <div className="grid gap-5 xl:grid-cols-[270px_minmax(0,1fr)_330px]">
          <aside className="h-fit border-y border-border py-4 xl:border-y-0 xl:border-r xl:pr-5" aria-label="Training configuration">
            <form id="experiment-controls" onSubmit={startTraining} className="space-y-5">
              <div>
                <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">Experiment setup</p>
                <label className="mt-4 block text-sm font-medium" htmlFor="dataset">Dataset</label>
                <select id="dataset" value="xor" disabled className="mt-1.5 w-full rounded-md border border-border bg-card px-3 py-2 text-sm disabled:opacity-80">
                  <option value="xor">XOR · 160 generated points</option>
                </select>
                <p className="mt-1.5 text-xs leading-5 text-muted-foreground">Two features, two classes, generated from seed {config.seed}. No network request or upload is used by this lab.</p>
              </div>

              <div className="space-y-4">
                <label className="block text-sm">
                  <span className="flex justify-between font-medium"><span>Hidden units</span><span className="font-mono text-muted-foreground">{config.hiddenUnits}</span></span>
                  <input className="mt-2 w-full accent-foreground" type="range" min="2" max="16" step="1" value={config.hiddenUnits} disabled={running} onChange={(event) => updateConfig("hiddenUnits", Number(event.target.value))} />
                  <span className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span>2 units</span><span>16 units</span></span>
                </label>
                <label className="block text-sm">
                  <span className="flex justify-between font-medium"><span>Epochs</span><span className="font-mono text-muted-foreground">{config.epochs}</span></span>
                  <input className="mt-2 w-full accent-foreground" type="range" min="10" max="200" step="10" value={config.epochs} disabled={running} onChange={(event) => updateConfig("epochs", Number(event.target.value))} />
                  <span className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span>10</span><span>200</span></span>
                </label>
                <label className="block text-sm">
                  <span className="flex justify-between font-medium"><span>Learning rate</span><span className="font-mono text-muted-foreground">{config.learningRate.toFixed(3)}</span></span>
                  <input className="mt-2 w-full accent-foreground" type="range" min="0.001" max="0.3" step="0.001" value={config.learningRate} disabled={running} onChange={(event) => updateConfig("learningRate", Number(event.target.value))} />
                  <span className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span>0.001</span><span>0.3</span></span>
                </label>
                <label className="block text-sm">
                  <span className="font-medium">Optimizer</span>
                  <select value={config.optimizer} disabled={running} onChange={(event) => updateConfig("optimizer", event.target.value as TrainingConfig["optimizer"])} className="mt-1.5 w-full rounded-md border border-border bg-card px-3 py-2">
                    <option value="adam">Adam</option><option value="sgd">SGD</option>
                  </select>
                </label>
                <label className="block text-sm">
                  <span className="font-medium">Batch size</span>
                  <select value={config.batchSize} disabled={running} onChange={(event) => updateConfig("batchSize", Number(event.target.value))} className="mt-1.5 w-full rounded-md border border-border bg-card px-3 py-2">
                    {[8, 16, 32, 64].map((size) => <option value={size} key={size}>{size} samples</option>)}
                  </select>
                </label>
                <label className="block text-sm">
                  <span className="font-medium">Seed</span>
                  <input type="number" min="0" max="65535" step="1" value={config.seed} disabled={running} onChange={(event) => updateConfig("seed", Math.max(0, Math.min(65535, Number(event.target.value))))} className="mt-1.5 w-full rounded-md border border-border bg-card px-3 py-2 font-mono" />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button type="submit" disabled={running} className="rounded-md bg-primary px-3 py-2.5 text-sm font-semibold text-primary-foreground hover:opacity-90 disabled:opacity-50">{status === "completed" ? "Run again" : "Run network"}</button>
                {running ? <button type="button" onClick={cancelTraining} disabled={status === "canceling"} className="rounded-md border border-border px-3 py-2.5 text-sm font-medium hover:bg-accent disabled:opacity-50">{status === "canceling" ? "Stopping…" : "Stop run"}</button> : <button type="button" onClick={reset} className="rounded-md border border-border px-3 py-2.5 text-sm font-medium hover:bg-accent">Reset</button>}
              </div>
            </form>

            <div className="mt-6 border-t border-border pt-4">
              <p className="text-xs font-semibold uppercase tracking-[0.1em] text-muted-foreground">This network</p>
              <dl className="mt-2 divide-y divide-border text-xs">
                <div className="flex justify-between py-2"><dt>Shape</dt><dd className="font-mono">2 → {config.hiddenUnits} → 1</dd></div>
                <div className="flex justify-between py-2"><dt>Trainable parameters</dt><dd className="font-mono">{parameterCount}</dd></div>
                <div className="flex justify-between py-2"><dt>Activation / output</dt><dd className="font-mono">tanh / sigmoid</dd></div>
                <div className="flex justify-between py-2"><dt>Loss</dt><dd className="font-mono">binary cross-entropy</dd></div>
                <div className="flex justify-between py-2"><dt>Split</dt><dd className="font-mono">80 / 20 · stratified</dd></div>
              </dl>
            </div>
          </aside>

          <section className="min-w-0 space-y-5" aria-label="Live experiment views">
            <div id="learned-boundary" className="border-b border-border pb-4">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <div><h2 className="text-base font-semibold">Learned boundary</h2><p className="text-xs text-muted-foreground">Actual class-one probabilities from the selected TensorFlow.js weight snapshot.</p></div>
                <span className="rounded border border-border px-2 py-1 font-mono text-[10px] text-muted-foreground">{selectedSnapshot ? `epoch ${selectedSnapshot.epoch}` : "not trained"}</span>
              </div>
              <DecisionPlot samples={samples} grid={gridValues} selectedSampleId={selectedSampleId} onSelectSample={(sample) => setSelectedSampleId(sample.id)} />
              <div className="mt-1 flex flex-wrap items-center justify-center gap-5 text-[11px]">
                <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-full bg-[var(--data-blue)]" /> Class 0 · circle</span>
                <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rotate-45 bg-[var(--data-amber)]" /> Class 1 · diamond</span>
                <span className="text-muted-foreground">Surface tint shows predicted class and probability margin.</span>
              </div>
            </div>

            <div className="grid gap-4 border-b border-border pb-5 sm:grid-cols-2">
              <div id="loss-over-epochs"><h2 className="text-sm font-semibold">Loss over epochs</h2><p className="mb-2 text-xs text-muted-foreground">Binary cross-entropy computed separately on training and held-out validation samples.</p><LossPlot history={history} /></div>
              <div>
                <h2 className="text-sm font-semibold">Network weights</h2>
                <p className="mb-2 text-xs text-muted-foreground">Line sign and width encode actual snapshot weights. Choose a measured boundary checkpoint after training.</p>
                {history.filter((snapshot) => snapshot.decision_grid).length > 1 && !running && (
                  <label className="mb-1 flex items-center gap-2 text-xs text-muted-foreground">Inspect epoch
                    <select value={selectedSnapshot?.epoch ?? ""} onChange={(event) => setSelectedEpoch(Number(event.target.value))} className="rounded border border-border bg-card px-2 py-1 font-mono text-foreground">
                      {history.filter((snapshot) => snapshot.decision_grid).map((snapshot) => <option key={snapshot.epoch} value={snapshot.epoch}>{snapshot.epoch}</option>)}
                    </select>
                  </label>
                )}
                <NetworkDiagram weights={selectedSnapshot?.weights ?? []} sample={selectedSample} />
              </div>
            </div>

            <div id="representation-debugger"><RepresentationDebugger analysis={representation} selectedUnit={selectedUnit} onSelectUnit={setSelectedUnit} selectedSampleId={selectedSampleId} onSelectSample={setSelectedSampleId} epoch={selectedSnapshot?.epoch ?? null} trainingMetrics={selectedSnapshot} batchSize={completedConfig?.batchSize ?? config.batchSize} onExport={exportPyTorchReference} onExportRun={() => { void exportMeasuredRun(); }} exportAvailable={completedRunId !== null && completedConfig !== null} /></div>
            {completedRunId && completedConfig && selectedSnapshot && finalResult && provenance && <SaveGuestLabArtifactButton title="Neural network" buildEnvelope={async () => {
              const payload = { schema_version: 1, config: completedConfig, run: { started_at: provenance.started_at, selected_epoch: selectedSnapshot.epoch }, dataset: { id: "seeded-xor", samples: samples.map(({ id, x, y, label, split }) => ({ id, x, y, label, split: split ?? "unknown" })) }, checkpoint: { epoch: selectedSnapshot.epoch, weights: selectedSnapshot.weights, train_loss: selectedSnapshot.train_loss, validation_loss: selectedSnapshot.validation_loss, train_accuracy: selectedSnapshot.train_accuracy, validation_accuracy: selectedSnapshot.validation_accuracy }, training: { train_count: finalResult.train_count, validation_count: finalResult.validation_count, duration_ms: durationMs, runtime: finalResult.runtime }, trace: history.map(({ epoch, train_loss, validation_loss, train_accuracy, validation_accuracy }) => ({ epoch, train_loss, validation_loss, train_accuracy, validation_accuracy })) };
              return createRunArtifactEnvelope({ run_id: completedRunId, module_id: "neural-network", execution_mode: "live-local", created_at: provenance.started_at, engine_id: "TensorFlowEngine", config_field: "config", provenance: { engine: provenance.engine, mode: provenance.mode, version: provenance.version, backend: provenance.backend, started_at: provenance.started_at, seed: provenance.seed, ...(Number.isInteger(durationMs) && durationMs !== null ? { worker_elapsed_ms: Math.round(durationMs) } : {}) }, payload });
            }} />}

            <div className="grid gap-4 sm:grid-cols-2">
              <article className="border-l-2 border-[var(--data-blue)] pl-3">
                <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">Training set</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums">{latest ? `${(latest.train_accuracy * 100).toFixed(1)}%` : "—"}</p>
                <p className="text-xs text-muted-foreground">{trainCount} samples · loss {latest ? pretty(latest.train_loss) : "—"}</p>
              </article>
              <article className="border-l-2 border-[var(--data-amber)] pl-3">
                <p className="text-[11px] font-semibold uppercase tracking-[0.1em] text-muted-foreground">Held-out validation</p>
                <p className="mt-1 text-2xl font-semibold tabular-nums">{latest ? `${(latest.validation_accuracy * 100).toFixed(1)}%` : "—"}</p>
                <p className="text-xs text-muted-foreground">{validationCount} samples · loss {latest ? pretty(latest.validation_loss) : "—"}</p>
              </article>
            </div>

            <div className="border-t border-border pt-4">
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-muted-foreground">What the training step does</p>
              <p className="mt-2 max-w-3xl text-sm leading-6">For each mini-batch, TensorFlow.js runs the forward pass, differentiates binary cross-entropy with respect to every trainable weight, and applies the chosen optimizer. The validation set is never used for a weight update. The learned surface is generated by the trained model over a bounded 32 × 32 grid.</p>
              <p className="mt-2 font-mono text-xs text-muted-foreground">ŷ = sigmoid(W₂ · tanh(W₁x + b₁) + b₂) · BCE(y, ŷ) = −[y log ŷ + (1−y) log(1−ŷ)]</p>
            </div>
          </section>

          <aside id="sample-inspector" className="h-fit border-t border-border pt-4 xl:border-l xl:border-t-0 xl:pl-5" aria-label="Sample inspector">
            <h2 className="text-base font-semibold">Sample inspector</h2>
            <p className="mt-1 text-xs leading-5 text-muted-foreground">Follow one actual point through the selected snapshot. Click a point or choose it here.</p>
            <label htmlFor="sample-select" className="mt-4 block text-xs font-medium">Input sample</label>
            <select id="sample-select" disabled={samples.length === 0} value={selectedSampleId ?? ""} onChange={(event) => setSelectedSampleId(Number(event.target.value))} className="mt-1.5 w-full rounded-md border border-border bg-card px-3 py-2 text-sm">
              {samples.length === 0 ? <option value="">Run to generate samples</option> : samples.map((sample) => <option key={sample.id} value={sample.id}>#{sample.id} · class {sample.label} · {"split" in sample ? sample.split : "synthetic"}</option>)}
            </select>

            {selectedSample && forwardPass && selectedSnapshot ? (
              <div className="mt-4 space-y-4">
                <div className="grid grid-cols-2 gap-3 border-y border-border py-3 text-xs">
                  <div><p className="text-muted-foreground">Coordinates</p><p className="mt-1 font-mono">[{pretty(selectedSample.x, 3)}, {pretty(selectedSample.y, 3)}]</p></div>
                  <div><p className="text-muted-foreground">Target class</p><p className="mt-1 font-mono">{selectedSample.label}</p></div>
                  <div><p className="text-muted-foreground">Predicted P(class 1)</p><p className="mt-1 font-mono">{pretty(forwardPass.probability, 5)}</p></div>
                  <div><p className="text-muted-foreground">Sample BCE</p><p className="mt-1 font-mono">{pretty(forwardPass.loss, 5)}</p></div>
                </div>
                <div>
                  <p className="text-xs font-semibold">Forward values · epoch {selectedSnapshot.epoch}</p>
                  <div className="mt-2 space-y-1.5 font-mono text-[11px]">
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">input shape</span><span>[1, 2]</span></p>
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">hidden W₁ shape</span><span>[2, {config.hiddenUnits}]</span></p>
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">z₁ = xW₁ + b₁</span><span className="text-right">[{forwardPass.hiddenPreactivation.map((value) => pretty(value, 3)).join(", ")}]</span></p>
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">h = tanh(z₁)</span><span className="text-right">[{forwardPass.hiddenActivation.map((value) => pretty(value, 3)).join(", ")}]</span></p>
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">logit z₂</span><span>{pretty(forwardPass.logit, 5)}</span></p>
                    <p className="flex justify-between gap-2"><span className="text-muted-foreground">ŷ = sigmoid(z₂)</span><span>{pretty(forwardPass.probability, 5)}</span></p>
                  </div>
                </div>
                <div className="border-t border-border pt-3">
                  <p className="text-xs font-semibold">Backpropagation · one sample</p>
                  <p className="mt-1 text-[11px] leading-5 text-muted-foreground">Analytic chain rule for sigmoid + binary cross-entropy and tanh, checked against TensorFlow.js autodiff in the CPU reference test.</p>
                  <div className="mt-2 space-y-1 font-mono text-[11px]">
                    <p>dL/dz₂ = ŷ − y = {pretty(forwardPass.gradients.output_delta, 5)}</p>
                    <p>∥∇W₁,b₁∥₂ = {pretty(forwardPass.gradient_norms[0], 5)}</p>
                    <p>∥∇W₂,b₂∥₂ = {pretty(forwardPass.gradient_norms[1], 5)}</p>
                  </div>
                </div>
                {activationSubstitution && <section className="border-t border-border pt-3" aria-labelledby="activation-substitution-title">
                  <h3 id="activation-substitution-title" className="text-xs font-semibold">Activation substitution · frozen weights</h3>
                  <p className="mt-1 text-[11px] leading-5 text-muted-foreground">Recompute this sample with a different hidden activation while keeping the selected epoch&apos;s weights fixed. This is one forward-pass experiment, not retraining or a comparison of model quality.</p>
                  <label htmlFor="activation-substitution" className="mt-3 block text-[11px] font-medium">Hidden activation</label>
                  <select id="activation-substitution" value={comparisonActivation} onChange={(event) => setComparisonActivation(event.target.value as ActivationId)} className="mt-1 w-full rounded-md border border-border bg-card px-2 py-1.5 text-xs">
                    {Object.entries(inspection.ACTIVATION_VARIANTS).map(([id, option]) => <option key={id} value={id}>{option.label}</option>)}
                  </select>
                  <div className="mt-2 space-y-1 font-mono text-[10px]">
                    <p>h = {activationSubstitution.equation}</p>
                    <p>dh/dz = {activationSubstitution.derivative}</p>
                    <p>h(z₁) = [{activationSubstitution.values.map((value) => pretty(value, 3)).join(", ")}]</p>
                    <p>dh/dz₁ = [{activationSubstitution.derivatives.map((value) => pretty(value, 3)).join(", ")}]</p>
                    <p>Frozen-head probability = {pretty(activationSubstitution.probability, 5)}</p>
                  </div>
                  <p className="mt-2 text-[10px] leading-4 text-muted-foreground">The baseline network was trained with tanh and binary cross-entropy. Replacing tanh at inference changes its learned function; only this sample is evaluated. A fair activation comparison requires retraining each model on the same split and seed.</p>
                </section>}
                <div className="border-t border-border pt-3">
                  <p className="text-xs font-semibold">Parameters · {selectedSnapshot.epoch} epoch snapshot</p>
                  <div className="mt-2 space-y-2 text-[11px]">
                    {selectedSnapshot.weights.map((layer) => (
                      <div key={layer.name} className="border-b border-border pb-2">
                        <p className="font-medium">{layer.name}</p>
                        {layer.weights.map((weight, index) => <p key={index} className="mt-1 font-mono text-muted-foreground">{index === 0 ? "kernel" : "bias"} [{weight.shape.join("×")}] · {weight.values.length} values</p>)}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : <div className="mt-6 border-y border-border py-5 text-sm text-muted-foreground">Run the network to inspect its computed tensors and gradients.</div>}

            {finalResult && durationMs !== null && <p className="mt-4 text-[11px] text-muted-foreground">Worker time {durationMs.toFixed(0)} ms · backend {finalResult.runtime.backend} · seed {finalResult.runtime.seed}.</p>}
          </aside>
        </div>

        <section className="mt-6 border-t border-border pt-4" aria-label="Run status and provenance">
          <div role="status" aria-live="polite" aria-busy={running} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
            <span className={`h-2 w-2 rounded-full ${status === "running" ? "animate-pulse bg-[var(--data-blue)]" : status === "failed" ? "bg-destructive" : status === "completed" ? "bg-[var(--data-green)]" : "bg-muted-foreground"}`} aria-hidden="true" />
            <span className="font-medium">{status.toUpperCase()}</span>
            <span className="text-muted-foreground">{statusMessage}</span>
            {running && <span className="font-mono tabular-nums">{history.at(-1)?.epoch ?? 0}/{config.epochs} epochs</span>}
          </div>
          {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
          {provenance && <p className="mt-2 text-[10px] text-muted-foreground">Source: local worker · TensorFlow.js {provenance.version} · {provenance.backend} backend · seed {provenance.seed} · started {new Date(provenance.started_at).toLocaleTimeString()} · no upload or provider request from this lab.</p>}
          {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-xs text-destructive">{error}</p>}
        </section>

        <NeuralBuilderSection />

        <NeuralSequenceSection />

        {lesson.nextConcept && (
          <nav className="mt-8 border-t border-border pt-5" aria-label="Next concept">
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
