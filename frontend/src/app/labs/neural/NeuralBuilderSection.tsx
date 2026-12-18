"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import builderSpec from "./nn-builder-spec.cjs";
import type { BuilderLayerSpec } from "./nn-builder-spec.d.cts";
import type { BuilderOptimizerName, BuilderLrSchedule, BuilderGradientClip, BuilderNormalization, BuilderInitializer } from "./nn-builder-engine.d.cts";

type EpochMetric = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  learning_rate?: number;
  gradient_clip_fraction?: number;
};

type RaceEntry = {
  optimizer: string;
  diverged: boolean;
  stepsExecuted: number;
  history: EpochMetric[];
  final: EpochMetric | null;
};

type RaceResult = {
  results: RaceEntry[];
  winner: string | null;
  winningValidationLoss: number | null;
  train_count: number;
  validation_count: number;
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
};

const PARAMS_TEX = "\\sum_{\\ell}(n_{\\ell-1}n_\\ell+n_\\ell)";
const SCHEDULE_TEX = "\\eta_t=\\eta_0\\cdot0.95^{\\,t}\\ \\text{(exponential)},\\qquad \\eta_t=\\eta_0\\cdot0.5^{\\lfloor t/10\\rfloor}\\ \\text{(step)}";
const RACE_OPTIMIZERS = ["sgd", "momentum", "rmsprop", "adam", "adamw"] as const;
const RACE_COLORS: Record<string, string> = {
  sgd: "var(--data-blue)",
  momentum: "var(--data-purple)",
  rmsprop: "var(--data-green)",
  adam: "var(--data-amber)",
  adamw: "var(--data-red)",
};

function RaceChart({ results }: { results: RaceEntry[] }) {
  const [highlighted, setHighlighted] = useState<string | null>(null);
  const width = 520;
  const height = 200;
  const margins = { left: 40, right: 12, top: 10, bottom: 24 };
  const finiteValues = results.flatMap((entry) => entry.history.map((row) => row.validation_loss)).filter((v) => Number.isFinite(v));
  if (finiteValues.length < 2) return null;
  const maxEpoch = Math.max(...results.map((entry) => entry.history.length), 2);
  const maxLoss = Math.max(...finiteValues, 0.1) * 1.1;
  const px = (epoch: number) => margins.left + ((epoch - 1) / Math.max(maxEpoch - 1, 1)) * (width - margins.left - margins.right);
  const py = (value: number) => margins.top + (1 - Math.min(1, Math.max(0, value / maxLoss))) * (height - margins.top - margins.bottom);
  const pathFor = (entry: RaceEntry) => entry.history
    .filter((row) => Number.isFinite(row.validation_loss))
    .map((row, index) => `${index === 0 ? "M" : "L"} ${px(row.epoch).toFixed(1)} ${py(row.validation_loss).toFixed(1)}`)
    .join(" ");
  return (
    <figure aria-labelledby="race-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="race-title race-desc">
        <title id="race-title">Optimizer race validation loss trajectories</title>
        <desc id="race-desc">Validation loss per epoch for SGD, momentum, RMSProp, Adam and AdamW trained on identical data, splits, initial weights and budgets. Lines stop where a run diverged to non-finite loss.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        {[0, 0.5, 1].map((fraction) => {
          const guideY = margins.top + fraction * (height - margins.top - margins.bottom);
          return <g key={fraction}><line x1={margins.left} x2={width - margins.right} y1={guideY} y2={guideY} stroke="var(--border)" /><text x={margins.left - 6} y={guideY + 3} textAnchor="end" className="fill-muted-foreground" fontSize="9">{(maxLoss * (1 - fraction)).toFixed(2)}</text></g>;
        })}
        <line x1={margins.left} x2={width - margins.right} y1={height - margins.bottom} y2={height - margins.bottom} stroke="currentColor" strokeOpacity="0.35" />
        <text x={margins.left} y={height - 6} className="fill-muted-foreground" fontSize="10">epoch 1</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" className="fill-muted-foreground" fontSize="10">epoch {maxEpoch}</text>
        {results.map((entry) => {
          const color = RACE_COLORS[entry.optimizer] ?? "var(--foreground)";
          const lastFinite = [...entry.history].reverse().find((row) => Number.isFinite(row.validation_loss));
          return (
            <g key={entry.optimizer} style={{ opacity: highlighted === null || highlighted === entry.optimizer ? 1 : 0.15, transition: "opacity 150ms var(--ease-standard)" }}>
              <path d={pathFor(entry)} fill="none" stroke={color} strokeWidth="2"><title>{entry.diverged ? `${entry.optimizer} (diverged)` : entry.final ? `${entry.optimizer} final validation loss ${entry.final.validation_loss.toFixed(4)}` : entry.optimizer}</title></path>
              {lastFinite && <circle cx={px(lastFinite.epoch)} cy={py(lastFinite.validation_loss)} r="3" fill={color} stroke="var(--background)" strokeWidth="1" pointerEvents="none" />}
            </g>
          );
        })}
      </svg>
      <figcaption id="race-caption" className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-muted-foreground">
        {results.map((entry) => (
          <button key={entry.optimizer} type="button" aria-pressed={highlighted === entry.optimizer} onClick={() => setHighlighted((current) => (current === entry.optimizer ? null : entry.optimizer))} className={`inline-flex items-center rounded px-1 ${highlighted === entry.optimizer ? "bg-secondary text-foreground" : ""}`} onMouseEnter={() => setHighlighted(entry.optimizer)} onMouseLeave={() => setHighlighted(null)} onFocus={() => setHighlighted(entry.optimizer)} onBlur={() => setHighlighted(null)}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: RACE_COLORS[entry.optimizer] }} />{entry.optimizer}{entry.diverged ? " (diverged)" : ""}</button>
        ))}
      </figcaption>
    </figure>
  );
}

type BuilderResult = {
  train_count: number;
  validation_count: number;
  architecture: {
    shapes: Array<[number, number]>;
    paramCounts: number[];
    totalParams: number;
    memoryBytes: number;
  };
  layers: BuilderLayerSpec[];
  selected_forward: { probability: number; loss: number } | null;
  selected_gradient_norms: number[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
  final: EpochMetric | null;
};

const DEFAULT_LAYERS: BuilderLayerSpec[] = [
  { units: 8, activation: "tanh", dropout: 0 },
  { units: 4, activation: "relu", dropout: 0 },
];

function LossChart({ history }: { history: EpochMetric[] }) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [activeLine, setActiveLine] = useState<"train" | "validation" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "520");
    clone.setAttribute("height", "180");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "builder-loss-chart.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  if (history.length < 2) return null;
  const width = 520;
  const height = 180;
  const margins = { left: 36, right: 12, top: 10, bottom: 24 };
  const values = history.flatMap((row) => [row.train_loss, row.validation_loss]).filter((value) => Number.isFinite(value));
  const max = Math.max(...values, 0.1) * 1.1;
  const px = (index: number) => margins.left + (index / (history.length - 1)) * (width - margins.left - margins.right);
  const py = (value: number) => margins.top + (1 - Math.min(1, Math.max(0, value / max))) * (height - margins.top - margins.bottom);
  const pathFor = (key: "train_loss" | "validation_loss") =>
    history.map((row, index) => `${index === 0 ? "M" : "L"} ${px(index).toFixed(1)} ${py(row[key]).toFixed(1)}`).join(" ");
  return (
    <figure aria-labelledby="builder-loss-caption">
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="builder-loss-title builder-loss-desc" onPointerMove={(event) => { const bounds = event.currentTarget.getBoundingClientRect(); if (!bounds.width) return; const ratio = (((event.clientX - bounds.left) / bounds.width) * width - margins.left) / (width - margins.left - margins.right); setHoverIndex(Math.max(0, Math.min(history.length - 1, Math.round(ratio * (history.length - 1))))); }} onPointerLeave={() => setHoverIndex(null)}>
        <title id="builder-loss-title">Builder training loss over epochs</title>
        <desc id="builder-loss-desc">Train and validation binary cross-entropy per epoch for the architecture built above, trained live in a dedicated TensorFlow.js worker.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        {[0, 0.5, 1].map((fraction) => { const guideY = margins.top + fraction * (height - margins.top - margins.bottom); return <g key={fraction}><line x1={margins.left} x2={width - margins.right} y1={guideY} y2={guideY} stroke="var(--border)" /><text x={margins.left - 5} y={guideY + 3} textAnchor="end" className="fill-muted-foreground" fontSize="9">{(max * (1 - fraction)).toFixed(2)}</text></g>; })}
        <line x1={margins.left} x2={width - margins.right} y1={height - margins.bottom} y2={height - margins.bottom} stroke="currentColor" strokeOpacity="0.35" />
        <text x={margins.left} y={height - 6} className="fill-muted-foreground" fontSize="10">epoch 1</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" className="fill-muted-foreground" fontSize="10">epoch {history.at(-1)?.epoch}</text>
        <path d={pathFor("train_loss")} fill="none" stroke="var(--data-blue)" strokeWidth="2" opacity={activeLine === null || activeLine === "train" ? 1 : 0.15} />
        <path d={pathFor("validation_loss")} fill="none" stroke="var(--data-amber)" strokeWidth="2" opacity={activeLine === null || activeLine === "validation" ? 1 : 0.15} />
        <circle cx={px(history.length - 1)} cy={py(history.at(-1)?.train_loss ?? 0)} r="3" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1" pointerEvents="none" />
        <circle cx={px(history.length - 1)} cy={py(history.at(-1)?.validation_loss ?? 0)} r="3" fill="var(--data-amber)" stroke="var(--background)" strokeWidth="1" pointerEvents="none" />
        {hoverIndex !== null && history[hoverIndex] && (
          <g pointerEvents="none">
            <line x1={px(hoverIndex)} x2={px(hoverIndex)} y1={margins.top} y2={height - margins.bottom} stroke="var(--border-strong)" strokeWidth="1" />
            <circle cx={px(hoverIndex)} cy={py(history[hoverIndex].train_loss)} r="3.5" fill="var(--data-blue)" stroke="var(--background)" strokeWidth="1.5" />
            <circle cx={px(hoverIndex)} cy={py(history[hoverIndex].validation_loss)} r="3.5" fill="var(--data-amber)" stroke="var(--background)" strokeWidth="1.5" />
          </g>
        )}
      </svg>
      <p className="mt-1 flex min-h-4 items-center justify-center font-mono text-[11px] tabular-nums text-muted-foreground" aria-hidden={hoverIndex === null ? true : undefined}>{hoverIndex !== null && history[hoverIndex] ? <>epoch {history[hoverIndex].epoch} · train {history[hoverIndex].train_loss.toFixed(4)} · validation {history[hoverIndex].validation_loss.toFixed(4)}</> : null}</p>
      <figcaption id="builder-loss-caption" className="mt-2 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeLine === "train"} onClick={() => setActiveLine((current) => (current === "train" ? null : "train"))} className={`inline-flex items-center rounded px-1 ${activeLine === "train" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />train loss</button>
        <button type="button" aria-pressed={activeLine === "validation"} onClick={() => setActiveLine((current) => (current === "validation" ? null : "validation"))} className={`inline-flex items-center rounded px-1 ${activeLine === "validation" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-amber)" }} />validation loss</button>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
      </figcaption>
    </figure>
  );
}

export function NeuralBuilderSection() {
  const [layers, setLayers] = useState<BuilderLayerSpec[]>(DEFAULT_LAYERS);
  const [epochs, setEpochs] = useState(40);
  const [learningRate, setLearningRate] = useState(0.08);
  const [optimizer, setOptimizer] = useState<BuilderOptimizerName>("adam");
  const [lrSchedule, setLrSchedule] = useState<BuilderLrSchedule>("constant");
  const [normalization, setNormalization] = useState<BuilderNormalization>("none");
  const [initializer, setInitializer] = useState<BuilderInitializer>("glorotUniform");
  const [clipPreset, setClipPreset] = useState<string>("none");
  const gradientClip: BuilderGradientClip | null = clipPreset === "none"
    ? null
    : clipPreset === "value-0.5"
      ? { mode: "value", maxValue: 0.5 }
      : clipPreset === "value-0.1"
        ? { mode: "value", maxValue: 0.1 }
        : clipPreset === "norm-1"
          ? { mode: "globalNorm", maxNorm: 1 }
          : { mode: "globalNorm", maxNorm: 0.25 };
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [result, setResult] = useState<BuilderResult | null>(null);
  const [error, setError] = useState("");
  const [raceLive, setRaceLive] = useState<Record<string, EpochMetric[]>>({});
  const [raceResult, setRaceResult] = useState<RaceResult | null>(null);
  const [status, setStatus] = useState<string>("Idle — architecture is validated live before training.");
  const workerRef = useRef<Worker | null>(null);

  const validation = useMemo(() => builderSpec.validateArchitecture(layers), [layers]);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  useEffect(() => { setPredictionChecked(false); }, [layers, epochs, learningRate, optimizer, lrSchedule, normalization, initializer, clipPreset]);
  const equationHtml = useMemo(() => ({
    params: katex.renderToString(PARAMS_TEX, { throwOnError: false }),
    schedule: katex.renderToString(SCHEDULE_TEX, { throwOnError: false }),
  }), []);
  const actualAccuracyBand: "high" | "mid" | "low" | null = !result?.final ? null
    : result.final.validation_accuracy >= 0.9 ? "high" : result.final.validation_accuracy >= 0.6 ? "mid" : "low";
  const exportPython = () => {
    if (!validation.ok || !validation.summary) return;
    const lines = [
      "# Recompute architecture shapes and parameter counts in plain Python and compare.",
      `hidden_units = [${layers.map((layer) => layer.units).join(", ")}]`,
      "sizes = [2] + hidden_units + [1]",
      "shapes = list(zip(sizes, sizes[1:]))",
      "total = sum(frm * to + to for frm, to in shapes)",
      `print(f"shapes={shapes} (lesson validated: ${validation.summary.shapes.map(([from, to]) => `${from}x${to}`).join(", ")})")`,
      `print(f"total params recomputed={total} lesson computed: ${validation.summary.totalParams}")`,
      `print(f"float32 weight bytes recomputed={total * 4} lesson computed: {validation.summary.memoryBytes}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "builder-architecture-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  useEffect(() => () => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const updateLayer = (index: number, patch: Partial<BuilderLayerSpec>) => {
    setLayers((current) => current.map((layer, i) => (i === index ? { ...layer, ...patch } : layer)));
    setResult(null);
    setHistory([]);
  };

  const moveLayer = (index: number, direction: -1 | 1) => {
    const target = index + direction;
    if (target < 0 || target >= layers.length) return;
    setLayers((current) => {
      const next = [...current];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
    setResult(null);
    setHistory([]);
  };

  const train = () => {
    if (!validation.ok || running) return;
    workerRef.current?.terminate();
    const worker = new Worker(new URL("./builder.worker.ts", import.meta.url), { type: "module", name: "confluence-nn-builder" });
    workerRef.current = worker;
    setRunning(true);
    setHistory([]);
    setResult(null);
    setError("");
    setStatus("Training built architecture…");
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "epoch") {
        const snapshot = message.snapshot as EpochMetric;
        setHistory((current) => [...current, snapshot]);
        setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}% · lr ${snapshot.learning_rate !== undefined ? snapshot.learning_rate.toFixed(4) : "—"}${snapshot.gradient_clip_fraction !== undefined && snapshot.gradient_clip_fraction > 0 ? ` · clipped ${Math.round(snapshot.gradient_clip_fraction * 100)}% of steps` : ""}`);
      } else if (message.type === "result") {
        setResult(message.result as BuilderResult);
        setRunning(false);
        setStatus("Training completed in the dedicated TensorFlow.js worker.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "error") {
        setError(String(message.message ?? "Builder training failed."));
        setRunning(false);
        setStatus("Failed.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "canceled") {
        setRunning(false);
        setStatus("Training canceled at an epoch boundary.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setError("The builder worker failed to start.");
      setRunning(false);
      setStatus("Failed.");
    };
    worker.postMessage({
      type: "train",
      config: {
        layers,
        epochs,
        batchSize: 16,
        learningRate,
        optimizer,
        seed: 42,
        sampleCount: 160,
        lrSchedule,
        lrDecay: lrSchedule === "step" ? 0.5 : 0.95,
        lrStepEpochs: 10,
        gradientClip,
        normalization,
        initializer,
      },
    });
  };

  const cancel = () => {
    workerRef.current?.postMessage({ type: "cancel" });
  };

  const runRace = () => {
    if (!validation.ok || running) return;
    workerRef.current?.terminate();
    const worker = new Worker(new URL("./builder.worker.ts", import.meta.url), { type: "module", name: "confluence-nn-builder" });
    workerRef.current = worker;
    setRunning(true);
    setHistory([]);
    setResult(null);
    setRaceResult(null);
    setRaceLive({});
    setError("");
    setStatus("Racing SGD, momentum, RMSProp, Adam and AdamW under matched conditions (same data, split, initial weights and budgets)…");
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "optimizer-epoch") {
        const optimizerName = String(message.optimizer);
        const snapshot = message.snapshot as EpochMetric;
        setRaceLive((current) => ({
          ...current,
          [optimizerName]: [...(current[optimizerName] ?? []), snapshot],
        }));
        setStatus(`${optimizerName} · epoch ${snapshot.epoch}/${epochs} · validation loss ${Number.isFinite(snapshot.validation_loss) ? snapshot.validation_loss.toFixed(4) : "diverged"}`);
      } else if (message.type === "race-result") {
        setRaceResult(message.result as RaceResult);
        setRunning(false);
        setStatus("Optimizer race completed under matched conditions.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "error") {
        setError(String(message.message ?? "Optimizer race failed."));
        setRunning(false);
        setStatus("Failed.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "canceled") {
        setRunning(false);
        setStatus("Optimizer race canceled.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setError("The builder worker failed to start.");
      setRunning(false);
      setStatus("Failed.");
    };
    worker.postMessage({
      type: "race",
      config: {
        layers,
        epochs,
        batchSize: 16,
        learningRate,
        seed: 42,
        sampleCount: 160,
        lrSchedule,
        lrDecay: lrSchedule === "step" ? 0.5 : 0.95,
        lrStepEpochs: 10,
        gradientClip,
        normalization,
        initializer,
        optimizers: [...RACE_OPTIMIZERS],
      },
    });
  };

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="nn-builder-title">
      <h2 id="nn-builder-title" className="text-lg font-semibold">Architecture builder · small MLP on XOR</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Assemble your own bounded network: 1–4 hidden dense layers (2–32 units, tanh/relu/sigmoid/linear, optional dropout) between the 2 inputs and the fixed sigmoid output. Shapes and parameter counts are validated live from the same specification the TensorFlow.js worker trains — invalid architectures cannot start. Training runs in a dedicated local worker on the same seeded XOR fixture; dropout is active during training only (TensorFlow.js semantics). Optional batch/layer normalization (linear → norm → activation) and initializer choices are measured live too — try zeros initialization and watch every hidden unit stay identical (symmetry never breaks, accuracy sticks at chance).
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="builder-predict-title">
        <h3 id="builder-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the architecture and settings currently assembled, predict the final validation accuracy band: at least 90%, 60–90%, or under 60% on the seeded XOR holdout. The check grades against the measured final epoch. Changing any layer or training control resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Validation accuracy prediction">
          {([["high", "at least 90%"], ["mid", "60–90%"], ["low", "under 60%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result?.final} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result?.final && actualAccuracyBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualAccuracyBand
            ? `Correct: measured final validation accuracy is ${(result.final.validation_accuracy * 100).toFixed(1)}% (loss ${result.final.validation_loss.toFixed(4)}).`
            : `Not this time: measured final validation accuracy is ${(result.final.validation_accuracy * 100).toFixed(1)}%. Compare train vs validation curves — a widening gap points at capacity/regularization, a flat chance-level line at symmetry or optimization failure.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Assemble and validate</strong> — shapes and parameter counts update live; invalid stacks cannot train.</li>
          <li><strong className="text-foreground">2. Train or race</strong> — one optimizer run, or all five under matched conditions.</li>
          <li><strong className="text-foreground">3. Read the evidence</strong> — loss curves, gradient norms, and your prediction grade.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3">
          <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable): parameter counting, dropout scaling, schedules, and the zeros symmetry trap</summary>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">
            A dense layer from n<sub>in</sub> to n<sub>out</sub> units owns an n<sub>in</sub>×n<sub>out</sub> weight matrix plus one bias per output unit, so the whole stack costs <span role="math" aria-label="parameter count" dangerouslySetInnerHTML={{ __html: equationHtml.params }} /> — the live counter below is exactly this sum, and float32 weights cost 4 bytes each. Dropout here uses inverted scaling: activations are multiplied by a Bernoulli mask during training and divided by the keep probability (equivalently, scaled up during training in TensorFlow.js semantics) so the expected activation magnitude matches inference, where dropout is off. Learning-rate schedules decay the step size over epochs — <span role="math" aria-label="learning rate schedules" dangerouslySetInnerHTML={{ __html: equationHtml.schedule }} /> — trading early exploration for late fine convergence. Finally, zeros initialization is a symmetry trap: identical units receive identical gradients at every step, so they remain identical forever and the layer collapses to effectively one unit; accuracy sticks at chance no matter the depth. Random asymmetric initialization (Glorot/He/orthogonal) exists precisely to break that symmetry before the first gradient.
          </p>
        </details>
      </section>

      <div className="mt-4 space-y-3">
        {layers.map((layer, index) => (
          <div key={index} className="flex flex-wrap items-end gap-3 rounded-lg border border-border bg-card p-3">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Layer {index + 1} units</span><output className="font-mono">{layer.units}</output></span>
              <input aria-label={`Hidden layer ${index + 1} units`} type="range" min={builderSpec.MIN_UNITS} max={builderSpec.MAX_UNITS} step={1} value={layer.units} disabled={running} onChange={(event) => updateLayer(index, { units: Number(event.target.value) })} className="mt-2 w-36 accent-[var(--data-blue)]" />
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Activation</span>
              <select aria-label={`Hidden layer ${index + 1} activation`} value={layer.activation} disabled={running} onChange={(event) => updateLayer(index, { activation: event.target.value })} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                {builderSpec.ACTIVATIONS.map((activation) => <option key={activation} value={activation}>{activation}</option>)}
              </select>
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Dropout</span><output className="font-mono">{(layer.dropout ?? 0).toFixed(1)}</output></span>
              <input aria-label={`Hidden layer ${index + 1} dropout rate`} type="range" min={0} max={builderSpec.MAX_DROPOUT} step={0.1} value={layer.dropout ?? 0} disabled={running} onChange={(event) => updateLayer(index, { dropout: Number(event.target.value) })} className="mt-2 w-32 accent-[var(--data-blue)]" />
            </label>
            <button type="button" aria-label={`Move hidden layer ${index + 1} up`} disabled={running || index === 0} onClick={() => moveLayer(index, -1)} className="rounded-md border border-border px-2 py-1.5 text-xs disabled:opacity-40">
              ↑
            </button>
            <button type="button" aria-label={`Move hidden layer ${index + 1} down`} disabled={running || index === layers.length - 1} onClick={() => moveLayer(index, 1)} className="rounded-md border border-border px-2 py-1.5 text-xs disabled:opacity-40">
              ↓
            </button>
            <button type="button" aria-label={`Remove hidden layer ${index + 1}`} disabled={running || layers.length <= 1} onClick={() => { setLayers((current) => current.filter((_, i) => i !== index)); setResult(null); setHistory([]); }} className="rounded-md border border-border px-2 py-1.5 text-xs disabled:opacity-40">
              Remove
            </button>
          </div>
        ))}
        <div className="flex flex-wrap items-center gap-3">
          <button type="button" disabled={running || layers.length >= builderSpec.MAX_HIDDEN_LAYERS} onClick={() => { setLayers((current) => [...current, { units: 4, activation: "relu", dropout: 0 }]); setResult(null); setHistory([]); }} className="rounded-md border border-border px-3 py-2 text-sm hover:bg-secondary disabled:opacity-40">
            Add hidden layer
          </button>
          <span className="font-mono text-xs text-muted-foreground">→ sigmoid output (1)</span>
          {validation.ok && validation.summary && (
            <span className="text-xs text-muted-foreground">
              Shapes {validation.summary.shapes.map(([from, to]) => `${from}→${to}`).join(" · ")} · {validation.summary.totalParams} params · {(validation.summary.memoryBytes / 1024).toFixed(1)} KiB weights (float32) · <span role="math" aria-label="parameter count formula" dangerouslySetInnerHTML={{ __html: equationHtml.params }} />
            </span>
          )}
          <button type="button" onClick={exportPython} disabled={!validation.ok} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">Export Python</button>
        </div>
        {!validation.ok && (
          <ul className="list-disc space-y-1 pl-5 text-sm text-destructive" role="alert">
            {validation.errors.map((message) => <li key={message}>{message}</li>)}
          </ul>
        )}
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Epochs</span><output className="font-mono">{epochs}</output></span>
          <input aria-label="Builder epochs" type="range" min={10} max={200} step={5} value={epochs} disabled={running} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-2 w-36 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate</span><output className="font-mono">{learningRate.toFixed(2)}</output></span>
          <input aria-label="Builder learning rate" type="range" min={0.01} max={0.3} step={0.01} value={learningRate} disabled={running} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-2 w-36 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Optimizer</span>
          <select aria-label="Builder optimizer" value={optimizer} disabled={running} onChange={(event) => setOptimizer(event.target.value as BuilderOptimizerName)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {RACE_OPTIMIZERS.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">LR schedule</span>
          <select aria-label="Learning rate schedule" value={lrSchedule} disabled={running} onChange={(event) => setLrSchedule(event.target.value as BuilderLrSchedule)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="constant">constant</option>
            <option value="step">step (×0.5 / 10 ep)</option>
            <option value="exponential">exponential (×0.95/ep)</option>
            <option value="cosine">cosine anneal</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Normalization</span>
          <select aria-label="Normalization" value={normalization} disabled={running} onChange={(event) => setNormalization(event.target.value as BuilderNormalization)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="none">none</option>
            <option value="batch">batch norm</option>
            <option value="layer">layer norm</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Initializer</span>
          <select aria-label="Weight initializer" value={initializer} disabled={running} onChange={(event) => setInitializer(event.target.value as BuilderInitializer)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="glorotUniform">glorot uniform</option>
            <option value="heNormal">he normal</option>
            <option value="orthogonal">orthogonal</option>
            <option value="zeros">zeros (symmetry trap)</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Gradient clipping</span>
          <select aria-label="Gradient clipping" value={clipPreset} disabled={running} onChange={(event) => setClipPreset(event.target.value)} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="none">none</option>
            <option value="value-0.5">by value ±0.5</option>
            <option value="value-0.1">by value ±0.1</option>
            <option value="norm-1">global norm ≤ 1</option>
            <option value="norm-0.25">global norm ≤ 0.25</option>
          </select>
        </label>
        <button type="button" onClick={train} disabled={running || !validation.ok} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Training…" : "Train built architecture"}
        </button>
        <button type="button" onClick={runRace} disabled={running || !validation.ok} className="rounded-lg border border-border px-4 py-2 text-sm font-medium hover:bg-secondary disabled:opacity-40">
          Race all optimizers
        </button>
        <button type="button" onClick={cancel} disabled={!running} className="rounded-lg border border-border px-3 py-2 text-sm disabled:opacity-40">
          Cancel
        </button>
      </div>

      <p className="mt-3 text-xs text-muted-foreground" role="status" aria-live="polite">{status}</p>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      {history.length > 1 && (
        <div className="mt-4">
          <LossChart history={history} />
        </div>
      )}

      {result && (
        <div className="mt-4 grid gap-2 text-sm sm:grid-cols-3">
          <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final validation accuracy</span><p className="mt-1 font-mono text-lg">{result.final ? `${(result.final.validation_accuracy * 100).toFixed(1)}%` : "—"}</p></div>
          <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final validation loss</span><p className="mt-1 font-mono text-lg">{result.final ? result.final.validation_loss.toFixed(4) : "—"}</p></div>
          <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Parameters</span><p className="mt-1 font-mono text-lg">{result.architecture.totalParams}</p></div>
          <p className="text-xs text-muted-foreground sm:col-span-3">
            Live local computation in a dedicated TensorFlow.js worker (backend {result.runtime.backend}, seed {result.runtime.seed}) · train {result.train_count} / validation {result.validation_count} seeded XOR rows · gradient norms [{result.selected_gradient_norms.map((value) => value.toFixed(4)).join(", ")}]
            {result.selected_forward ? ` · selected-sample probability ${result.selected_forward.probability.toFixed(4)}` : " · per-sample forward inspection is 2-layer-only and omitted here"}
          </p>
        </div>
      )}

      {(Object.keys(raceLive).length > 0 || raceResult) && (
        <div className="mt-6 space-y-4">
          <h3 className="text-sm font-semibold">Matched-condition optimizer race</h3>
          <p className="text-xs text-muted-foreground">
            Same architecture, data, split, initial weights (seeded), epochs, LR schedule and clipping for every optimizer — only the update rule changes. AdamW is implemented locally because TensorFlow.js core ships no AdamW (decoupled weight decay 0.01). A single-seed ranking is descriptive, not evidence of general superiority.
          </p>
          <RaceChart results={raceResult?.results ?? Object.entries(raceLive).map(([optimizer, history]) => ({ optimizer, diverged: false, stepsExecuted: history.length, history, final: history.at(-1) ?? null }))} />
          {raceResult && (
            <div className="overflow-x-auto rounded-lg border border-border">
              <table className="w-full min-w-[520px] text-left text-sm">
                <caption className="sr-only">Optimizer race final validation metrics</caption>
                <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Optimizer</th><th className="px-3 py-2">Final validation loss</th><th className="px-3 py-2">Validation accuracy</th><th className="px-3 py-2">Steps</th></tr></thead>
                <tbody className="divide-y divide-border">
                  {raceResult.results.map((entry) => (
                    <tr key={entry.optimizer} className={entry.optimizer === raceResult.winner ? "bg-secondary/70" : undefined}>
                      <th scope="row" className="px-3 py-2 font-medium">{entry.optimizer}{entry.optimizer === raceResult.winner ? " · winner" : ""}</th>
                      <td className="px-3 py-2 font-mono">{entry.diverged ? "diverged" : entry.final ? entry.final.validation_loss.toFixed(4) : "—"}</td>
                      <td className="px-3 py-2 font-mono">{entry.final ? `${(entry.final.validation_accuracy * 100).toFixed(1)}%` : "—"}</td>
                      <td className="px-3 py-2 font-mono">{entry.stepsExecuted}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the builder subsection: KaTeX parameter/schedule formulas, accuracy-band prediction, step strip, expandable counting/dropout/symmetry derivation, chart legend highlighting, SVG + Python exports) · live computation uses only the current browser page. Sequence subsection below is a follow-up audit. Next in the lab sequence: the transformer microscope (<a className="underline underline-offset-2" href="/labs/transformer">/labs/transformer</a>).</p>
    </section>
  );
}
