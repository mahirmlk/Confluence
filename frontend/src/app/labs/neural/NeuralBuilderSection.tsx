"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import builderSpec from "./nn-builder-spec.cjs";
import type { BuilderLayerSpec } from "./nn-builder-spec.d.cts";

type EpochMetric = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
};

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
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="builder-loss-title builder-loss-desc">
        <title id="builder-loss-title">Builder training loss over epochs</title>
        <desc id="builder-loss-desc">Train and validation binary cross-entropy per epoch for the architecture built above, trained live in a dedicated TensorFlow.js worker.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <line x1={margins.left} x2={width - margins.right} y1={height - margins.bottom} y2={height - margins.bottom} stroke="currentColor" strokeOpacity="0.35" />
        <text x={margins.left} y={height - 6} className="fill-muted-foreground" fontSize="10">epoch 1</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" className="fill-muted-foreground" fontSize="10">epoch {history.at(-1)?.epoch}</text>
        <path d={pathFor("train_loss")} fill="none" stroke="#2563eb" strokeWidth="2" />
        <path d={pathFor("validation_loss")} fill="none" stroke="#d97706" strokeWidth="2" />
      </svg>
      <figcaption id="builder-loss-caption" className="mt-2 flex gap-4 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />train loss</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />validation loss</span>
      </figcaption>
    </figure>
  );
}

export function NeuralBuilderSection() {
  const [layers, setLayers] = useState<BuilderLayerSpec[]>(DEFAULT_LAYERS);
  const [epochs, setEpochs] = useState(40);
  const [learningRate, setLearningRate] = useState(0.08);
  const [optimizer, setOptimizer] = useState<"adam" | "sgd">("adam");
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [result, setResult] = useState<BuilderResult | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState<string>("Idle — architecture is validated live before training.");
  const workerRef = useRef<Worker | null>(null);

  const validation = useMemo(() => builderSpec.validateArchitecture(layers), [layers]);

  useEffect(() => () => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const updateLayer = (index: number, patch: Partial<BuilderLayerSpec>) => {
    setLayers((current) => current.map((layer, i) => (i === index ? { ...layer, ...patch } : layer)));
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
        setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}%`);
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
      },
    });
  };

  const cancel = () => {
    workerRef.current?.postMessage({ type: "cancel" });
  };

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="nn-builder-title">
      <h2 id="nn-builder-title" className="text-lg font-semibold">Architecture builder · small MLP on XOR</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Assemble your own bounded network: 1–4 hidden dense layers (2–32 units, tanh/relu/sigmoid/linear, optional dropout) between the 2 inputs and the fixed sigmoid output. Shapes and parameter counts are validated live from the same specification the TensorFlow.js worker trains — invalid architectures cannot start. Training runs in a dedicated local worker on the same seeded XOR fixture; dropout is active during training only (TensorFlow.js semantics).
      </p>

      <div className="mt-4 space-y-3">
        {layers.map((layer, index) => (
          <div key={index} className="flex flex-wrap items-end gap-3 rounded-lg border border-border bg-card p-3">
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Layer {index + 1} units</span><output className="font-mono">{layer.units}</output></span>
              <input aria-label={`Hidden layer ${index + 1} units`} type="range" min={builderSpec.MIN_UNITS} max={builderSpec.MAX_UNITS} step={1} value={layer.units} disabled={running} onChange={(event) => updateLayer(index, { units: Number(event.target.value) })} className="mt-2 w-36 accent-blue-600" />
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Activation</span>
              <select aria-label={`Hidden layer ${index + 1} activation`} value={layer.activation} disabled={running} onChange={(event) => updateLayer(index, { activation: event.target.value })} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                {builderSpec.ACTIVATIONS.map((activation) => <option key={activation} value={activation}>{activation}</option>)}
              </select>
            </label>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Dropout</span><output className="font-mono">{(layer.dropout ?? 0).toFixed(1)}</output></span>
              <input aria-label={`Hidden layer ${index + 1} dropout rate`} type="range" min={0} max={builderSpec.MAX_DROPOUT} step={0.1} value={layer.dropout ?? 0} disabled={running} onChange={(event) => updateLayer(index, { dropout: Number(event.target.value) })} className="mt-2 w-32 accent-blue-600" />
            </label>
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
              Shapes {validation.summary.shapes.map(([from, to]) => `${from}→${to}`).join(" · ")} · {validation.summary.totalParams} params · {(validation.summary.memoryBytes / 1024).toFixed(1)} KiB weights (float32)
            </span>
          )}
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
          <input aria-label="Builder epochs" type="range" min={10} max={200} step={5} value={epochs} disabled={running} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate</span><output className="font-mono">{learningRate.toFixed(2)}</output></span>
          <input aria-label="Builder learning rate" type="range" min={0.01} max={0.3} step={0.01} value={learningRate} disabled={running} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Optimizer</span>
          <select aria-label="Builder optimizer" value={optimizer} disabled={running} onChange={(event) => setOptimizer(event.target.value as "adam" | "sgd")} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="adam">Adam</option>
            <option value="sgd">SGD</option>
          </select>
        </label>
        <button type="button" onClick={train} disabled={running || !validation.ok} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Training…" : "Train built architecture"}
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
    </section>
  );
}
