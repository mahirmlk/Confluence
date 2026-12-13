"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

interface SegmentationSample {
  id: number;
  label: number;
  pixels: number[];
  mask: number[];
}

interface EpochMetric {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
  validation_iou: number;
  validation_dice: number;
}

interface SegmentationResult {
  train_count: number;
  validation_count: number;
  history: EpochMetric[];
  final_metrics: { pixelAccuracy: number; foregroundIoU: number; dice: number; tp: number; fp: number; fn: number };
  parameterCount: number;
  architecture: string;
  selected_sample: SegmentationSample;
  predicted_mask: number[][];
  predicted_probabilities: number[][];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

const BCE_TEX = "\\mathcal{L}=-\\frac{1}{N}\\sum_i\\left[y_i\\log p_i+(1-y_i)\\log(1-p_i)\\right]";
const FGIOU_TEX = "\\mathrm{IoU}_{\\mathrm{fg}}=\\frac{TP}{TP+FP+FN},\\qquad \\mathrm{Dice}=\\frac{2TP}{2TP+FP+FN}";

function FlatCanvas({ values, size = 96, label }: { values: number[]; size?: number; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, 16, 16);
    values.forEach((value, index) => {
      const shade = Math.round(255 - Math.max(0, Math.min(1, value)) * 215);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(index % 16, Math.floor(index / 16), 1, 1);
    });
  }, [values]);
  return <canvas ref={ref} width={16} height={16} style={{ width: size, height: size, imageRendering: "pixelated" }} aria-label={label} role="img" />;
}

function MaskGrid({ rows, title, positive = "#059669" }: { rows: number[][]; title: string; positive?: string }) {
  return (
    <figure>
      <figcaption className="text-xs font-semibold">{title}</figcaption>
      <div className="mt-1 inline-grid gap-px" style={{ gridTemplateColumns: "repeat(16, 8px)" }} role="img" aria-label={title}>
        {rows.flatMap((row, r) => row.map((v, c) => (
          <span key={`${r}-${c}`} className="block h-2 w-2" style={{ backgroundColor: v >= 0.5 ? positive : "rgba(148, 163, 184, 0.25)" }} />
        )))}
      </div>
    </figure>
  );
}

export function SegmentationSection() {
  const [epochs, setEpochs] = useState(12);
  const [learningRate, setLearningRate] = useState(0.01);
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [result, setResult] = useState<SegmentationResult | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Idle — trains a tiny encoder–decoder segmentation network live in a dedicated TensorFlow.js worker.");
  const workerRef = useRef<Worker | null>(null);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activePanel, setActivePanel] = useState<"input" | "truth" | "predicted" | "probabilities" | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [epochs, learningRate]);
  const equationHtml = useMemo(() => ({
    bce: katex.renderToString(BCE_TEX, { throwOnError: false }),
    iou: katex.renderToString(FGIOU_TEX, { throwOnError: false }),
  }), []);
  const actualIoUBand: "high" | "mid" | "low" | null = !result ? null
    : result.final_metrics.foregroundIoU >= 0.75 ? "high" : result.final_metrics.foregroundIoU >= 0.4 ? "mid" : "low";
  const exportPython = () => {
    if (!result) return;
    const flatMask = result.selected_sample.mask;
    const fmtGrid = (rows: number[][]) => `[${rows.map((row) => `[${row.map((value) => value.toFixed(4)).join(", ")}]`).join(", ")}]`;
    const lines = [
      "# Recompute the selected sample's mask metrics from its probabilities in plain Python.",
      `probabilities = ${fmtGrid(result.predicted_probabilities)}`,
      `truth = [${flatMask.join(", ")}]`,
      "flat_probs = [p for row in probabilities for p in row]",
      "pred = [1 if p >= 0.5 else 0 for p in flat_probs]",
      "tp = sum(1 for t, p in zip(truth, pred) if t == 1 and p == 1)",
      "fp = sum(1 for t, p in zip(truth, pred) if t == 0 and p == 1)",
      "fn = sum(1 for t, p in zip(truth, pred) if t == 1 and p == 0)",
      "iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None",
      "dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None",
      `print(f"selected-sample IoU={iou:.4f} Dice={dice:.4f} (TP={tp} FP={fp} FN={fn})")`,
      `print(f"lesson split-level foreground IoU={result.final_metrics.foregroundIoU:.4f} Dice={result.final_metrics.dice:.4f} (TP={result.final_metrics.tp} FP={result.final_metrics.fp} FN={result.final_metrics.fn} over the full validation split)")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "segmentation-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  useEffect(() => () => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const train = () => {
    if (running) return;
    workerRef.current?.terminate();
    const worker = new Worker(new URL("./segmentation.worker.ts", import.meta.url), { type: "module", name: "confluence-cv-segmentation" });
    workerRef.current = worker;
    setRunning(true);
    setHistory([]);
    setResult(null);
    setError("");
    setStatus("Training segmentation network…");
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "epoch") {
        const snapshot = message.snapshot as EpochMetric;
        setHistory((current) => [...current.slice(-60), snapshot]);
        setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation foreground IoU ${(snapshot.validation_iou * 100).toFixed(1)}% · Dice ${(snapshot.validation_dice * 100).toFixed(1)}%`);
      } else if (message.type === "result") {
        setResult(message.result as SegmentationResult);
        setRunning(false);
        setStatus("Segmentation training completed in the dedicated TensorFlow.js worker.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "error") {
        setError(String(message.message ?? "Segmentation training failed."));
        setRunning(false);
        setStatus("Failed.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "canceled") {
        setRunning(false);
        setStatus("Segmentation training canceled at an epoch/batch boundary.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setError("The segmentation worker failed to start.");
      setRunning(false);
      setStatus("Failed.");
    };
    worker.postMessage({
      type: "train",
      config: { sampleCount: 300, epochs, batchSize: 32, learningRate, filters1: 4, filters2: 8, seed: 42 },
    });
  };

  const finalMetric = result?.history.at(-1) ?? history.at(-1) ?? null;
  const probGrid = useMemo(
    () => (result ? result.predicted_probabilities : []),
    [result],
  );
  const gtRows = useMemo(() => {
    if (!result) return [];
    const rows: number[][] = [];
    for (let r = 0; r < 16; r += 1) rows.push(result.selected_sample.mask.slice(r * 16, r * 16 + 16));
    return rows;
  }, [result]);

  return (
    <section className="card" aria-labelledby="segmentation-model-title" style={{ marginTop: "1rem" }}>
      <h2 id="segmentation-model-title">Learned segmentation · tiny encoder–decoder on synthetic masks</h2>
      <p>
        The classical section above segments by fixed thresholding. Here a small encoder–decoder
        (conv → pool → bottleneck conv → transposed-conv upsampling → 1×1 sigmoid head; this TF.js build has no
        upsampling layer, so the decoder upsamples with a strided transposed convolution) is <strong>trained live</strong> on
        seeded 16×16 shapes with exact foreground masks. Pixel accuracy alone flatters (background dominates), so the headline metrics are
        foreground IoU and Dice on the untouched validation split. No pretrained weights or real images are involved.
      </p>
      <p className="mt-2 text-sm text-muted-foreground">Training minimizes per-pixel binary cross-entropy <span role="math" aria-label="binary cross entropy loss" dangerouslySetInnerHTML={{ __html: equationHtml.bce }} /> with the 1×1 sigmoid head; scoring thresholds p at 0.5 and reports <span role="math" aria-label="foreground IoU and Dice" dangerouslySetInnerHTML={{ __html: equationHtml.iou }} />.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="seg-predict-title">
        <h3 id="seg-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current epochs and learning rate, predict the final foreground-IoU band on the untouched validation split: at least 0.75, 0.4–0.75, or under 0.4. The check grades against the measured split-level foreground IoU. Changing epochs or learning rate resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Foreground IoU prediction">
          {([["high", "IoU ≥ 0.75"], ["mid", "IoU 0.4–0.75"], ["low", "IoU < 0.4"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualIoUBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualIoUBand
            ? `Correct: measured foreground IoU is ${(result.final_metrics.foregroundIoU * 100).toFixed(1)}% (Dice ${(result.final_metrics.dice * 100).toFixed(1)}%, pixel accuracy ${(result.final_metrics.pixelAccuracy * 100).toFixed(1)}%).`
            : `Not this time: measured foreground IoU is ${(result.final_metrics.foregroundIoU * 100).toFixed(1)}% despite pixel accuracy ${(result.final_metrics.pixelAccuracy * 100).toFixed(1)}%. Compare predicted vs ground-truth masks — FP/FN pixels are exactly where IoU is lost.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Train encoder–decoder</strong> — conv → pool → bottleneck → transposed-conv upsampling → sigmoid head.</li>
          <li><strong className="text-foreground">2. Threshold at p ≥ 0.5</strong> — probabilities become the predicted mask.</li>
          <li><strong className="text-foreground">3. Score foreground</strong> — IoU/Dice on the validation split; ignore flattering pixel accuracy.</li>
        </ol>
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Epochs</span><output className="font-mono">{epochs}</output></span>
          <input aria-label="Segmentation epochs" type="range" min={5} max={40} step={1} value={epochs} disabled={running} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate</span><output className="font-mono">{learningRate.toFixed(3)}</output></span>
          <input aria-label="Segmentation learning rate" type="range" min={0.001} max={0.05} step={0.001} value={learningRate} disabled={running} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <button type="button" onClick={train} disabled={running} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Training…" : "Train segmentation network"}
        </button>
        <button type="button" onClick={() => workerRef.current?.postMessage({ type: "cancel" })} disabled={!running} className="rounded-lg border border-border px-3 py-2 text-sm disabled:opacity-40">
          Cancel
        </button>
      </div>

      <p className="mt-3 text-xs text-muted-foreground" role="status" aria-live="polite">{status}</p>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      {result && (
        <div className="mt-4 space-y-4">
          <dl className="grid gap-2 text-sm sm:grid-cols-4">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Foreground IoU</dt><dd className="mt-1 font-mono text-lg">{(result.final_metrics.foregroundIoU * 100).toFixed(1)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Dice</dt><dd className="mt-1 font-mono text-lg">{(result.final_metrics.dice * 100).toFixed(1)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Pixel accuracy</dt><dd className="mt-1 font-mono text-lg">{(result.final_metrics.pixelAccuracy * 100).toFixed(1)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Parameters</dt><dd className="mt-1 font-mono text-lg">{result.parameterCount.toLocaleString()}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">
            Architecture: {result.architecture} · backend {result.runtime.backend} · seed {result.runtime.seed} · train {result.train_count} / validation {result.validation_count} ·
            final epoch IoU {finalMetric ? `${(finalMetric.validation_iou * 100).toFixed(1)}%` : "—"} (epoch 1: {result.history[0] ? `${(result.history[0].validation_iou * 100).toFixed(1)}%` : "—"})
          </p>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Mask panel highlighting and export">
            <span className="font-medium">Highlight panel:</span>
            {([["input", "input"], ["truth", "ground truth"], ["predicted", "predicted mask"], ["probabilities", "probabilities"]] as const).map(([panel, label]) => (
              <button key={panel} type="button" aria-pressed={activePanel === panel} onClick={() => setActivePanel((current) => (current === panel ? null : panel))} className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activePanel === panel ? "bg-secondary text-foreground" : ""}`}>{label}</button>
            ))}
            <button type="button" onClick={exportPython} className="rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary">Export Python</button>
          </div>
          <div className="flex flex-wrap gap-5">
            <figure style={activePanel !== null && activePanel !== "input" ? { opacity: 0.15 } : undefined}>
              <FlatCanvas values={result.selected_sample.pixels} label="Selected validation input image" />
              <figcaption className="mt-1 text-xs font-semibold">Input (validation)</figcaption>
            </figure>
            <div style={activePanel !== null && activePanel !== "truth" ? { opacity: 0.15 } : undefined}>
              <MaskGrid rows={gtRows} title="Ground-truth mask" />
            </div>
            <div style={activePanel !== null && activePanel !== "predicted" ? { opacity: 0.15 } : undefined}>
              <MaskGrid rows={result.predicted_mask} title="Predicted mask (p ≥ 0.5)" positive="#2563eb" />
            </div>
            <div style={activePanel !== null && activePanel !== "probabilities" ? { opacity: 0.15 } : undefined}>
              <MaskGrid rows={probGrid.map((row) => row.map((v) => (v >= 0.5 ? 1 : v * 0.4)))} title="Predicted probabilities (≥0.5 solid)" positive="#7c3aed" />
            </div>
          </div>
          <p className="text-xs text-muted-foreground">
            TP {result.final_metrics.tp} · FP {result.final_metrics.fp} · FN {result.final_metrics.fn} over the full validation split. Pixel accuracy is dominated by easy background; IoU/Dice on the foreground are the honest headline — compare epoch 1 in the status line to see the network actually learn the mask.
          </p>
          <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): per-pixel BCE from Bernoulli likelihood, and why accuracy flatters</summary>
            <p className="mt-2">
              Each pixel is a Bernoulli trial: the mask label yᵢ (0 or 1) is drawn with probability pᵢ from the sigmoid head, so its log-likelihood is yᵢ·log pᵢ + (1−yᵢ)·log(1−pᵢ). Negating and averaging over pixels gives exactly the loss above — minimizing it is maximum-likelihood fitting of every pixel independently, conditioned on the shared encoder–decoder features. Pixel accuracy then divides correct pixels by all 256 per image, most of which are easy background: a mask predicting all-background already scores the background fraction (often above 85% here) while its foreground IoU is 0. That is why IoU and Dice — which divide only by pixels where truth or prediction is foreground — are the headline metrics, and why they are linked: Dice = 2TP/(2TP+FP+FN) and IoU = TP/(TP+FP+FN) are the same counts reparametrized (Dice = 2·IoU/(1+IoU)), so reporting both never adds information, only a friendlier scale.
            </p>
          </details>
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the segmentation subsection: KaTeX BCE/IoU-Dice formulas, foreground-IoU prediction, step strip, expandable Bernoulli/accuracy derivation, panel highlighting, Python mask recompute) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#vit-title">vision transformer mechanics below</a> (follow-up audit).</p>
    </section>
  );
}
