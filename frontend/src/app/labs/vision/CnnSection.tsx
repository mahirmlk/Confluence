"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import {
  evaluateDetections,
  nonMaximumSuppression,
  type Detection,
} from "@confluence/vision-core/detection-core";

interface ShapeSample {
  id: number;
  label: number;
  pixels: number[];
}

interface EpochMetric {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
}

interface CnnResult {
  train_count: number;
  validation_count: number;
  history: EpochMetric[];
  confusion: number[][];
  final_accuracy: number;
  parameterCount: number;
  architecture: string;
  selected_sample: ShapeSample;
  feature_maps: number[][][];
  occlusion: { baseProbabilities: number[]; drops: number[][] };
  gradcam: { heatmap: number[][]; classIndex: number; classProbability: number; channelContributions: number[] };
  class_names: string[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
}

const CONV_TEX = "\\mathrm{conv}[y,x]=\\sum_{i,j}\\mathrm{image}[y+i,x+j]\\cdot K[i,j]";
const SOFTMAX_TEX = "\\hat{y}_c=\\frac{e^{z_c}}{\\sum_j e^{z_j}}";
const LOGIT_DECOMP_TEX = "z_c=\\sum_{k,i,j}W^{c}_{kij}\\,a_{kij}+b_c";

function ShapeCanvas({ sample, size = 64 }: { sample: ShapeSample; size?: number }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    sample.pixels.forEach((value, index) => {
      const x = index % 16;
      const y = Math.floor(index / 16);
      const shade = Math.round(255 - Math.max(0, Math.min(1, value)) * 215);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(x, y, 1, 1);
    });
  }, [sample]);
  return <canvas ref={ref} width={16} height={16} style={{ width: size, height: size, imageRendering: "pixelated" }} aria-label={`Synthetic shape, class ${sample.label}`} role="img" />;
}

function IntensityGrid({ values, title }: { values: number[][]; title: string }) {
  const max = Math.max(1e-9, ...values.flat().map(Math.abs));
  return (
    <figure>
      <figcaption className="text-xs font-semibold">{title} (max |v| {max.toFixed(2)})</figcaption>
      <div className="mt-1 inline-grid gap-px" style={{ gridTemplateColumns: `repeat(${values[0]?.length ?? 0}, 10px)` }} role="img" aria-label={title}>
        {values.flatMap((row, r) => row.map((v, c) => (
          <span
            key={`${r}-${c}`}
            title={`${v.toFixed(3)}`}
            className="block h-2.5 w-2.5"
            style={{ backgroundColor: `rgba(37, 99, 235, ${Math.min(1, Math.abs(v) / max)})` }}
          />
        )))}
      </div>
    </figure>
  );
}

export function CnnSection() {
  const [epochs, setEpochs] = useState(12);
  const [learningRate, setLearningRate] = useState(0.01);
  const [filters1, setFilters1] = useState(4);
  const [filters2, setFilters2] = useState(8);
  const [running, setRunning] = useState(false);
  const [datasetPreview, setDatasetPreview] = useState<ShapeSample[]>([]);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [result, setResult] = useState<CnnResult | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Idle — trains a small CNN live in a dedicated TensorFlow.js worker on seeded synthetic shapes.");
  const workerRef = useRef<Worker | null>(null);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeFilter, setActiveFilter] = useState<number | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [epochs, learningRate, filters1, filters2]);
  const equationHtml = useMemo(() => ({
    conv: katex.renderToString(CONV_TEX, { throwOnError: false }),
    softmax: katex.renderToString(SOFTMAX_TEX, { throwOnError: false }),
    decomp: katex.renderToString(LOGIT_DECOMP_TEX, { throwOnError: false }),
  }), []);
  const actualAccuracyBand: "high" | "mid" | "low" | null = !result ? null
    : result.final_accuracy >= 0.9 ? "high" : result.final_accuracy >= 0.6 ? "mid" : "low";
  const exportPython = () => {
    if (!result) return;
    const lines = [
      "# Verify the displayed CNN readouts in plain Python.",
      `confusion = [${result.confusion.map((row) => `[${row.join(", ")}]`).join(", ")}]`,
      `total = sum(sum(row) for row in confusion)`,
      `trace = sum(confusion[i][i] for i in range(len(confusion)))`,
      `print(f"accuracy from confusion = {trace / total:.4f} (lesson computed: {result.final_accuracy.toFixed(4)})")`,
      `channel_contributions = [${result.gradcam.channelContributions.map((value) => value.toFixed(4)).join(", ")}]`,
      `print(f"localization channel contributions sum={sum(channel_contributions):.4f} over {len(channel_contributions)} channels")`,
      `occlusion = [${result.occlusion.drops.map((row) => `[${row.map((value) => value.toFixed(4)).join(", ")}]`).join(", ")}]`,
      `flat = [v for row in occlusion for v in row]`,
      "print(f\"occlusion max drop={max(flat):.4f} min drop={min(flat):.4f} over {len(flat)} patches\")",
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "cnn-readouts-recompute.py";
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
    const worker = new Worker(new URL("./cnn.worker.ts", import.meta.url), { type: "module", name: "confluence-cv-cnn" });
    workerRef.current = worker;
    setRunning(true);
    setHistory([]);
    setResult(null);
    setDatasetPreview([]);
    setError("");
    setStatus("Training CNN on synthetic shapes…");
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "dataset") {
        setDatasetPreview(message.dataset as ShapeSample[]);
      } else if (message.type === "epoch") {
        const snapshot = message.snapshot as EpochMetric;
        setHistory((current) => [...current.slice(-60), snapshot]);
        setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}%`);
      } else if (message.type === "result") {
        setResult(message.result as CnnResult);
        setRunning(false);
        setStatus("CNN training completed in the dedicated TensorFlow.js worker.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "error") {
        setError(String(message.message ?? "CNN training failed."));
        setRunning(false);
        setStatus("Failed.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "canceled") {
        setRunning(false);
        setStatus("CNN training canceled at an epoch/batch boundary.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setError("The CNN worker failed to start.");
      setRunning(false);
      setStatus("Failed.");
    };
    worker.postMessage({
      type: "train",
      config: { sampleCount: 300, epochs, batchSize: 32, learningRate, filters1, filters2, seed: 42 },
    });
  };

  const finalMetric = result?.history.at(-1) ?? history.at(-1) ?? null;
  const dropMax = result ? Math.max(...result.occlusion.drops.flat().map(Math.abs), 1e-12) : 1;

  return (
    <section className="card" aria-labelledby="cnn-title" style={{ marginTop: "1rem" }}>
      <h2 id="cnn-title">Learned CNN · synthetic shape classification (live TensorFlow.js)</h2>
      <p>
        Above, kernels are fixed and hand-chosen. Here the filters are <strong>learned</strong>: a small CNN (conv → max-pool → conv → dense-softmax)
        trains in a dedicated worker on 300 seeded 16×16 synthetic images — horizontal bar, vertical bar, plus — with jittered position/size and pixel noise.
        Feature maps and the occlusion map below are computed from the trained network itself (least-confident validation sample, so occlusion has signal);
        Textbook Grad-CAM is not claimed for this flatten head — an exact logit-contribution localization map is shown instead (below); textbook Grad-CAM on a GAP-head twin follows in the next subsection. No pretrained weights or real photos are involved.
      </p>
      <p className="mt-2 text-sm text-muted-foreground">Each learned filter still slides as a cross-correlation — <span role="math" aria-label="convolution" dangerouslySetInnerHTML={{ __html: equationHtml.conv }} /> — and the dense head ends in <span role="math" aria-label="softmax" dangerouslySetInnerHTML={{ __html: equationHtml.softmax }} /> over the three shape classes.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="cnn-predict-title">
        <h3 id="cnn-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current epochs, learning rate, and filter counts, predict the final validation accuracy band: at least 90%, 60–90%, or under 60% on the seeded shape holdout. The check grades against the measured final accuracy. Changing any training control resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="CNN accuracy prediction">
          {([["high", "at least 90%"], ["mid", "60–90%"], ["low", "under 60%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !result} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && result && actualAccuracyBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualAccuracyBand
            ? `Correct: measured final validation accuracy is ${(result.final_accuracy * 100).toFixed(1)}% (${result.parameterCount.toLocaleString()} parameters).`
            : `Not this time: measured final validation accuracy is ${(result.final_accuracy * 100).toFixed(1)}%. Read the confusion matrix — the off-diagonal pattern shows which shapes the learned filters confused.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Train the convnet</strong> — learned filters on 300 seeded shape images.</li>
          <li><strong className="text-foreground">2. Read the confusion</strong> — accuracy, parameters, and per-class errors on the holdout.</li>
          <li><strong className="text-foreground">3. Inspect localization</strong> — exact logit contributions and occlusion drops, not textbook Grad-CAM.</li>
        </ol>
      </div>

      {datasetPreview.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-3" aria-label="Example training images by class">
          {datasetPreview.map((sample) => (
            <figure key={sample.id} className="text-center">
              <ShapeCanvas sample={sample} />
              <figcaption className="text-xs">class {sample.label}</figcaption>
            </figure>
          ))}
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Epochs</span><output className="font-mono">{epochs}</output></span>
          <input aria-label="CNN epochs" type="range" min={5} max={40} step={1} value={epochs} disabled={running} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate</span><output className="font-mono">{learningRate.toFixed(3)}</output></span>
          <input aria-label="CNN learning rate" type="range" min={0.001} max={0.05} step={0.001} value={learningRate} disabled={running} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Conv1 filters</span>
          <select aria-label="Conv1 filters" value={filters1} disabled={running} onChange={(event) => setFilters1(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[2, 4, 8, 16].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Conv2 filters</span>
          <select aria-label="Conv2 filters" value={filters2} disabled={running} onChange={(event) => setFilters2(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[4, 8, 16, 32].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <button type="button" onClick={train} disabled={running} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Training…" : "Train CNN"}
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
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Validation accuracy</dt><dd className="mt-1 font-mono text-lg">{(result.final_accuracy * 100).toFixed(1)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Parameters</dt><dd className="mt-1 font-mono text-lg">{result.parameterCount.toLocaleString()}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Train / validation</dt><dd className="mt-1 font-mono text-lg">{result.train_count} / {result.validation_count}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final val loss</dt><dd className="mt-1 font-mono text-lg">{finalMetric ? finalMetric.validation_loss.toFixed(4) : "—"}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">Architecture: {result.architecture} · backend {result.runtime.backend} · seed {result.runtime.seed} · classes: {result.class_names.join(" / ")}</p>
          <button type="button" onClick={exportPython} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-secondary">Export Python</button>

          <div className="overflow-x-auto rounded-lg border border-border">
            <table className="w-full min-w-[420px] text-left text-sm">
              <caption className="sr-only">Confusion matrix on the validation split (rows actual, columns predicted)</caption>
              <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Actual \\ predicted</th>{result.class_names.map((name) => <th key={name} className="px-3 py-2">{name}</th>)}</tr></thead>
              <tbody className="divide-y divide-border">
                {result.confusion.map((row, i) => (
                  <tr key={i}><th scope="row" className="px-3 py-2 font-medium">{result.class_names[i]}</th>{row.map((value, j) => <td key={j} className="px-3 py-2 font-mono">{value}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>

          <div>
            <h3 className="text-sm font-semibold">Conv1 feature maps — selected sample (class {result.selected_sample.label})</h3>
            <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Highlight a conv1 filter">
              <span className="font-medium">Highlight filter:</span>
              {result.feature_maps.slice(0, 4).map((_, f) => (
                <button key={f} type="button" aria-pressed={activeFilter === f} onClick={() => setActiveFilter((current) => (current === f ? null : f))} className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activeFilter === f ? "bg-secondary text-foreground" : ""}`}>filter {f + 1}</button>
              ))}
            </div>
            <div className="mt-2 flex flex-wrap gap-4">
              <ShapeCanvas sample={result.selected_sample} size={96} />
              {result.feature_maps.slice(0, 4).map((map, f) => (
                <div key={f} style={activeFilter !== null && activeFilter !== f ? { opacity: 0.15 } : undefined}>
                  <IntensityGrid values={map} title={`filter ${f + 1} (ReLU)`} />
                </div>
              ))}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">Measured activations from the trained first convolution (before pooling), applied directly — shapes here are learned edge/bar detectors, not the fixed kernels above.</p>
          </div>

          <div>
            <h3 className="text-sm font-semibold">Localization map · logit contributions from conv2 (8×8, max-normalized)</h3>
            <p className="mb-2 text-xs text-muted-foreground">
              Exact additive decomposition of the predicted-class logit over conv2 activations (gradient×activation for this flatten head — textbook Grad-CAM GAP pooling degenerates here because per-position head weights cancel under channel averaging; verified during development): <span role="math" aria-label="logit decomposition" dangerouslySetInnerHTML={{ __html: equationHtml.decomp }} />. Class {result.gradcam.classIndex} at p={result.gradcam.classProbability.toFixed(3)}; channel contributions: [{result.gradcam.channelContributions.map((v) => v.toFixed(2)).join(", ")}].
            </p>
            <details className="mb-2 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
              <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why the flatten-head decomposition is exact, and why Grad-CAM would mislead here</summary>
              <p className="mt-2">
                After conv2 the head is a flatten → dense map, so the predicted-class logit is literally a weighted sum of conv2 activations plus a bias: z_c = Σ W·a + b_c. Each term W^c_kij·a_kij is therefore an exact additive share of the logit (summing all terms returns z_c−b_c), and the displayed map is that share per spatial position after ReLU keeps only positive evidence. Textbook Grad-CAM instead averages gradients over spatial positions into one weight per channel (global average pooling) — harmless for GAP heads, but here each position has its own dense weights, so averaging cancels opposing signs and the resulting map need not sum to anything meaningful. Occlusion is the honest cross-check: masking a 4×4 patch and measuring the true-class probability drop shows causal sensitivity, though saturated confidence (≈1.00) can hide drops for patches that matter — sensitivity is evidence about the function, never proof of internal reasons.
              </p>
            </details>
            <div className="inline-grid gap-1" style={{ gridTemplateColumns: `repeat(${result.gradcam.heatmap[0]?.length ?? 8}, 22px)` }} role="img" aria-label={`Localization heatmap: ${result.gradcam.heatmap.flat().map((v) => v.toFixed(2)).join(", ")}`}>
              {result.gradcam.heatmap.flatMap((row, r) => row.map((v, c) => (
                <span
                  key={`${r}-${c}`}
                  className="flex h-[22px] w-[22px] items-center justify-center rounded-sm font-mono text-[9px]"
                  style={{ backgroundColor: `rgba(220, 38, 38, ${0.08 + v * 0.75})`, color: v > 0.55 ? "#fff" : "inherit" }}
                  title={`cell r${r} c${c}: ${v.toFixed(3)}`}
                >
                  {v.toFixed(1)}
                </span>
              )))}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">Positive contributions only (ReLU). Where the map concentrates tells you which spatial evidence the logit actually used — including context the shape does not cover.</p>
          </div>

          <div>
            <h3 className="text-sm font-semibold">Occlusion sensitivity (4×4 patches, true-class probability drop)</h3>
            <div className="mt-2 inline-grid gap-1" style={{ gridTemplateColumns: "repeat(4, 44px)" }} role="img" aria-label={`Occlusion drops per patch: ${result.occlusion.drops.flat().map((v) => v.toFixed(2)).join(", ")}`}>
              {result.occlusion.drops.flatMap((row, r) => row.map((drop, c) => (
                <span
                  key={`${r}-${c}`}
                  className="flex h-11 items-center justify-center rounded font-mono text-[11px]"
                  style={{ backgroundColor: `rgba(220, 38, 38, ${Math.min(1, Math.abs(drop) / dropMax) * 0.75})` }}
                  title={`patch r${r} c${c}: drop ${drop.toFixed(3)}`}
                >
                  {drop.toFixed(2)}
                </span>
              )))}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              Base probabilities: [{result.occlusion.baseProbabilities.map((p) => p.toFixed(3)).join(", ")}]. Saturated confidence (≈1.00) makes drops near zero even when the patch matters — try fewer epochs for a less saturated model. Occlusion shows sensitivity, not proof of the network&apos;s internal reasons.
            </p>
          </div>
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the CNN subsection: KaTeX convolution/softmax/logit-decomposition formulas, accuracy-band prediction, step strip, expandable exact-decomposition derivation, filter highlighting, Python readout check) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#detection-title">detection geometry below</a> (follow-up audit).</p>
    </section>
  );
}

const IOU_TEX = "\\mathrm{IoU}(A,B)=\\frac{|A\\cap B|}{|A\\cup B|}";
const PR_TEX = "\\mathrm{Precision}=\\frac{TP}{TP+FP},\\qquad \\mathrm{Recall}=\\frac{TP}{TP+FN}";

const GROUND_TRUTH = [
  { x: 10, y: 12, width: 28, height: 20, label: "bar" },
  { x: 58, y: 40, width: 30, height: 24, label: "plus" },
];

const RAW_PREDICTIONS: Detection[] = [
  { x: 11, y: 13, width: 27, height: 19, score: 0.92, label: "bar" },
  { x: 13, y: 15, width: 26, height: 18, score: 0.71, label: "bar" },
  { x: 57, y: 41, width: 31, height: 23, score: 0.88, label: "plus" },
  { x: 20, y: 55, width: 18, height: 14, score: 0.64, label: "bar" },
  { x: 60, y: 38, width: 28, height: 25, score: 0.45, label: "plus" },
  { x: 72, y: 8, width: 16, height: 16, score: 0.81, label: "bar" },
];

export function DetectionSection() {
  const [scoreThreshold, setScoreThreshold] = useState(0.5);
  const kept = nonMaximumSuppression(RAW_PREDICTIONS, { iouThreshold: 0.5, scoreThreshold });
  const metrics = evaluateDetections(GROUND_TRUTH, kept, { iouThreshold: 0.5 });
  const keptSet = new Set(kept.map((d) => `${d.x},${d.y},${d.score}`));
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | "unavailable" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<"kept" | "suppressed" | "truth" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [scoreThreshold]);
  const equationHtml = useMemo(() => ({
    iou: katex.renderToString(IOU_TEX, { throwOnError: false }),
    pr: katex.renderToString(PR_TEX, { throwOnError: false }),
  }), []);
  const actualPrecisionBand: "high" | "mid" | "low" | "unavailable" = metrics.precision === null ? "unavailable"
    : metrics.precision >= 0.75 ? "high" : metrics.precision >= 0.4 ? "mid" : "low";
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "100");
    clone.setAttribute("height", "80");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "detection-fixture.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const exportPython = () => {
    const fmtBox = (b: Detection) => `{"x": ${b.x}, "y": ${b.y}, "width": ${b.width}, "height": ${b.height}, "score": ${b.score}, "label": "${b.label}"}`;
    const lines = [
      "# Recompute NMS + greedy matching on the authored fixture in plain Python.",
      `truth = [${GROUND_TRUTH.map((b) => `{"x": ${b.x}, "y": ${b.y}, "width": ${b.width}, "height": ${b.height}, "label": "${b.label}"}`).join(", ")}]`,
      `raw = [${RAW_PREDICTIONS.map(fmtBox).join(", ")}]`,
      `threshold = ${scoreThreshold}`,
      "def iou(a, b):",
      "    ix = max(0, min(a['x'] + a['width'], b['x'] + b['width']) - max(a['x'], b['x']))",
      "    iy = max(0, min(a['y'] + a['height'], b['y'] + b['height']) - max(a['y'], b['y']))",
      "    inter = ix * iy",
      "    union = a['width'] * a['height'] + b['width'] * b['height'] - inter",
      "    return inter / union if union > 0 else 0.0",
      "kept = []",
      "for det in sorted(raw, key=lambda d: -d['score']):",
      "    if det['score'] < threshold: continue",
      "    if any(k['label'] == det['label'] and iou(k, det) > 0.5 for k in kept): continue",
      "    kept.append(det)",
      `print(f"kept recomputed={len(kept)} lesson computed: ${kept.length}")`,
      "used = set(); tp = 0",
      "for det in kept:",
      "    best, best_iou = None, 0.5",
      "    for j, gt in enumerate(truth):",
      "        if gt['label'] == det['label'] and j not in used and iou(det, gt) >= best_iou:",
      "            best, best_iou = j, iou(det, gt)",
      "    if best is not None:",
      "        used.add(best); tp += 1",
      `print(f"TP recomputed={tp} lesson computed: {metrics.truePositives}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "detection-nms-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="card" aria-labelledby="detection-title" style={{ marginTop: "1rem" }}>
      <h2 id="detection-title">Object detection geometry · IoU, NMS, and measured precision/recall</h2>
      <p>
        A fixed authored detection fixture on a 100×100 canvas: two ground-truth boxes and six scored predictions (duplicates, overlaps, a false positive, a low-score extra).
        Drag the score threshold and watch greedy non-maximum suppression (IoU &gt; 0.5 suppresses) plus precision/recall recompute from box coordinates — no detector network runs here; this isolates the geometry every detector shares.
      </p>
      <p className="mt-2 text-sm text-muted-foreground"><span role="math" aria-label="intersection over union" dangerouslySetInnerHTML={{ __html: equationHtml.iou }} /> · <span role="math" aria-label="precision and recall" dangerouslySetInnerHTML={{ __html: equationHtml.pr }} /></p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="detection-predict-title">
        <h3 id="detection-predict-title" className="text-sm font-semibold">Predict before you drag</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current score threshold, predict the measured precision band: at least 0.75, 0.4–0.75, under 0.4, or unavailable (nothing kept). The check grades against the recomputed precision below. Moving the threshold resets your prediction — watch the duplicates and the stray false positives enter and leave.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Precision prediction">
          {([["high", "precision ≥ 0.75"], ["mid", "precision 0.4–0.75"], ["low", "precision < 0.4"], ["unavailable", "unavailable (none kept)"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && (
          <p role="status" className="mt-2 text-sm">{prediction === actualPrecisionBand
            ? `Correct: measured precision is ${metrics.precision === null ? "unavailable (no kept boxes)" : metrics.precision.toFixed(3)} at threshold ${scoreThreshold.toFixed(2)} (TP ${metrics.truePositives} · FP ${metrics.falsePositives}).`
            : `Not this time: measured precision is ${metrics.precision === null ? "unavailable (no kept boxes)" : metrics.precision.toFixed(3)} at threshold ${scoreThreshold.toFixed(2)}. Count kept boxes that match a ground-truth box at IoU ≥ 0.5 — the rest are false positives precision divides by.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Score the boxes</strong> — six authored predictions with scores and labels.</li>
          <li><strong className="text-foreground">2. Suppress duplicates</strong> — greedy NMS keeps the highest score per overlapping same-label cluster.</li>
          <li><strong className="text-foreground">3. Match and measure</strong> — greedy IoU≥0.5 matching gives TP/FP/FN, precision, and recall.</li>
        </ol>
      </div>
      <label className="mt-3 block max-w-xs text-sm">
        <span className="flex justify-between gap-3 text-muted-foreground"><span>Score threshold</span><output className="font-mono">{scoreThreshold.toFixed(2)}</output></span>
        <input aria-label="Detection score threshold" type="range" min={0} max={1} step={0.05} value={scoreThreshold} onChange={(event) => setScoreThreshold(Number(event.target.value))} className="mt-2 w-full accent-blue-600" />
      </label>

      <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Detection group highlighting and export">
        <span className="font-medium">Highlight:</span>
        {([["kept", "kept"], ["suppressed", "suppressed/below"], ["truth", "ground truth"]] as const).map(([group, label]) => (
          <button key={group} type="button" aria-pressed={activeGroup === group} onClick={() => setActiveGroup((current) => (current === group ? null : group))} className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activeGroup === group ? "bg-secondary text-foreground" : ""}`}>{label}</button>
        ))}
        <button type="button" onClick={exportFigureSvg} className="rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary">Export figure SVG</button>
        <button type="button" onClick={exportPython} className="rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary">Export Python</button>
      </div>

      <svg ref={svgRef} viewBox="0 0 100 80" className="mt-3 h-auto w-full max-w-xl rounded-lg border border-border bg-background" role="img" aria-label="Detection fixture with ground-truth dashed boxes and kept predictions">
        {GROUND_TRUTH.map((box, i) => (
          <g key={i} opacity={activeGroup === null || activeGroup === "truth" ? 1 : 0.12}>
            <rect x={box.x} y={box.y} width={box.width} height={box.height} fill="none" stroke="var(--data-green)" strokeWidth="1.2" strokeDasharray="3 2" />
            <text x={box.x} y={box.y - 1.5} fontSize="4" fill="var(--data-green)">GT {box.label}</text>
          </g>
        ))}
        {RAW_PREDICTIONS.map((box) => {
          const isKept = keptSet.has(`${box.x},${box.y},${box.score}`) && box.score >= scoreThreshold;
          return (
            <g key={`${box.x}-${box.y}-${box.score}`} opacity={activeGroup === null ? (isKept ? 1 : 0.35) : (activeGroup === (isKept ? "kept" : "suppressed") ? 1 : 0.12)}>
              <rect x={box.x} y={box.y} width={box.width} height={box.height} fill="none" stroke={isKept ? "#2563eb" : "#94a3b8"} strokeWidth="1" />
              <text x={box.x} y={box.y + box.height + 4} fontSize="3.5" fill={isKept ? "#2563eb" : "#94a3b8"}>{box.label} {box.score.toFixed(2)}{isKept ? "" : " (suppressed/below)"}</text>
            </g>
          );
        })}
      </svg>

      <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-4" role="status">
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Kept boxes</dt><dd className="mt-1 font-mono text-lg">{kept.length}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Precision @IoU0.5</dt><dd className="mt-1 font-mono text-lg">{metrics.precision === null ? "unavailable" : metrics.precision.toFixed(3)}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Recall @IoU0.5</dt><dd className="mt-1 font-mono text-lg">{metrics.recall === null ? "unavailable" : metrics.recall.toFixed(3)}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">TP / FP / FN</dt><dd className="mt-1 font-mono text-lg">{metrics.truePositives} / {metrics.falsePositives} / {metrics.falseNegatives}</dd></div>
      </dl>
      <p className="mt-2 text-xs text-muted-foreground">
        Matching is greedy by prediction order against the best unmatched same-label ground truth at IoU ≥ 0.5 — the same protocol family production detectors are scored with (mAP additionally integrates over thresholds; not computed here).
      </p>
      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): rectangle IoU by hand, and why NMS order decides survivors</summary>
        <p className="mt-2">
          For axis-aligned boxes the intersection is itself a rectangle: its width is max(0, min(x₁+w₁, x₂+w₂) − max(x₁,x₂)), likewise for height, so |A∩B| is a product of two one-dimensional overlaps and |A∪B| = |A|+|B|−|A∩B|. IoU therefore needs no sampling — it is exact integer arithmetic on the fixture. NMS then sorts surviving-by-score boxes descending and repeatedly keeps the top box while suppressing any same-label box overlapping it above IoU 0.5; because suppression is checked only against already-kept boxes, the highest-scored duplicate always survives and order matters — feed the same boxes in ascending score order and the weak duplicate wins instead. Precision is undefined (not zero) when nothing is kept, since TP/(TP+FP) would divide by zero predictions; recall is undefined only when there is no ground truth at all. Both nulls are reported as unavailable above rather than silently scored as 0.
        </p>
      </details>
      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the detection subsection: KaTeX IoU/precision-recall formulas, precision-band prediction, step strip, expandable rectangle-IoU/NMS-order derivation, group highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#segmentation-model-title">learned segmentation below</a> (follow-up audit).</p>
    </section>
  );
}
