"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import type { VitEpochSnapshot, VitShapeSample, VitTrainingResult } from "./vit-engine.cjs";

const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"] as const;
const PATCH_EMBED_TEX = "x_p=\\mathrm{patch}_p\\,E+e_p,\\qquad x_0=\\mathrm{CLS}";
const ATTN_TEX = "\\mathrm{Attention}(Q,K,V)=\\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V";
const CLS_READOUT_TEX = "\\hat{y}=\\mathrm{softmax}\\left(W_c\\,z_{\\mathrm{CLS}}+b_c\\right)";

const BASE_CONFIG = {
  sampleCount: 300,
  batchSize: 32,
  heads: 2,
  blocks: 2,
  dModel: 32,
  mlpDim: 64,
  seed: 42,
};

const SVG_CELL = 17;
const SVG_OFFSET = 32;
const SVG_EXTENT = SVG_OFFSET + 17 * SVG_CELL + 4;

type AccuracyBand = "high" | "mid" | "low";
type PanelId = "input" | "attention" | "readout";

function tokenShortLabel(index: number): string {
  return index === 0 ? "C" : String(index - 1);
}

function PatchGridCanvas({ sample, gridSize }: { sample: VitShapeSample | null; gridSize: number }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || !sample) return;
    const cell = canvas.width / 16;
    context.clearRect(0, 0, canvas.width, canvas.height);
    sample.pixels.forEach((value, index) => {
      const x = index % 16;
      const y = Math.floor(index / 16);
      const shade = Math.round(255 - Math.max(0, Math.min(1, value)) * 215);
      context.fillStyle = `rgb(${shade},${shade},${shade})`;
      context.fillRect(x * cell, y * cell, cell, cell);
    });
    context.strokeStyle = "rgba(37, 99, 235, 0.7)";
    context.lineWidth = 1;
    for (let step = 0; step <= gridSize; step += 1) {
      const position = (step * canvas.width) / gridSize;
      context.beginPath();
      context.moveTo(position, 0);
      context.lineTo(position, canvas.height);
      context.stroke();
      context.beginPath();
      context.moveTo(0, position);
      context.lineTo(canvas.width, position);
      context.stroke();
    }
  }, [sample, gridSize]);
  return (
    <canvas
      ref={ref}
      width={256}
      height={256}
      className="h-auto w-full max-w-[256px] rounded-lg border border-border"
      style={{ imageRendering: "pixelated" }}
      role="img"
      aria-label={sample ? `Selected synthetic shape, true class ${CLASS_LABELS[sample.label]}, overlaid with the 4 by 4 patch grid` : "No trained sample yet"}
    />
  );
}

export function TrainedVitSection() {
  const [epochs, setEpochs] = useState(6);
  const [learningRate, setLearningRate] = useState(0.003);
  const [running, setRunning] = useState(false);
  const [history, setHistory] = useState<VitEpochSnapshot[]>([]);
  const [result, setResult] = useState<VitTrainingResult | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Idle — trains a small Vision Transformer from scratch on the seeded synthetic shapes in a dedicated TensorFlow.js worker.");
  const [prediction, setPrediction] = useState<AccuracyBand | "">("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activePanel, setActivePanel] = useState<PanelId | null>(null);
  const [selectedBlock, setSelectedBlock] = useState(0);
  const [selectedHead, setSelectedHead] = useState(-1);
  const [inspectedToken, setInspectedToken] = useState(0);
  const workerRef = useRef<Worker | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    setPredictionChecked(false);
  }, [epochs, learningRate]);

  useEffect(() => () => {
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  const equationHtml = useMemo(() => ({
    patch: katex.renderToString(PATCH_EMBED_TEX, { throwOnError: false }),
    attention: katex.renderToString(ATTN_TEX, { throwOnError: false }),
    readout: katex.renderToString(CLS_READOUT_TEX, { throwOnError: false }),
  }), []);

  const actualBand: AccuracyBand | null = !result
    ? null
    : result.final_accuracy >= 0.9 ? "high" : result.final_accuracy >= 0.6 ? "mid" : "low";

  const blocks = result?.attention.blocks ?? [];
  const safeBlockIndex = blocks.length > 0 ? Math.min(selectedBlock, blocks.length - 1) : 0;
  const currentBlock = blocks[safeBlockIndex];
  const resolvedHead = result && selectedHead >= 0 && selectedHead < result.attention.heads ? selectedHead : -1;
  const matrix = currentBlock
    ? (resolvedHead === -1 ? currentBlock.head_averaged : currentBlock.heads[resolvedHead])
    : null;
  const maxWeight = matrix ? Math.max(...matrix.flat(), 1e-12) : 1;
  const attentionRow = matrix?.[inspectedToken] ?? [];
  const inspectedLabel = result?.token_labels[inspectedToken] ?? "CLS";
  const topSourceIndex = attentionRow.reduce((best, value, index) => (value > (attentionRow[best] ?? -1) ? index : best), 0);
  const topSourceLabel = result?.token_labels[topSourceIndex] ?? `token ${topSourceIndex}`;
  const maxNorm = result ? Math.max(...result.token_norms, 1e-12) : 1;

  const ensureWorker = () => {
    if (!workerRef.current) {
      const worker = new Worker(new URL("./vit.worker.ts", import.meta.url), { type: "module", name: "confluence-cv-trained-vit" });
      workerRef.current = worker;
      worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        const message = event.data;
        if (message.type === "epoch") {
          const snapshot = message.snapshot as VitEpochSnapshot;
          setHistory((current) => [...current.slice(-30), snapshot]);
          setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}%`);
        } else if (message.type === "result") {
          const trained = message.result as VitTrainingResult;
          setResult(trained);
          setHistory(trained.history);
          setRunning(false);
          setSelectedBlock(0);
          setSelectedHead(-1);
          setInspectedToken(0);
          setStatus("Trained ViT completed in the dedicated TensorFlow.js worker.");
          worker.terminate();
          if (workerRef.current === worker) workerRef.current = null;
        } else if (message.type === "error") {
          setError(String(message.message ?? "ViT training failed."));
          setRunning(false);
          setStatus("Failed.");
          worker.terminate();
          if (workerRef.current === worker) workerRef.current = null;
        } else if (message.type === "canceled") {
          setRunning(false);
          setStatus("ViT training canceled at a batch boundary.");
          worker.terminate();
          if (workerRef.current === worker) workerRef.current = null;
        }
      };
      worker.onerror = () => {
        setError("The trained-ViT worker failed to start.");
        setRunning(false);
        setStatus("Failed.");
      };
    }
    return workerRef.current;
  };

  const train = () => {
    if (running) return;
    workerRef.current?.terminate();
    workerRef.current = null;
    const worker = ensureWorker();
    setRunning(true);
    setHistory([]);
    setResult(null);
    setError("");
    setInspectedToken(0);
    setStatus("Training a small ViT from scratch on synthetic shapes…");
    worker.postMessage({
      type: "train",
      config: {
        ...BASE_CONFIG,
        epochs,
        learningRate,
      },
    });
  };

  const cancel = () => {
    if (!running || !workerRef.current) return;
    setStatus("Cancel requested — stops at the next batch boundary.");
    workerRef.current.postMessage({ type: "cancel" });
  };

  const exportAttentionSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", String(SVG_EXTENT));
    clone.setAttribute("height", String(SVG_EXTENT));
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "trained-vit-attention.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    if (!result || !matrix) return;
    const lines = [
      "# Recompute the displayed trained-ViT readouts in plain Python.",
      "# Attention row and confusion matrix come from the model trained live in the worker.",
      `confusion = [${result.confusion.map((row) => `[${row.join(", ")}]`).join(", ")}]`,
      "total = sum(sum(row) for row in confusion)",
      "trace = sum(confusion[i][i] for i in range(len(confusion)))",
      `print(f"accuracy from confusion = {trace / total:.4f} (lesson computed: ${result.final_accuracy.toFixed(4)})")`,
      `token_labels = ${JSON.stringify(result.token_labels)}`,
      `row = [${attentionRow.map((value) => value.toFixed(6)).join(", ")}]`,
      `print(f"attention row (${inspectedLabel}) sum = {sum(row):.4f} (softmax rows sum to 1)")`,
      "top = max(range(len(row)), key=lambda i: row[i])",
      `print(f"largest weight at {token_labels[top]} = {row[top]:.4f}")`,
      `probabilities = [${result.probabilities.map((value) => value.toFixed(6)).join(", ")}]`,
      `print(f"selected sample true class=${result.selected_sample.label} predicted=${result.predicted_class} probs={probabilities}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "trained-vit-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="card" aria-labelledby="trained-vit-title" style={{ marginTop: "1rem" }}>
      <h2 id="trained-vit-title">Vision Transformer trained from scratch · CLS attention → class logits (live TensorFlow.js)</h2>
      <p>
        The ViT subsection above uses seeded random projections to show attention routing mechanics. Here a small Vision
        Transformer is <strong>trained end-to-end from scratch in this browser worker</strong> on the same seeded 16×16
        synthetic shape fixture: 4×4 patches become 16 patch tokens plus a CLS token, two pre-LayerNorm transformer blocks
        mix them with bidirectional multi-head self-attention, and the CLS vector drives a 3-class softmax. Weights start
        deterministic from the seed and every projection — patch embedding, position embeddings, Q/K/V, MLP and classifier —
        is updated by real backpropagation through the whole graph. No pretrained weights, no photos, and no real-world image
        claims are involved. Raw attention weights are routing parameters, not causal explanations.
      </p>

      <section aria-labelledby="trained-vit-predict-title" className="mt-4 rounded-lg border border-border bg-background p-4">
        <h3 id="trained-vit-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Before training, predict the held-out validation accuracy band on the synthetic shape fixture. Then train the
          model and check your prediction against the measured accuracy below. Changing epochs or learning rate resets
          your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Trained ViT accuracy band prediction">
          <label className="text-sm text-muted-foreground" htmlFor="trained-vit-prediction">Validation accuracy will be
            <select
              id="trained-vit-prediction"
              value={prediction}
              onChange={(event) => { setPrediction(event.target.value as AccuracyBand | ""); setPredictionChecked(false); }}
              className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground"
            >
              <option value="">Choose a band</option>
              <option value="high">90–100% (high)</option>
              <option value="mid">60–89% (mid)</option>
              <option value="low">Below 60% (low)</option>
            </select>
          </label>
          <button
            type="button"
            onClick={() => setPredictionChecked(true)}
            disabled={!prediction || !actualBand}
            className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50"
          >
            Check prediction
          </button>
        </div>
        {predictionChecked && actualBand && result && (
          <p role="status" className="mt-2 text-sm">
            {prediction === actualBand
              ? `Correct: held-out validation accuracy is ${(result.final_accuracy * 100).toFixed(1)}% (${actualBand} band) on the seeded fixture.`
              : `Not this time: held-out validation accuracy is ${(result.final_accuracy * 100).toFixed(1)}% (${actualBand} band). Small synthetic shapes are easy for a trained transformer; that says nothing about real photographs.`}
          </p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Patchify and embed</strong> — 16×16 image → sixteen 4×4 patches + CLS, projected and given position embeddings.</li>
          <li><strong className="text-foreground">2. Attend with CLS</strong> — 2 pre-LN blocks, 2 heads, bidirectional self-attention updates every token.</li>
          <li><strong className="text-foreground">3. Read CLS logits</strong> — the CLS vector maps to 3 logits → softmax, scored on the held-out split.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
          <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): how the CLS token learns to aggregate patches</summary>
          <p className="mt-2">
            Each patch p is flattened to 16 pixels and projected by E into a 32-dimensional token x<sub>p</sub> = patch<sub>p</sub>E + e<sub>p</sub>;
            a learned CLS token x<sub>0</sub> is prepended. Inside each block, every token forms a query, key and value;
            scaled dot-product attention produces a row of softmax weights over all 17 tokens, so each output is a convex
            combination Σ<sub>j</sub> α<sub>ij</sub>v<sub>j</sub> of value vectors. Because every token attends to every other
            token (no causal mask), the CLS position accumulates evidence from all patches across two blocks, and the final
            CLS vector z<sub>CLS</sub> is classified by softmax(W<sub>c</sub>z<sub>CLS</sub> + b<sub>c</sub>). Gradients from the
            cross-entropy loss flow back through the classifier, both residual streams, every Q/K/V projection, the position
            embeddings and the patch projection itself — that is why training, unlike the untrained demo above, can learn
            projections that keep patch tokens discriminative. Attention weights are one internal routing signal: they are
            not a causal explanation, different heads route differently, and high attention does not by itself prove a patch
            caused the class logit. This fixture is a teaching surrogate: synthetic shapes, from-scratch weights, no
            pretrained checkpoint, and no external dataset.
          </p>
        </details>
      </section>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Epochs</span>
          <select aria-label="Trained ViT epochs" value={epochs} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[4, 6, 8].map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Learning rate</span>
          <select aria-label="Trained ViT learning rate" value={learningRate} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[0.001, 0.003].map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <button type="button" onClick={train} disabled={running} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">
          {running ? "Training…" : result ? "Retrain ViT" : "Train ViT from scratch"}
        </button>
        {running && (
          <button type="button" onClick={cancel} className="rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary">Cancel</button>
        )}
        <span role="status" className="text-xs text-muted-foreground">{status}</span>
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        Config: {BASE_CONFIG.sampleCount} samples (70/30 stratified split) · {epochs} epochs · batch {BASE_CONFIG.batchSize} · lr {learningRate} · {BASE_CONFIG.blocks} blocks · {BASE_CONFIG.heads} heads · d={BASE_CONFIG.dModel} · MLP {BASE_CONFIG.mlpDim} · seed {BASE_CONFIG.seed}. CPU TensorFlow.js; first run takes roughly half a minute on a laptop.
      </p>
      {error && <p role="alert" className="mt-2 text-sm text-red-700">{error}</p>}

      {result && (
        <>
          <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Trained ViT panel highlighting and exports">
            <span className="font-medium">Highlight panel:</span>
            {([["input", "input"], ["attention", "attention"], ["readout", "readout"]] as const).map(([panel, label]) => (
              <button
                key={panel}
                type="button"
                aria-pressed={activePanel === panel}
                onClick={() => setActivePanel((current) => (current === panel ? null : panel))}
                className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activePanel === panel ? "bg-secondary text-foreground" : ""}`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="mt-4 grid gap-5 lg:grid-cols-2">
            <div style={activePanel !== null && activePanel !== "input" ? { opacity: 0.15 } : undefined}>
              <h3 className="text-sm font-semibold">Input · patch grid and token embeddings</h3>
              <div className="mt-2 flex flex-wrap gap-4">
                <figure>
                  <PatchGridCanvas sample={result.selected_sample} gridSize={result.attention.grid_size} />
                  <figcaption className="mt-2 max-w-[256px] text-xs text-muted-foreground">
                    Validation sample #{result.selected_sample.id} (least-confident among the first 12) · true: {CLASS_LABELS[result.selected_sample.label]} · predicted: {CLASS_LABELS[result.predicted_class]} (p={result.probabilities[result.predicted_class]?.toFixed(3) ?? "n/a"}). Blue lines mark the 4×4 patch grid.
                  </figcaption>
                </figure>
                <div className="min-w-[210px] flex-1">
                  <dl className="grid gap-2 text-xs sm:grid-cols-2">
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Tokens × dim</dt><dd className="font-mono">{result.attention.token_count} × {BASE_CONFIG.dModel} (incl. CLS)</dd></div>
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Blocks × heads</dt><dd className="font-mono">{result.attention.blocks.length} × {result.attention.heads}</dd></div>
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Parameters</dt><dd className="font-mono">{result.parameterCount.toLocaleString()}</dd></div>
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Patch size</dt><dd className="font-mono">{result.attention.patch_size}×{result.attention.patch_size} px</dd></div>
                  </dl>
                  <p className="mt-2 text-xs leading-5 text-muted-foreground">
                    Token embedding L2 norms for this sample (patch projection + position embedding, before the blocks). Click a bar to inspect that token&apos;s attention row. C = CLS, numbers = patch indices row-major on the 4×4 grid.
                  </p>
                  <ol className="mt-2 grid grid-cols-2 gap-1" aria-label="Token embedding L2 norms">
                    {result.token_norms.map((norm, index) => (
                      <li key={index} className="flex items-center gap-1 text-[10px]">
                        <button
                          type="button"
                          aria-pressed={inspectedToken === index}
                          onClick={() => setInspectedToken(index)}
                          className={`w-9 shrink-0 rounded px-1 text-left font-mono hover:bg-secondary ${inspectedToken === index ? "bg-secondary text-foreground" : ""}`}
                        >
                          {tokenShortLabel(index)}
                        </button>
                        <span className="h-2.5 flex-1 rounded bg-secondary">
                          <span className="block h-2.5 rounded bg-blue-600" style={{ width: `${Math.max(2, (norm / maxNorm) * 100)}%` }} />
                        </span>
                        <span className="w-8 shrink-0 text-right font-mono text-muted-foreground">{norm.toFixed(1)}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              </div>
            </div>

            <div style={activePanel !== null && activePanel !== "attention" ? { opacity: 0.15 } : undefined}>
              <h3 className="text-sm font-semibold">Attention matrix · block {currentBlock?.block ?? 1}, {resolvedHead === -1 ? "head-averaged" : `head ${resolvedHead + 1}`}</h3>
              <div className="mt-2 flex flex-wrap items-end gap-3">
                <label className="text-xs">
                  <span className="text-muted-foreground">Block</span>
                  <select
                    aria-label="Trained ViT attention block"
                    value={safeBlockIndex}
                    onChange={(event) => setSelectedBlock(Number(event.target.value))}
                    className="mt-1 block rounded-md border border-border bg-background px-2 py-1"
                  >
                    {blocks.map((block, index) => <option key={block.block} value={index}>block {block.block}</option>)}
                  </select>
                </label>
                <label className="text-xs">
                  <span className="text-muted-foreground">Head view</span>
                  <select
                    aria-label="Trained ViT attention head view"
                    value={resolvedHead}
                    onChange={(event) => setSelectedHead(Number(event.target.value))}
                    className="mt-1 block rounded-md border border-border bg-background px-2 py-1"
                  >
                    <option value={-1}>head-averaged</option>
                    {Array.from({ length: result.attention.heads }, (_, index) => <option key={index} value={index}>head {index + 1}</option>)}
                  </select>
                </label>
                <label className="text-xs">
                  <span className="flex justify-between gap-3 text-muted-foreground"><span>Inspect query token</span><output className="font-mono">{inspectedLabel}</output></span>
                  <input
                    aria-label="Trained ViT inspected query token"
                    type="range"
                    min={0}
                    max={result.attention.token_count - 1}
                    step={1}
                    value={inspectedToken}
                    onChange={(event) => setInspectedToken(Number(event.target.value))}
                    className="mt-2 w-40 accent-blue-600"
                  />
                </label>
              </div>
              {matrix && (
                <div className="mt-3 flex flex-wrap gap-4">
                  <figure>
                    <svg
                      ref={svgRef}
                      viewBox={`0 0 ${SVG_EXTENT} ${SVG_EXTENT}`}
                      width={SVG_EXTENT}
                      height={SVG_EXTENT}
                      role="img"
                      aria-label={`Attention matrix ${result.attention.token_count} by ${result.attention.token_count} for block ${currentBlock?.block ?? 1}, ${resolvedHead === -1 ? "head-averaged" : `head ${resolvedHead + 1}`}; color intensity is weight divided by the matrix maximum`}
                      className="rounded-lg border border-border bg-background"
                    >
                      <title>{`Trained ViT attention matrix, block ${currentBlock?.block ?? 1}, ${resolvedHead === -1 ? "head-averaged" : `head ${resolvedHead + 1}`}`}</title>
                      {matrix.flatMap((rowValues, row) => rowValues.map((weight, col) => (
                        <rect
                          key={`${row}-${col}`}
                          x={SVG_OFFSET + col * SVG_CELL}
                          y={SVG_OFFSET + row * SVG_CELL}
                          width={SVG_CELL - 1}
                          height={SVG_CELL - 1}
                          fill={`rgba(37,99,235,${Math.min(1, weight / maxWeight).toFixed(3)})`}
                        />
                      )))}
                      <rect
                        x={SVG_OFFSET - 1}
                        y={SVG_OFFSET + inspectedToken * SVG_CELL - 1}
                        width={result.attention.token_count * SVG_CELL + 2}
                        height={SVG_CELL}
                        fill="none"
                        stroke="var(--foreground)"
                        strokeWidth="1"
                      />
                      {matrix.map((_, index) => (
                        <g key={index} fontSize="7" fill="var(--foreground-soft)">
                          <text x={SVG_OFFSET - 4} y={SVG_OFFSET + index * SVG_CELL + 11} textAnchor="end">{tokenShortLabel(index)}</text>
                          <text x={SVG_OFFSET + index * SVG_CELL + 5} y={SVG_OFFSET - 5} textAnchor="middle">{tokenShortLabel(index)}</text>
                        </g>
                      ))}
                    </svg>
                    <figcaption className="mt-1 max-w-[260px] text-[10px] leading-4 text-muted-foreground">
                      rows = query token, columns = key token; alpha = weight / matrix maximum (numeric weights below are exact). Row outline marks query {inspectedLabel}.
                    </figcaption>
                  </figure>
                  <div className="min-w-[180px] flex-1">
                    <h4 className="text-xs font-semibold">Weights from {inspectedLabel}</h4>
                    <ol className="mt-2 space-y-0.5" aria-label={`Trained ViT attention weights from ${inspectedLabel}`}>
                      {attentionRow.map((weight, source) => (
                        <li key={source} className="flex items-center gap-2 text-[10px]">
                          <span className="w-14 shrink-0 font-mono">{result.token_labels[source] ?? source}</span>
                          <span className="h-2.5 flex-1 rounded bg-secondary">
                            <span className="block h-2.5 rounded bg-blue-600" style={{ width: `${Math.max(1, (weight / Math.max(...attentionRow, 1e-12)) * 100)}%` }} />
                          </span>
                          <span className="w-10 shrink-0 text-right font-mono">{weight.toFixed(3)}</span>
                        </li>
                      ))}
                    </ol>
                    <p className="mt-2 text-[10px] leading-4 text-muted-foreground">
                      Top attended source from {inspectedLabel}: <strong>{topSourceLabel}</strong>. Rows sum to 1 (softmax). Attention is a routing weight, not a causal attribution; heads and blocks differ.
                    </p>
                    <p className="mt-2 text-xs text-muted-foreground">
                      <span role="math" aria-label="patch embedding" dangerouslySetInnerHTML={{ __html: equationHtml.patch }} />{" · "}
                      <span role="math" aria-label="scaled dot-product attention" dangerouslySetInnerHTML={{ __html: equationHtml.attention }} />{" · "}
                      <span role="math" aria-label="CLS readout softmax" dangerouslySetInnerHTML={{ __html: equationHtml.readout }} />
                    </p>
                    <div className="mt-3 flex flex-wrap gap-2">
                      <button type="button" onClick={exportAttentionSvg} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export attention SVG</button>
                      <button type="button" onClick={exportPython} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export Python</button>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="lg:col-span-2" style={activePanel !== null && activePanel !== "readout" ? { opacity: 0.15 } : undefined}>
              <h3 className="text-sm font-semibold">Readout · validation metrics, confusion, and selected-sample class probabilities</h3>
              <div className="mt-2 grid gap-4 md:grid-cols-3">
                <div>
                  <dl className="grid gap-2 text-xs">
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Validation accuracy</dt><dd className="font-mono text-base">{(result.final_accuracy * 100).toFixed(1)}%</dd></div>
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Validation loss</dt><dd className="font-mono text-base">{result.final_loss.toFixed(4)}</dd></div>
                    <div className="rounded-md border border-border p-2"><dt className="text-muted-foreground">Split</dt><dd className="font-mono">{result.train_count} train / {result.validation_count} validation</dd></div>
                  </dl>
                  <p className="mt-2 text-[10px] leading-4 text-muted-foreground">{result.architecture}. Backend {result.runtime.backend}, TensorFlow.js {result.runtime.tensorflowjs_version}, seed {result.runtime.seed}.</p>
                </div>
                <div>
                  <h4 className="text-xs font-semibold">Held-out confusion matrix (rows = true, cols = predicted)</h4>
                  <table className="mt-2 w-full border-collapse text-center text-[10px]">
                    <caption className="sr-only">Held-out confusion matrix for the trained Vision Transformer</caption>
                    <thead>
                      <tr>
                        <th scope="col" className="border border-border p-1 text-left">true ↓ / pred →</th>
                        {result.class_names.map((name) => <th key={name} scope="col" className="border border-border p-1">{name}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {result.confusion.map((row, trueIndex) => (
                        <tr key={trueIndex}>
                          <th scope="row" className="border border-border p-1 text-left">{result.class_names[trueIndex]}</th>
                          {row.map((count, predictedIndex) => (
                            <td key={predictedIndex} className={`border border-border p-1 font-mono ${trueIndex === predictedIndex ? "bg-secondary" : ""}`}>{count}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <h4 className="mt-3 text-xs font-semibold">Training history</h4>
                  <table className="mt-1 w-full border-collapse text-center text-[10px]">
                    <caption className="sr-only">Per-epoch train and validation accuracy/loss</caption>
                    <thead>
                      <tr>
                        <th scope="col" className="border border-border p-1">epoch</th>
                        <th scope="col" className="border border-border p-1">train acc</th>
                        <th scope="col" className="border border-border p-1">val acc</th>
                        <th scope="col" className="border border-border p-1">val loss</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.map((snapshot) => (
                        <tr key={snapshot.epoch}>
                          <td className="border border-border p-1 font-mono">{snapshot.epoch}</td>
                          <td className="border border-border p-1 font-mono">{(snapshot.train_accuracy * 100).toFixed(1)}%</td>
                          <td className="border border-border p-1 font-mono">{(snapshot.validation_accuracy * 100).toFixed(1)}%</td>
                          <td className="border border-border p-1 font-mono">{snapshot.validation_loss.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div>
                  <h4 className="text-xs font-semibold">Selected-sample class probabilities</h4>
                  <ol className="mt-2 space-y-1" aria-label="Trained ViT class probabilities for the selected validation sample">
                    {result.probabilities.map((probability, classIndex) => (
                      <li key={classIndex} className="flex items-center gap-2 text-xs">
                        <span className="w-28 shrink-0">{result.class_names[classIndex]}{classIndex === result.selected_sample.label ? " (true)" : ""}{classIndex === result.predicted_class ? " (pred)" : ""}</span>
                        <span className="h-3 flex-1 rounded bg-secondary">
                          <span className="block h-3 rounded bg-blue-600" style={{ width: `${Math.max(1, probability * 100)}%` }} />
                        </span>
                        <span className="w-12 shrink-0 text-right font-mono">{probability.toFixed(4)}</span>
                      </li>
                    ))}
                  </ol>
                  <p className="mt-2 text-[10px] leading-4 text-muted-foreground">
                    Softmax of the CLS logits for validation sample #{result.selected_sample.id}; true label {CLASS_LABELS[result.selected_sample.label]}, predicted {CLASS_LABELS[result.predicted_class]}.
                  </p>
                  <p className="mt-2 text-[10px] leading-4 text-muted-foreground">
                    Scope: synthetic 16×16 shapes only; values are measured on the seeded held-out split, not a benchmark. No pretrained checkpoint, no real images, no face recognition or sensitive-attribute inference.
                  </p>
                </div>
              </div>
            </div>
          </div>
        </>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">
        Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the trained-ViT subsection: KaTeX patch-embedding/attention/CLS-readout formulas,
        held-out accuracy-band prediction, step strip, expandable derivation, panel highlighting with dimming, attention-matrix SVG and Python
        exports; all weights trained live from scratch in the worker on the seeded synthetic fixture) · Next below:
        <a className="underline underline-offset-2" href="#multimodal-title"> multimodal retrieval</a>.
      </p>
    </section>
  );
}
