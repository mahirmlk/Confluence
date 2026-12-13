"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";

const RNN_TEX = "h_t=\\tanh(W_xx_t+Wh_{t-1}+b)";
const JACOBIAN_TEX = "\\frac{\\partial h_T}{\\partial h_t}=\\prod_{k=t+1}^{T}W^{\\top}\\,\\mathrm{diag}\\left(1-h_k^{2}\\right)";

type SequenceSample = { id: number; sequence: number[]; label: 0 | 1 };
type EpochMetric = {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  train_accuracy: number;
  validation_accuracy: number;
};
type SequenceResult = {
  train_count: number;
  validation_count: number;
  history: EpochMetric[];
  selected_sample: SequenceSample;
  selected_probability: number;
  manual_probability: number | null;
  hidden_states: number[][] | null;
  input_gradient_norms: number[];
  runtime: { tensorflowjs_version: string; backend: string; seed: number };
};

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
    anchor.download = "sequence-loss-chart.svg";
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
    <figure aria-labelledby="seq-loss-caption">
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="seq-loss-title seq-loss-desc" onPointerMove={(event) => { const bounds = event.currentTarget.getBoundingClientRect(); if (!bounds.width) return; const ratio = (((event.clientX - bounds.left) / bounds.width) * width - margins.left) / (width - margins.left - margins.right); setHoverIndex(Math.max(0, Math.min(history.length - 1, Math.round(ratio * (history.length - 1))))); }} onPointerLeave={() => setHoverIndex(null)}>
        <title id="seq-loss-title">Sequence training loss over epochs</title>
        <desc id="seq-loss-desc">Train and validation binary cross-entropy per epoch for first-token recall, trained live in a dedicated TensorFlow.js worker.</desc>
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
      <figcaption id="seq-loss-caption" className="mt-2 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeLine === "train"} onClick={() => setActiveLine((current) => (current === "train" ? null : "train"))} className={`inline-flex items-center rounded px-1 ${activeLine === "train" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-blue)" }} />train loss</button>
        <button type="button" aria-pressed={activeLine === "validation"} onClick={() => setActiveLine((current) => (current === "validation" ? null : "validation"))} className={`inline-flex items-center rounded px-1 ${activeLine === "validation" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2" style={{ borderColor: "var(--data-amber)" }} />validation loss</button>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
      </figcaption>
    </figure>
  );
}

export function NeuralSequenceSection() {
  const [cellType, setCellType] = useState<"simpleRNN" | "lstm" | "gru">("simpleRNN");
  const [units, setUnits] = useState(16);
  const [sequenceLength, setSequenceLength] = useState(8);
  const [epochs, setEpochs] = useState(30);
  const [learningRate, setLearningRate] = useState(0.05);
  const [running, setRunning] = useState(false);
  const [samples, setSamples] = useState<SequenceSample[]>([]);
  const [history, setHistory] = useState<EpochMetric[]>([]);
  const [result, setResult] = useState<SequenceResult | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("Idle — both cells learn the same first-token-recall task; compare how their states carry the first symbol.");
  const workerRef = useRef<Worker | null>(null);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  useEffect(() => { setPredictionChecked(false); }, [cellType, units, sequenceLength, epochs, learningRate]);
  const equationHtml = useMemo(() => ({
    rnn: katex.renderToString(RNN_TEX, { throwOnError: false }),
    jacobian: katex.renderToString(JACOBIAN_TEX, { throwOnError: false }),
  }), []);
  const finalMetricEarly = result?.history.at(-1) ?? null;
  const actualAccuracyBand: "high" | "mid" | "low" | null = !finalMetricEarly ? null
    : finalMetricEarly.validation_accuracy >= 0.9 ? "high" : finalMetricEarly.validation_accuracy >= 0.6 ? "mid" : "low";
  const exportPython = () => {
    if (!result) return;
    const grads = result.input_gradient_norms;
    const lines = [
      "# Measure the per-timestep gradient decay of the displayed BPTT evidence in plain Python.",
      `grads = [${grads.map((value) => value.toExponential(6)).join(", ")}]`,
      "import math",
      "ratio = grads[0] / grads[-1] if grads[-1] > 0 else float('inf')",
      "steps = max(len(grads) - 1, 1)",
      "per_step = ratio ** (1 / steps)",
      `print(f"first/last gradient ratio={ratio:.3f} over {steps} steps -> mean decay x{per_step:.3f}/step (lesson magnitudes above)")`,
      `print(f"cell={cellType!r} length={sequenceLength} final validation accuracy (lesson): {(result.history.at(-1)?.validation_accuracy ?? 0) * 100:.1f}%")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sequence-gradient-decay-recompute.py";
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
    const worker = new Worker(new URL("./sequence.worker.ts", import.meta.url), { type: "module", name: "confluence-nn-sequence" });
    workerRef.current = worker;
    setRunning(true);
    setHistory([]);
    setResult(null);
    setSamples([]);
    setError("");
    setStatus(`Training ${cellType === "simpleRNN" ? "simple RNN" : cellType === "lstm" ? "LSTM" : "GRU"} on first-token recall…`);
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "dataset") {
        setSamples((message.dataset as SequenceSample[]).slice(0, 6));
      } else if (message.type === "epoch") {
        const snapshot = message.snapshot as EpochMetric;
        setHistory((current) => [...current, snapshot]);
        setStatus(`Epoch ${snapshot.epoch}/${epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}%`);
      } else if (message.type === "result") {
        setResult(message.result as SequenceResult);
        setRunning(false);
        setStatus("Sequence training completed in the dedicated TensorFlow.js worker.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "error") {
        setError(String(message.message ?? "Sequence training failed."));
        setRunning(false);
        setStatus("Failed.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      } else if (message.type === "canceled") {
        setRunning(false);
        setStatus("Sequence training canceled.");
        worker.terminate();
        if (workerRef.current === worker) workerRef.current = null;
      }
    };
    worker.onerror = () => {
      setError("The sequence worker failed to start.");
      setRunning(false);
      setStatus("Failed.");
    };
    worker.postMessage({
      type: "train",
      config: {
        cellType,
        units,
        epochs,
        batchSize: 32,
        learningRate,
        optimizer: "adam",
        seed: 42,
        sequenceLength,
        sampleCount: 256,
      },
    });
  };

  const cancel = () => workerRef.current?.postMessage({ type: "cancel" });

  const finalMetric = result?.history.at(-1) ?? history.at(-1) ?? null;
  const gradientMax = result ? Math.max(...result.input_gradient_norms, 1e-12) : 1;

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="nn-sequence-title">
      <h2 id="nn-sequence-title" className="text-lg font-semibold">Sequence models · simple RNN vs LSTM vs GRU on first-token recall</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Each sequence is {sequenceLength} symbols (±1) and the label is simply the first symbol — information that must survive every intervening timestep in the recurrent state. A simple RNN overwrites its state each step (watch the hidden-state trace and the per-timestep input gradients fade with distance); an LSTM gates what to keep. Lengthen the sequence and compare.
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="seq-predict-title">
        <h3 id="seq-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the selected cell and sequence length, predict the final validation accuracy band: at least 90%, 60–90%, or under 60% on first-token recall. The check grades against the measured final epoch. Changing cell, units, length, epochs, or learning rate resets your prediction. The simple recurrent step is <span role="math" aria-label="simple RNN step" dangerouslySetInnerHTML={{ __html: equationHtml.rnn }} />.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Sequence accuracy prediction">
          {([["high", "at least 90%"], ["mid", "60–90%"], ["low", "under 60%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !finalMetricEarly} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && finalMetricEarly && actualAccuracyBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualAccuracyBand
            ? `Correct: measured final validation accuracy is ${(finalMetricEarly.validation_accuracy * 100).toFixed(1)}% (loss ${finalMetricEarly.validation_loss.toFixed(4)}).`
            : `Not this time: measured final validation accuracy is ${(finalMetricEarly.validation_accuracy * 100).toFixed(1)}%. Check the per-timestep gradient bars — if early-token gradients have vanished, the cell could not learn to remember.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Pick cell and length</strong> — longer sequences punish state-overwriting cells.</li>
          <li><strong className="text-foreground">2. Train recall</strong> — the label is only the first symbol; everything else is distractor.</li>
          <li><strong className="text-foreground">3. Inspect BPTT evidence</strong> — gradient magnitudes and hidden states show why it worked or faded.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3">
          <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable): why simple-RNN gradients vanish, and what gating changes</summary>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">
            Backpropagation through time differentiates the loss at the final step back to early inputs through every intervening state. The chain rule gives <span role="math" aria-label="Jacobian product" dangerouslySetInnerHTML={{ __html: equationHtml.jacobian }} />: the gradient is transported by a product of T−t matrices, each the recurrent weights times the tanh derivative diag(1−h²), whose entries are at most 1 and typically well below. If the product&apos;s typical amplification per step is below 1, the early-token gradient decays exponentially with distance — exactly the fading bars below — while amplification above 1 explodes. The LSTM&apos;s cell state breaks the product: its self-loop multiplies by the forget gate fₜ, which the network can hold near 1, making a near-identity “constant error carousel” for selected information. GRU achieves a similar effect with its update gate instead of a separate cell. That is the measurable difference this section exposes: watch the same first token&apos;s gradient survive (or not) as sequence length grows.
          </p>
        </details>
      </section>

      {samples.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-2" aria-label="Example sequences">
          {samples.map((sample) => (
            <span key={sample.id} className="rounded-md border border-border bg-card px-2 py-1 font-mono text-xs">
              {sample.sequence.map((value, index) => (
                <span key={index} className={index === 0 ? "font-bold" : undefined} style={index === 0 ? { color: "var(--data-blue)" } : undefined}>{value > 0 ? "+" : "−"}</span>
              ))}
              {" → "}{sample.label}
            </span>
          ))}
          <span className="self-center text-xs text-muted-foreground">bold = first token (the label)</span>
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Cell</span>
          <select aria-label="Recurrent cell type" value={cellType} disabled={running} onChange={(event) => setCellType(event.target.value as "simpleRNN" | "lstm" | "gru")} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            <option value="simpleRNN">simple RNN</option>
            <option value="lstm">LSTM</option>
            <option value="gru">GRU</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Hidden units</span><output className="font-mono">{units}</output></span>
          <input aria-label="Sequence hidden units" type="range" min={2} max={32} step={1} value={units} disabled={running} onChange={(event) => setUnits(Number(event.target.value))} className="mt-2 w-32 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Sequence length</span><output className="font-mono">{sequenceLength}</output></span>
          <input aria-label="Sequence length" type="range" min={3} max={16} step={1} value={sequenceLength} disabled={running} onChange={(event) => setSequenceLength(Number(event.target.value))} className="mt-2 w-32 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Epochs</span><output className="font-mono">{epochs}</output></span>
          <input aria-label="Sequence epochs" type="range" min={10} max={200} step={5} value={epochs} disabled={running} onChange={(event) => setEpochs(Number(event.target.value))} className="mt-2 w-32 accent-[var(--data-blue)]" />
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate</span><output className="font-mono">{learningRate.toFixed(2)}</output></span>
          <input aria-label="Sequence learning rate" type="range" min={0.01} max={0.3} step={0.01} value={learningRate} disabled={running} onChange={(event) => setLearningRate(Number(event.target.value))} className="mt-2 w-32 accent-[var(--data-blue)]" />
        </label>
        <button type="button" onClick={train} disabled={running} className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          {running ? "Training…" : "Train sequence model"}
        </button>
        <button type="button" onClick={cancel} disabled={!running} className="rounded-lg border border-border px-3 py-2 text-sm disabled:opacity-40">
          Cancel
        </button>
        <button type="button" onClick={exportPython} disabled={!result} className="rounded-lg border border-border px-3 py-2 text-sm font-medium hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40">
          Export Python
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
        <div className="mt-4 space-y-4">
          <div className="grid gap-2 text-sm sm:grid-cols-3">
            <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Final validation accuracy</span><p className="mt-1 font-mono text-lg">{finalMetric ? `${(finalMetric.validation_accuracy * 100).toFixed(1)}%` : "—"}</p></div>
            <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Selected sequence probability</span><p className="mt-1 font-mono text-lg">{result.selected_probability.toFixed(4)}</p></div>
            <div className="rounded-lg border border-border bg-background p-3"><span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Backend / seed</span><p className="mt-1 font-mono text-lg">{result.runtime.backend} · {result.runtime.seed}</p></div>
          </div>
          <div>
            <h3 className="text-sm font-semibold">Input gradient magnitude per timestep (BPTT)</h3>
            <p className="mt-1 text-xs text-muted-foreground">|dL/dx_t| for the selected validation sequence — early timesteps fade in a simple RNN when their signal must survive many steps; compare LSTM at length 12–16.</p>
            <div className="mt-2 flex flex-wrap items-end gap-1" role="img" aria-label={`Per-timestep input gradient magnitudes: ${result.input_gradient_norms.map((value) => value.toExponential(1)).join(", ")}`}>
              {result.input_gradient_norms.map((value, index) => (
                <div key={index} className="flex flex-col items-center gap-1">
                  <div className="w-6 rounded-t transition-opacity duration-150 hover:opacity-75 motion-reduce:transition-none" title={`t${index}: |dL/dx| ${value.toExponential(1)}`} style={{ height: `${Math.max(3, (value / gradientMax) * 56)}px`, backgroundColor: "var(--data-amber)" }} />
                  <span className="font-mono text-[10px] text-muted-foreground">t{index}</span>
                </div>
              ))}
            </div>
            <p className="mt-1 font-mono text-[11px] text-muted-foreground">{result.input_gradient_norms.map((value) => value.toExponential(1)).join(" · ")}</p>
          </div>
          {result.hidden_states ? (
            <div>
              <h3 className="text-sm font-semibold">Simple-RNN hidden states (manual unroll matches the TF model)</h3>
              <p className="mt-1 text-xs text-muted-foreground">
                Selected sequence [{result.selected_sample.sequence.join(", ")}] → label {result.selected_sample.label}
                {result.manual_probability !== null ? ` · manual probability ${result.manual_probability.toFixed(6)} vs model ${result.selected_probability.toFixed(6)}` : ""}. Each row is h_t after consuming token t.
              </p>
              <div className="mt-2 overflow-x-auto rounded-lg border border-border">
                <table className="w-full min-w-[520px] text-left text-sm">
                  <caption className="sr-only">Hidden state vector after each timestep</caption>
                  <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Step</th><th className="px-3 py-2">Input</th><th className="px-3 py-2">h_t (first 8 units)</th></tr></thead>
                  <tbody className="divide-y divide-border">
                    {result.hidden_states.map((state, index) => (
                      <tr key={index}>
                        <th scope="row" className="px-3 py-2 font-medium">t{index}</th>
                        <td className="px-3 py-2 font-mono">{result.selected_sample.sequence[index] > 0 ? "+" : "−"}</td>
                        <td className="px-3 py-2 font-mono text-xs">{state.slice(0, 8).map((value) => value.toFixed(2)).join(" ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p className="text-xs text-muted-foreground">Gated-cell run (LSTM/GRU): gate-level state inspection (cell/input/forget gates for LSTM; update/reset gates for GRU) is not exposed by this lesson; the input-gradient bars above are the comparable BPTT evidence.</p>
          )}
        </div>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the sequence subsection: KaTeX recurrent-step/Jacobian formulas, accuracy-band prediction, step strip, expandable vanishing-gradient derivation, loss-chart highlighting, SVG + Python gradient-decay exports) · live computation uses only the current browser page. Next in the lab sequence: the transformer microscope (<a className="underline underline-offset-2" href="/labs/transformer">/labs/transformer</a>).</p>
    </section>
  );
}
