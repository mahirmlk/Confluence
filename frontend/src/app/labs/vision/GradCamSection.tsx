"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import type { ShapeSample, TextbookGradCamResult } from "./cnn-engine.cjs";

const ALPHA_TEX = "\\alpha_k^c=\\frac{1}{Z}\\sum_{i,j}\\frac{\\partial y^c}{\\partial A^k_{i,j}}";
const HEAT_TEX = "L^c=\\mathrm{ReLU}\\left(\\sum_k\\alpha_k^c A^k\\right)";
const GAP_IDENTITY_TEX = "\\alpha_k^c=\\frac{W_k^c}{H\\cdot W}\\quad\\mathrm{(GAP\\ head)}";

const GAP_CONFIG = { sampleCount: 300, epochs: 18, batchSize: 32, learningRate: 0.01, filters1: 8, filters2: 16, seed: 42 };
const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"];
const REGIONS = ["top-left", "top-right", "bottom-left", "bottom-right", "center"] as const;
type Region = (typeof REGIONS)[number];

interface TrainedInfo {
  final_accuracy: number;
  parameterCount: number;
  architecture: string;
  samples: ShapeSample[];
}

function peakRegion(heatmap: number[][]): Region {
  let best = -1;
  let bx = 0;
  let by = 0;
  heatmap.forEach((row, y) => row.forEach((v, x) => {
    if (v > best) { best = v; bx = x; by = y; }
  }));
  if (bx >= 6 && bx <= 9 && by >= 6 && by <= 9) return "center";
  const vertical = by < 8 ? "top" : "bottom";
  const horizontal = bx < 8 ? "left" : "right";
  return `${vertical}-${horizontal}` as Region;
}

export function GradCamSection() {
  const workerRef = useRef<Worker | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [training, setTraining] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [status, setStatus] = useState("Not trained yet — the GAP-head twin below is a separate model from the flatten CNN above.");
  const [error, setError] = useState("");
  const [trained, setTrained] = useState<TrainedInfo | null>(null);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [targetSel, setTargetSel] = useState("predicted");
  const [result, setResult] = useState<TextbookGradCamResult | null>(null);
  const [overlay, setOverlay] = useState(0.65);
  const [prediction, setPrediction] = useState("");
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeChannel, setActiveChannel] = useState<number | null>(null);

  useEffect(() => { setPredictionChecked(false); }, [sampleIndex, targetSel, trained]);
  useEffect(() => () => { workerRef.current?.terminate(); workerRef.current = null; }, []);

  const equationHtml = useMemo(() => ({
    alpha: katex.renderToString(ALPHA_TEX, { throwOnError: false }),
    heat: katex.renderToString(HEAT_TEX, { throwOnError: false }),
    identity: katex.renderToString(GAP_IDENTITY_TEX, { throwOnError: false }),
  }), []);

  const actualRegion = result ? peakRegion(result.heatmap) : null;
  const selectedSample = trained?.samples[sampleIndex] ?? null;

  const ensureWorker = () => {
    if (!workerRef.current) {
      const worker = new Worker(new URL("./cnn.worker.ts", import.meta.url), { type: "module", name: "confluence-cv-gradcam" });
      workerRef.current = worker;
      worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        const message = event.data;
        if (message.type === "gradcam-epoch") {
          const snapshot = message.snapshot as { epoch: number; validation_accuracy: number };
          setStatus(`Epoch ${snapshot.epoch}/${GAP_CONFIG.epochs} · validation accuracy ${(snapshot.validation_accuracy * 100).toFixed(1)}%`);
        } else if (message.type === "gradcam-trained") {
          setTrained({
            final_accuracy: message.final_accuracy as number,
            parameterCount: message.parameterCount as number,
            architecture: message.architecture as string,
            samples: message.samples as ShapeSample[],
          });
          setTraining(false);
          setStatus("GAP-head model trained and kept alive in the worker — pick a validation sample and compute Grad-CAM.");
        } else if (message.type === "gradcam-result") {
          setResult(message.result as TextbookGradCamResult);
          setExplaining(false);
          setStatus("Textbook Grad-CAM computed by backpropagation to the conv2 feature maps.");
        } else if (message.type === "error") {
          setError(String(message.message ?? "Grad-CAM worker failed."));
          setTraining(false);
          setExplaining(false);
          setStatus("Failed.");
        } else if (message.type === "canceled") {
          setTraining(false);
          setStatus("GAP training canceled.");
        }
      };
      worker.onerror = () => {
        setError("The Grad-CAM worker failed to start.");
        setTraining(false);
        setExplaining(false);
        setStatus("Failed.");
      };
    }
    return workerRef.current;
  };

  const train = () => {
    if (training) return;
    const worker = ensureWorker();
    setError("");
    setResult(null);
    setTraining(true);
    setStatus("Training GAP-head CNN on synthetic shapes…");
    worker.postMessage({ type: "gradcam-train", config: GAP_CONFIG });
  };

  const explain = () => {
    if (!trained || explaining || training) return;
    const worker = ensureWorker();
    setError("");
    setExplaining(true);
    setStatus("Backpropagating the class logit to conv2 feature maps…");
    worker.postMessage({
      type: "gradcam-explain",
      sampleIndex,
      targetClass: targetSel === "predicted" ? null : Number(targetSel),
    });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !selectedSample) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const size = 16;
    const cell = canvas.width / size;
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const gray = Math.round(Math.max(0, Math.min(1, selectedSample.pixels[y * size + x])) * 255);
        context.fillStyle = `rgb(${gray},${gray},${gray})`;
        context.fillRect(x * cell, y * cell, cell, cell);
        if (result) {
          const heat = result.heatmap[y]?.[x] ?? 0;
          context.fillStyle = `rgba(220, 38, 38, ${(heat * overlay).toFixed(3)})`;
          context.fillRect(x * cell, y * cell, cell, cell);
        }
      }
    }
    context.strokeStyle = "rgba(0,0,0,0.25)";
    for (let i = 0; i <= size; i += 1) {
      context.beginPath(); context.moveTo(i * cell, 0); context.lineTo(i * cell, canvas.height); context.stroke();
      context.beginPath(); context.moveTo(0, i * cell); context.lineTo(canvas.width, i * cell); context.stroke();
    }
  }, [selectedSample, result, overlay]);

  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "512");
    clone.setAttribute("height", "512");
    const text = new XMLSerializer().serializeToString(clone);
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "textbook-gradcam-heatmap.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    if (!result) return;
    const lines = [
      "# Recompute textbook Grad-CAM from the exported conv2 activations + channel weights.",
      "# (Activations/weights come from the trained GAP model in the worker; no retraining.)",
      `alphas = [${result.channelWeights.map((v) => v.toFixed(6)).join(", ")}]`,
      `feature_maps = ${JSON.stringify(result.featureMaps)}`,
      "rows = len(feature_maps[0]); cols = len(feature_maps[0][0])",
      "heat = [[max(0.0, sum(alphas[k] * feature_maps[k][r][c] for k in range(len(alphas))))",
      "         for c in range(cols)] for r in range(rows)]",
      "peak = max(heat[r][c] for r in range(rows) for c in range(cols)) or 1.0",
      "heat = [[v / peak for v in row] for row in heat]",
      "best = max(((heat[r][c], r, c) for r in range(rows) for c in range(cols)))",
      "print('low-resolution peak (value, row, col):', best)",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "textbook-gradcam-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const alphaMax = result ? Math.max(...result.channelWeights.map(Math.abs), 1e-12) : 1;
  const sortedChannels = result
    ? result.channelWeights.map((w, k) => ({ k, w })).sort((a, b) => Math.abs(b.w) - Math.abs(a.w))
    : [];

  return (
    <section className="card" aria-labelledby="gradcam-title" style={{ marginTop: "1rem" }}>
      <h2 id="gradcam-title">Textbook Grad-CAM · GAP-head twin network (live TensorFlow.js)</h2>
      <p>
        The flatten-head CNN above cannot use textbook Grad-CAM — its classifier weights vary per spatial position, so
        gradient pooling cancels the signal (that section shows the exact logit-contribution map instead). This twin keeps the
        same conv trunk and fixture but ends in <strong>global average pooling</strong>, the architecture Grad-CAM was
        designed for: gradients of the class logit w.r.t. conv2 feature maps are pooled into one weight per channel, the
        maps are combined and ReLU&apos;d, then upsampled. A heatmap is an explanation aid for one logit — it highlights
        regions whose features increase that score; it is not proof the model &quot;saw&quot; only there.
      </p>

      <section aria-labelledby="gradcam-predict-title" className="mt-4 rounded-lg border border-border bg-card p-4">
        <h3 id="gradcam-predict-title" className="text-sm font-semibold">Predict before you explain</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the selected sample and target class, predict where the Grad-CAM peak (hottest cell) will land, then compute it and check.
          Changing the sample or target resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Grad-CAM peak region prediction">
          <label className="text-sm text-muted-foreground" htmlFor="gradcam-prediction">Peak will be
            <select id="gradcam-prediction" value={prediction} onChange={(event) => { setPrediction(event.target.value); setPredictionChecked(false); }} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
              <option value="">Choose a region</option>
              {REGIONS.map((region) => <option key={region} value={region}>{region}</option>)}
            </select>
          </label>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualRegion} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualRegion && (
          <p role="status" className="mt-2 text-sm">{prediction === actualRegion
            ? `Correct: the measured peak lies in the ${actualRegion} (target ${CLASS_LABELS[result?.targetClass ?? 0]}, p=${result?.classProbability.toFixed(3)}).`
            : `Not this time: the measured peak lies in the ${actualRegion}. Compare it with the true shape pixels on the canvas.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Train the GAP-head CNN</strong> — same seeded fixture as above.</li>
          <li><strong className="text-foreground">2. Backpropagate the logit</strong> — real gradients to conv2 maps, pooled per channel.</li>
          <li><strong className="text-foreground">3. Weight, ReLU, upsample</strong> — hottest cell is the measured peak.</li>
        </ol>
      </section>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="button" onClick={train} disabled={training} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">
          {training ? "Training…" : trained ? "Retrain GAP model" : "Train GAP-head model"}
        </button>
        <span role="status" className="text-xs text-muted-foreground">{status}</span>
      </div>
      <p className="mt-2 text-xs text-muted-foreground">
        Fixed config: {GAP_CONFIG.sampleCount} samples · {GAP_CONFIG.epochs} epochs · batch {GAP_CONFIG.batchSize} · lr {GAP_CONFIG.learningRate} · conv filters {GAP_CONFIG.filters1}/{GAP_CONFIG.filters2} · seed {GAP_CONFIG.seed}
        {trained ? ` · validation accuracy ${(trained.final_accuracy * 100).toFixed(1)}% · ${trained.parameterCount} parameters · ${trained.architecture}` : ""}
      </p>
      {error && <p role="alert" className="mt-2 text-sm text-red-700">{error}</p>}

      {trained && (
        <>
          <div className="mt-4 flex flex-wrap items-end gap-4">
            <label className="text-sm">
              <span className="text-muted-foreground">Validation sample</span>
              <select aria-label="Grad-CAM sample" value={sampleIndex} onChange={(event) => { setSampleIndex(Number(event.target.value)); setResult(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                {trained.samples.map((sample, index) => (
                  <option key={sample.id} value={index}>#{index} · true: {CLASS_LABELS[sample.label]}</option>
                ))}
              </select>
            </label>
            <label className="text-sm">
              <span className="text-muted-foreground">Target class</span>
              <select aria-label="Grad-CAM target class" value={targetSel} onChange={(event) => { setTargetSel(event.target.value); setResult(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
                <option value="predicted">predicted class</option>
                {CLASS_LABELS.map((label, index) => <option key={label} value={index}>{label}</option>)}
              </select>
            </label>
            <button type="button" onClick={explain} disabled={explaining || training} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">
              {explaining ? "Backpropagating…" : "Compute Grad-CAM"}
            </button>
            <label className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Heat overlay</span><output className="font-mono">{overlay.toFixed(2)}</output></span>
              <input aria-label="Grad-CAM overlay opacity" type="range" min={0} max={1} step={0.05} value={overlay} onChange={(event) => setOverlay(Number(event.target.value))} className="mt-2 w-36 accent-blue-600" />
            </label>
          </div>

          <div className="mt-4 grid gap-4 sm:grid-cols-2">
            <figure>
              <canvas ref={canvasRef} width={256} height={256} className="h-auto w-full max-w-xs rounded-lg border border-border" role="img" aria-label="Selected synthetic image with Grad-CAM heat overlay" />
              <figcaption className="mt-2 text-xs text-muted-foreground">
                {selectedSample ? `Sample #${sampleIndex} · true label: ${CLASS_LABELS[selectedSample.label]}` : ""}
                {result ? ` · predicted: ${CLASS_LABELS[result.predictedClass]} · target: ${CLASS_LABELS[result.targetClass]} (p=${result.classProbability.toFixed(3)})` : ""}
              </figcaption>
            </figure>
            <div>
              <h3 className="text-sm font-semibold">Channel weights α (by |α|)</h3>
              {result ? (
                <ol className="mt-2 space-y-1" aria-label="Grad-CAM channel weights">
                  {sortedChannels.map(({ k, w }) => (
                    <li key={k} style={activeChannel !== null && activeChannel !== k ? { opacity: 0.15 } : undefined} className="flex items-center gap-2 text-sm">
                      <button type="button" aria-pressed={activeChannel === k} onClick={() => setActiveChannel((current) => (current === k ? null : k))} className={`inline-flex items-center rounded px-1 font-mono text-xs ${activeChannel === k ? "bg-secondary text-foreground" : ""}`}>ch {k}</button>
                      <span className="h-3 flex-1 rounded bg-secondary">
                        <span className="block h-3 rounded" style={{ width: `${Math.max(2, (Math.abs(w) / alphaMax) * 100)}%`, backgroundColor: w >= 0 ? "#2563eb" : "#94a3b8" }} />
                      </span>
                      <span className="w-28 shrink-0 font-mono text-xs">{w >= 0 ? "+" : ""}{w.toFixed(4)} · W={(result.classifierWeights[k] ?? 0).toFixed(3)}</span>
                    </li>
                  ))}
                </ol>
              ) : (
                <p className="mt-2 text-sm text-muted-foreground">Compute Grad-CAM to see the measured channel weights and their exact classifier-weight counterparts.</p>
              )}
              <p className="mt-3 text-xs leading-5 text-muted-foreground">
                <span role="math" aria-label="Grad-CAM channel weight" dangerouslySetInnerHTML={{ __html: equationHtml.alpha }} />{" · "}
                <span role="math" aria-label="Grad-CAM heatmap" dangerouslySetInnerHTML={{ __html: equationHtml.heat }} />{" · "}
                <span role="math" aria-label="GAP identity" dangerouslySetInnerHTML={{ __html: equationHtml.identity }} />
              </p>
              <details className="mt-3 rounded-md border border-border p-3 text-xs leading-5 text-muted-foreground">
                <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): why GAP makes the weights exact, and why the flatten head cannot</summary>
                <p className="mt-2">
                  With global average pooling the class logit is y<sup>c</sup> = (1/Z)Σ<sub>i,j,k</sub> W<sub>k</sub><sup>c</sup> A<sup>k</sup><sub>i,j</sub> + b<sup>c</sup>,
                  so ∂y<sup>c</sup>/∂A<sup>k</sup><sub>i,j</sub> = W<sub>k</sub><sup>c</sup>/Z at every position — pooling those gradients (the textbook
                  α) returns the classifier weights themselves, divided by Z = H·W. The bars above show both sides measured independently
                  (backpropagated α left, classifier W right) so you can verify the identity rather than trust it. Flatten destroys this:
                  each (position, channel) pair has its own weight, position-pooled gradients cancel across positions with mixed signs,
                  and the honest object becomes the per-position logit-contribution map shown in the CNN section above. Grad-CAM also
                  inherits the usual attribution caveats: it is sensitive to the chosen layer and target class, saturates through ReLU,
                  and localizes &quot;features that raise this logit&quot;, not a causal account of the decision.
                </p>
              </details>
              {result && (
                <div className="mt-3 flex flex-wrap gap-2">
                  <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export heatmap SVG</button>
                  <button type="button" onClick={exportPython} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export Python</button>
                </div>
              )}
            </div>
          </div>

          {result && (
            <svg ref={svgRef} viewBox="0 0 256 256" width={256} height={256} className="hidden" aria-hidden="true">
              {result.heatmap.flatMap((row, y) => row.map((v, x) => (
                <rect key={`${y}-${x}`} x={x * 16} y={y * 16} width={16} height={16} fill={`rgba(220,38,38,${v.toFixed(3)})`} />
              )))}
            </svg>
          )}
        </>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the Grad-CAM subsection: KaTeX α/heat/GAP-identity formulas, peak-region prediction, step strip, expandable GAP-vs-flatten derivation, channel highlighting, SVG + Python exports; trained-model accuracy and weights measured live in the worker) · synthetic fixture only, no pretrained weights or photos. Next below: <a className="underline underline-offset-2" href="#detection-title">object detection geometry</a>.</p>
    </section>
  );
}
