"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  PRETRAINED_DENOISER_SHA256,
  PRETRAINED_DIFFUSION_CARD,
} from "@confluence/generative-core/pretrained-diffusion";

const EPS_TEX = "\\hat{\\epsilon}=\\epsilon_\\theta(x_t,t)";
const X0_TEX = "\\hat{x}_0=\\frac{x_t-\\sqrt{1-\\bar{\\alpha}_t}\\,\\hat{\\epsilon}}{\\sqrt{\\bar{\\alpha}_t}}";

interface SampleFrame { timestep: number; image: number[] }
interface SampleResult {
  image: number[];
  frames: SampleFrame[];
  nfe: number;
  seed: number;
  elapsedMs: number;
}

type Orientation = "horizontal" | "vertical" | "neither";

function measureOrientation(image: number[]): Orientation {
  const size = 16;
  const rowEnergy = new Array<number>(size).fill(0);
  const colEnergy = new Array<number>(size).fill(0);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const v = Math.max(0, image[y * size + x] ?? 0);
      rowEnergy[y] += v;
      colEnergy[x] += v;
    }
  }
  const variance = (values: number[]) => {
    const mean = values.reduce((s, v) => s + v, 0) / values.length;
    return values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length;
  };
  const rowVar = variance(rowEnergy);
  const colVar = variance(colEnergy);
  const total = rowVar + colVar;
  if (total <= 0) return "neither";
  // A horizontal bar concentrates energy in a few rows -> high row variance.
  if (rowVar / total > 0.62) return "horizontal";
  if (colVar / total > 0.62) return "vertical";
  return "neither";
}

function GrayCanvas({ pixels, size = 72, label }: { pixels: number[]; size?: number; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, 16, 16);
    pixels.forEach((value, index) => {
      const normalized = Math.max(0, Math.min(1, (value + 1) / 2));
      const shade = Math.round(255 - normalized * 235);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(index % 16, Math.floor(index / 16), 1, 1);
    });
  }, [pixels]);
  return <canvas ref={ref} width={16} height={16} style={{ width: size, height: size, imageRendering: "pixelated" }} aria-label={label} role="img" />;
}

export function PretrainedReplaySection() {
  const workerRef = useRef<Worker | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [seed, setSeed] = useState(42);
  const [result, setResult] = useState<SampleResult | null>(null);
  const [activeFrame, setActiveFrame] = useState<number | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState("");
  const [predictionChecked, setPredictionChecked] = useState(false);

  useEffect(() => { setPredictionChecked(false); }, [seed]);
  useEffect(() => () => { workerRef.current?.terminate(); workerRef.current = null; }, []);

  const equationHtml = useMemo(() => ({
    eps: katex.renderToString(EPS_TEX, { throwOnError: false }),
    x0: katex.renderToString(X0_TEX, { throwOnError: false }),
  }), []);

  const actualOrientation = result ? measureOrientation(result.image) : null;
  const shownFrame = result
    ? (activeFrame !== null ? result.frames[activeFrame] : undefined) ?? result.frames[result.frames.length - 1]
    : undefined;

  const run = () => {
    if (running) return;
    workerRef.current?.terminate();
    const worker = new Worker(new URL("./pretrained-diffusion.worker.ts", import.meta.url), { type: "module", name: "confluence-gen-pretrained" });
    workerRef.current = worker;
    setError("");
    setRunning(true);
    setActiveFrame(null);
    worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
      const message = event.data;
      if (message.type === "result") {
        setResult({
          image: message.image as number[],
          frames: message.frames as SampleFrame[],
          nfe: message.nfe as number,
          seed: message.seed as number,
          elapsedMs: message.elapsedMs as number,
        });
        setRunning(false);
      } else if (message.type === "error") {
        setError(String(message.message ?? "Pretrained sampling failed."));
        setRunning(false);
      }
    };
    worker.onerror = () => {
      setError("The pretrained-diffusion worker failed to start.");
      setRunning(false);
    };
    worker.postMessage({ type: "sample", seed, frameEvery: 10 });
  };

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
    anchor.download = "pretrained-diffusion-final.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const exportPython = () => {
    if (!result) return;
    const lines = [
      "# Recompute the measured orientation score from the exported final image.",
      "# (Sampler honored the recorded seed; this script does not re-run the denoiser.)",
      `seed = ${result.seed}`,
      `image = ${JSON.stringify(result.image.map((v) => Math.round(v * 1e6) / 1e6))}`,
      "size = 16",
      "row_energy = [sum(max(0.0, image[y*size+x]) for x in range(size)) for y in range(size)]",
      "col_energy = [sum(max(0.0, image[y*size+x]) for y in range(size)) for x in range(size)]",
      "def variance(values):",
      "    mean = sum(values) / len(values)",
      "    return sum((v - mean) ** 2 for v in values) / len(values)",
      "rv, cv = variance(row_energy), variance(col_energy)",
      "print('row share', rv / (rv + cv) if rv + cv else 0)",
      "print('measured orientation:', 'horizontal' if rv / (rv + cv) > 0.62 else 'vertical' if cv / (rv + cv) > 0.62 else 'neither')",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "pretrained-diffusion-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section className="mt-8 border-t border-border pt-6" aria-labelledby="pretrained-replay-title">
      <h2 id="pretrained-replay-title" className="text-lg font-semibold">Pretrained replay · sampling from a learned denoiser</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Everything above samples from exact posteriors of a finite dataset — no network was ever trained. This subsection
        replays sampling from a denoiser <strong className="text-foreground">pretrained offline</strong> by the committed,
        reproducible script <span className="font-mono">scripts/train-pretrained-denoiser.cjs</span> on seeded synthetic
        shapes (drawn 16×16, downsampled to a native 8×8 model; 800 samples, {PRETRAINED_DIFFUSION_CARD.timesteps} diffusion steps, ε-prediction MLP; displays are nearest-upsampled ×2). The
        weights ship as a pinned artifact (sha256 <span className="font-mono">{PRETRAINED_DENOISER_SHA256.slice(0, 12)}…</span>,
        verified in tests) and the browser replays DDPM ancestral sampling with a pure-JS copy of the identical forward pass.
        Honest scope: this is a small fixture-trained model for teaching replay mechanics — not a foundation image model,
        and its samples are only as good as its measured training loss (see the model card in the ledger/PR).
      </p>

      <section className="mt-4 rounded-lg border border-border bg-card p-4" aria-labelledby="pretrained-replay-predict-title">
        <h3 id="pretrained-replay-predict-title" className="text-sm font-semibold">Predict before you sample</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the current seed, predict the dominant orientation of the final image (row-profile vs column-profile energy
          of the bright pixels), then run the sampler and check against the measured score. Changing the seed resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Final image orientation prediction">
          <label className="text-sm text-muted-foreground" htmlFor="pretrained-replay-prediction">Final image will be
            <select id="pretrained-replay-prediction" value={prediction} onChange={(event) => { setPrediction(event.target.value); setPredictionChecked(false); }} className="ml-2 rounded-md border border-border bg-background px-2 py-1.5 text-foreground">
              <option value="">Choose an orientation</option>
              <option value="horizontal">horizontal-bar dominant</option>
              <option value="vertical">vertical-bar dominant</option>
              <option value="neither">neither dominates</option>
            </select>
          </label>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !actualOrientation} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && actualOrientation && (
          <p role="status" className="mt-2 text-sm">{prediction === actualOrientation
            ? `Correct: the measured final image is ${actualOrientation}-dominant at seed ${result?.seed}.`
            : `Not this time: the measured final image is ${actualOrientation}-dominant at seed ${result?.seed}. The frames below are the actual sampler trajectory for that seed.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Start from pure noise</strong> — seeded Gaussian, recorded seed.</li>
          <li><strong className="text-foreground">2. Denoise 100 steps</strong> — learned ε-net predictions, ancestral updates.</li>
          <li><strong className="text-foreground">3. Read the final frame</strong> — measured orientation, NFE and wall time.</li>
        </ol>
      </section>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Sampler seed</span>
          <input aria-label="Pretrained sampler seed" type="number" min={0} max={4294967295} value={seed} onChange={(event) => { setSeed(Math.max(0, Math.min(4294967295, Number(event.target.value) || 0))); setResult(null); setActiveFrame(null); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5 font-mono" />
        </label>
        <button type="button" onClick={run} disabled={running} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">
          {running ? "Sampling…" : "Sample from pretrained denoiser"}
        </button>
        <span role="status" className="text-xs text-muted-foreground">
          {result ? `seed ${result.seed} · ${result.nfe} denoiser evaluations · ${result.elapsedMs} ms in worker` : ""}
        </span>
      </div>
      {error && <p role="alert" className="mt-2 text-sm text-red-700">{error}</p>}

      {result && shownFrame && (
        <div className="mt-4 grid gap-4 sm:grid-cols-[auto_1fr]">
          <figure>
            <GrayCanvas pixels={shownFrame.image} size={192} label={`Diffusion frame at timestep ${shownFrame.timestep}`} />
            <figcaption className="mt-2 text-xs text-muted-foreground">
              timestep {shownFrame.timestep} {activeFrame === null ? "(final)" : ""}
            </figcaption>
          </figure>
          <div>
            <h3 className="text-sm font-semibold">Sampler trajectory (every 10 steps)</h3>
            <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label="Diffusion trajectory frames">
              {result.frames.map((frame, index) => (
                <button
                  key={frame.timestep}
                  type="button"
                  aria-pressed={activeFrame === index}
                  onClick={() => setActiveFrame(index)}
                  style={{ opacity: activeFrame === null || activeFrame === index ? 1 : 0.45 }}
                  className={`rounded border px-1 py-1 ${activeFrame === index ? "border-foreground" : "border-border"}`}
                >
                  <GrayCanvas pixels={frame.image} size={48} label={`Frame at timestep ${frame.timestep}`} />
                  <span className="block text-center font-mono text-[10px] text-muted-foreground">t={frame.timestep}</span>
                </button>
              ))}
            </div>
            <p className="mt-3 text-xs leading-5 text-muted-foreground">
              <span role="math" aria-label="epsilon prediction" dangerouslySetInnerHTML={{ __html: equationHtml.eps }} />{" · "}
              <span role="math" aria-label="predicted clean image" dangerouslySetInnerHTML={{ __html: equationHtml.x0 }} />
            </p>
            <details className="mt-3 rounded-md border border-border p-3 text-xs leading-5 text-muted-foreground">
              <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): what was pretrained, and what replay does and does not prove</summary>
              <p className="mt-2">
                Training minimized E‖ε − ε<sub>θ</sub>(x<sub>t</sub>, t)‖² over the seeded shape fixture with t uniform and
                x<sub>t</sub> = √ᾱ<sub>t</sub>x<sub>0</sub> + √(1−ᾱ<sub>t</sub>)ε — the same forward schedule the sampler reverses.
                Each replay step predicts the added noise, forms x̂<sub>0</sub> by the identity above, then takes the exact DDPM
                posterior step to t−1 (plus σ<sub>t</sub>·z noise except at t=0). Unlike the finite-dataset sections above, no
                closed-form posterior over training images exists here: the network amortizes denoising into its weights, which is
                precisely the production mechanism at toy scale — including its failure mode, since a fixture-trained net can only
                ever replay variations of bars and pluses. The pinned sha256 and recorded seed/NFE/elapsed time are the provenance
                record: same artifact + same seed reproduces this exact trajectory bit-for-bit in the tests.
              </p>
            </details>
            <div className="mt-3 flex flex-wrap gap-2">
              <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export final frame SVG</button>
              <button type="button" onClick={exportPython} className="rounded border border-border px-2 py-1 text-xs hover:bg-secondary">Export Python</button>
            </div>
          </div>
        </div>
      )}

      {result && (
        <svg ref={svgRef} viewBox="0 0 256 256" width={256} height={256} className="hidden" aria-hidden="true">
          {result.image.map((v, i) => {
            const shade = Math.round(255 - Math.max(0, Math.min(1, (v + 1) / 2)) * 235);
            return <rect key={i} x={(i % 16) * 16} y={Math.floor(i / 16) * 16} width={16} height={16} fill={`rgb(${shade},${shade},${shade})`} />;
          })}
        </svg>
      )}

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the pretrained-replay subsection: KaTeX ε/x̂₀ identities, orientation prediction, step strip, expandable training-objective derivation, trajectory-frame highlighting, SVG + Python exports; seed/NFE/time measured from the worker run) · weights are a pinned synthetic-fixture artifact (sha256 in the model card), not a foundation model. Back to the <a className="underline underline-offset-2" href="#diffusion-mode-context-title">diffusion lesson above</a>.</p>
    </section>
  );
}
