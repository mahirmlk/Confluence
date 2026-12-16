"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import {
  evaluateGenerated,
  generateImages,
  makeImageDataset,
  type GeneratedImage,
  type ImageDiffusionDatasetItem,
} from "@confluence/generative-core/image-diffusion-core";

const POST_TEX = "p(k\\mid x_t)\\propto\\exp\\left(-\\frac{\\|x_t-\\sqrt{\\bar{\\alpha}_t}\\,x^{(k)}\\|^2}{2(1-\\bar{\\alpha}_t)}\\right)";
const MEAN_TEX = "\\hat{x}_0=\\sum_k p(k\\mid x_t)\\,x^{(k)}";

function ImageCanvas({ pixels, size = 72, label }: { pixels: number[]; size?: number; label: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, 16, 16);
    pixels.forEach((value, index) => {
      const shade = Math.round(255 - Math.max(0, Math.min(1, value)) * 215);
      ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
      ctx.fillRect(index % 16, Math.floor(index / 16), 1, 1);
    });
  }, [pixels]);
  return <canvas ref={ref} width={16} height={16} style={{ width: size, height: size, imageRendering: "pixelated" }} aria-label={label} role="img" />;
}

export function ImageDiffusionSection() {
  const [method, setMethod] = useState<"ancestral" | "ddim">("ddim");
  const [nfe, setNfe] = useState(16);
  const [generated, setGenerated] = useState<GeneratedImage[]>([]);
  const [dataset, setDataset] = useState<ImageDiffusionDatasetItem[]>([]);
  const [error, setError] = useState("");
  const [prediction, setPrediction] = useState<"copies" | "none" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activeKind, setActiveKind] = useState<"memorized" | "mean" | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [method, nfe]);
  const equationHtml = useMemo(() => ({
    post: katex.renderToString(POST_TEX, { throwOnError: false }),
    mean: katex.renderToString(MEAN_TEX, { throwOnError: false }),
  }), []);

  const datasetPreview = useMemo(() => dataset.slice(0, 6), [dataset]);

  const run = () => {
    setError("");
    try {
      const outcome = generateImages({ method, nfe, samples: 24, seed: 1000 });
      setDataset(outcome.dataset);
      setGenerated(outcome.generated);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Image generation failed.");
    }
  };

  const evaluation = useMemo(
    () => (generated.length && dataset.length ? evaluateGenerated(generated, dataset) : null),
    [generated, dataset],
  );
  const previewDataset = useMemo(() => makeImageDataset(96, 42).slice(0, 6), []);
  const actualCopies: "copies" | "none" | null = !evaluation ? null : evaluation.memorizedFraction > 0 ? "copies" : "none";
  const exportPython = () => {
    if (!evaluation) return;
    const referenced = [...new Set(generated.filter((gen) => gen.memorized).map((gen) => gen.datasetIndex))];
    const refItems = referenced.map((index) => `(${index}, [${(dataset[index]?.pixels ?? []).map((value) => value.toFixed(4)).join(", ")}])`).join(", ");
    const lines = [
      "# Verify memorization flags for the displayed generations in plain Python.",
      `generated = [${generated.map((gen) => `([${gen.pixels.map((value) => value.toFixed(4)).join(", ")}], ${gen.memorized ? "True" : "False"}, ${gen.datasetIndex})`).join(", ")}]`,
      `referenced = {${refItems}}`,
      "fraction = sum(1 for _, mem, _ in generated if mem) / len(generated)",
      `print(f"memorized fraction recomputed={fraction:.4f} lesson computed: {evaluation.memorizedFraction.toFixed(4)}")`,
      "for pixels, mem, idx in generated:",
      "    if mem:",
      "        max_diff = max(abs(a - b) for a, b in zip(pixels, referenced[idx]))",
      "        assert max_diff < 1e-3, 'memorized item must equal its dataset source'",
      "print('memorized copies match their dataset sources exactly (within rounding)')",
      `print(f"lesson mean nearest-dataset MSE (full dataset, not recomputed here): {evaluation.meanNearestDistance.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "image-diffusion-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  return (
    <section aria-labelledby="image-diffusion-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="image-diffusion-title" className="text-base font-semibold">Image diffusion · exact posteriors on a finite 16×16 dataset</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Forward Gaussian noising (64-step lab schedule) applied per pixel to seeded shape images, then reversed from pure noise.
        Because the dataset is finite and known, both samplers use <strong className="text-foreground">exact posteriors over dataset items</strong> — no denoising network is trained.
        That exposes the finite-data limit honestly: ancestral sampling returns dataset items verbatim (memorization by construction, measured below), while DDIM’s posterior-mean images blur toward dataset averages as NFE grows.
        Real diffusion generalizes because it fits a smooth score over effectively unlimited data; this toy shows why that fitting step — not the sampler algebra — is the hard part.
      </p>
      <p className="mt-2 overflow-x-auto text-sm leading-7">Exact finite-dataset posterior <span role="math" aria-label="dataset posterior" dangerouslySetInnerHTML={{ __html: equationHtml.post }} />, and DDIM steps through the posterior-mean image <span role="math" aria-label="posterior mean image" dangerouslySetInnerHTML={{ __html: equationHtml.mean }} />.</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="image-predict-title">
        <h3 id="image-predict-title" className="text-sm font-semibold">Predict before you generate</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current sampler and NFE, predict whether any of the 24 generated images will be an exact verbatim copy of a dataset item. The check grades against the measured memorized fraction. Changing sampler or NFE resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Memorization prediction">
          <button type="button" aria-pressed={prediction === "copies"} onClick={() => { setPrediction("copies"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "copies" ? "bg-secondary" : ""}`}>some exact copies</button>
          <button type="button" aria-pressed={prediction === "none"} onClick={() => { setPrediction("none"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "none" ? "bg-secondary" : ""}`}>none — all blends</button>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !evaluation} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && evaluation && actualCopies && (
          <p role="status" className="mt-2 text-sm">{prediction === actualCopies
            ? `Correct: memorized fraction is ${(evaluation.memorizedFraction * 100).toFixed(0)}% (mean nearest MSE ${evaluation.meanNearestDistance.toFixed(4)}).`
            : `Not this time: memorized fraction is ${(evaluation.memorizedFraction * 100).toFixed(0)}%. Ancestral sampling ends on a point-mass posterior over one item (verbatim copy); DDIM averages posterior means, so exact copies cannot occur.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Noise the dataset forward</strong> — per-pixel Gaussian at the 64-step lab schedule.</li>
          <li><strong className="text-foreground">2. Reverse from pure noise</strong> — exact posterior over the 96 known items, no network.</li>
          <li><strong className="text-foreground">3. Measure memorization</strong> — nearest-dataset MSE and exact-copy fraction expose the finite-data limit.</li>
        </ol>
      </div>

      <div className="mt-3 flex flex-wrap gap-3" aria-label="Training dataset preview (first 6 of 96)">
        {(datasetPreview.length ? datasetPreview : previewDataset).map((item) => (
          <figure key={item.id} className="text-center">
            <ImageCanvas pixels={item.pixels} size={48} label={`Dataset image ${item.id}, class ${item.label}`} />
            <figcaption className="text-[11px] text-muted-foreground">class {item.label}</figcaption>
          </figure>
        ))}
      </div>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Sampler</span>
          <select aria-label="Image diffusion sampler" value={method} onChange={(event) => { setMethod(event.target.value as "ancestral" | "ddim"); setGenerated([]); }} className="mt-1 block rounded-full border border-border bg-background px-3.5 py-1.5 text-sm">
            <option value="ddim">DDIM (posterior-mean, deterministic)</option>
            <option value="ancestral">Ancestral (exact posterior sampling)</option>
          </select>
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Reverse steps (NFE)</span><output className="font-mono">{nfe}</output></span>
          <input aria-label="Image diffusion steps" type="range" min={2} max={64} step={2} value={nfe} onChange={(event) => setNfe(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
        </label>
        <button type="button" onClick={run} className="rounded-full bg-foreground px-5 py-2.5 text-sm font-semibold text-background shadow-card transition-[transform,opacity] duration-150 hover:scale-[1.02] active:scale-[0.98]">
          Generate from noise
        </button>
      </div>
      {error && <p className="mt-2 rounded border border-destructive/40 px-3 py-2 text-sm text-destructive" role="alert">{error}</p>}

      {generated.length > 0 && evaluation && (
        <div className="mt-4 space-y-4">
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Generated kind highlighting and export">
            <span className="font-medium">Highlight:</span>
            <button type="button" aria-pressed={activeKind === "memorized"} onClick={() => setActiveKind((current) => (current === "memorized" ? null : "memorized"))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary ${activeKind === "memorized" ? "bg-secondary text-foreground" : ""}`}>memorized copies</button>
            <button type="button" aria-pressed={activeKind === "mean"} onClick={() => setActiveKind((current) => (current === "mean" ? null : "mean"))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary ${activeKind === "mean" ? "bg-secondary text-foreground" : ""}`}>posterior means</button>
            <button type="button" onClick={exportPython} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary">Export Python</button>
          </div>
          <div className="grid grid-cols-4 gap-3 max-md:grid-cols-3" aria-label="Generated images">
            {generated.slice(0, 12).map((gen, i) => (
              <figure key={i} style={activeKind !== null && activeKind !== (gen.memorized ? "memorized" : "mean") ? { opacity: 0.15 } : undefined} className="text-center">
                <ImageCanvas pixels={gen.pixels} label={`Generated image ${i + 1}${gen.memorized ? " (exact dataset copy)" : ""}`} />
                <figcaption className="mt-1 font-mono text-[11px] text-muted-foreground">
                  {gen.memorized ? `= dataset #${gen.datasetIndex}` : "posterior mean"}
                </figcaption>
              </figure>
            ))}
          </div>
          <dl className="grid gap-2 text-sm sm:grid-cols-3" role="status">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean nearest-dataset MSE</dt><dd className="mt-1 font-mono text-base">{evaluation.meanNearestDistance.toFixed(4)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Memorized fraction</dt><dd className="mt-1 font-mono text-base">{(evaluation.memorizedFraction * 100).toFixed(0)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Template class shares</dt><dd className="mt-1 font-mono text-base">{evaluation.templateClassShares.map((v) => v.toFixed(2)).join(" / ")}</dd></div>
          </dl>
          <p className="text-xs text-muted-foreground">
            {method === "ancestral"
              ? "Ancestral returns exact dataset items at t=0 by construction (the final posterior is a point mass on the sampled item) — memorization fraction 100% is the finite-dataset signature, not a bug. Its class shares skew because posterior sampling from pure noise weights classes unevenly through the chain."
              : "DDIM here never copies an item: it averages under the posterior, so samples blur toward class-mean images as NFE shrinks or grow sharper near dataset items as NFE rises — watch nearest-distance fall with more steps in the comparison above the fold."}
          </p>
          <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): finite-dataset posterior, point-mass ending, and posterior-mean blur</summary>
            <p className="mt-2">
              The data distribution here is the empirical distribution over 96 known images with uniform prior, so Bayes&apos; rule gives p(k|x_t) ∝ p(x_t|x⁽ᵏ⁾) — a Gaussian likelihood whose mean is √ᾱ_t·x⁽ᵏ⁾ and variance (1−ᾱ_t)I per pixel, hence the softmax-over-squared-distances weights above. Ancestral sampling draws an item from these weights at each reverse step and samples the previous-time image from the exact component conditional; at the final step the conditional collapses to the sampled item itself, so every ancestral output is a verbatim dataset copy by construction. DDIM instead steps through the posterior mean x̂₀=Σ w_k x⁽ᵏ⁾: a weighted average of dataset images that blurs whenever posterior mass is spread, sharpening only as x_t approaches one item. Real diffusion replaces the finite posterior with a learned smooth score over effectively unlimited data — that fitting step, not sampler algebra, is what generalizes beyond memorization.
            </p>
          </details>
          <p className="text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the image-diffusion subsection: KaTeX posterior/mean formulas, memorization prediction, step strip, expandable finite-dataset derivation, kind highlighting, Python flag verification) · live computation uses only the current browser page. Next in the curriculum: reinforcement learning (<a className="underline underline-offset-2" href="/labs/reinforcement">/labs/reinforcement</a>). <strong className="text-foreground">Generative page complete with this subsection (diffusion + flow + VAE/GAN + guidance + sampler + image).</strong></p>
        </div>
      )}
    </section>
  );
}
