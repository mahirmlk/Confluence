"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  evaluateGenerated,
  generateImages,
  makeImageDataset,
  type GeneratedImage,
  type ImageDiffusionDatasetItem,
} from "./image-diffusion-core.mjs";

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

  return (
    <section aria-labelledby="image-diffusion-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="image-diffusion-title" className="text-base font-semibold">Image diffusion · exact posteriors on a finite 16×16 dataset</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Forward Gaussian noising (64-step lab schedule) applied per pixel to seeded shape images, then reversed from pure noise.
        Because the dataset is finite and known, both samplers use <strong className="text-foreground">exact posteriors over dataset items</strong> — no denoising network is trained.
        That exposes the finite-data limit honestly: ancestral sampling returns dataset items verbatim (memorization by construction, measured below), while DDIM’s posterior-mean images blur toward dataset averages as NFE grows.
        Real diffusion generalizes because it fits a smooth score over effectively unlimited data; this toy shows why that fitting step — not the sampler algebra — is the hard part.
      </p>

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
          <div className="grid grid-cols-4 gap-3 max-md:grid-cols-3" aria-label="Generated images">
            {generated.slice(0, 12).map((gen, i) => (
              <figure key={i} className="text-center">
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
        </div>
      )}
    </section>
  );
}
