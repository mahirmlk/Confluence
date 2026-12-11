"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { makeTinyShapeImage, runViTPatchPass } from "@/lib/vision/vit-core.mjs";

const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"] as const;

function ImageCanvas({ pixels, label, size = 128 }: { pixels: number[]; label: string; size?: number }) {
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

export function VitSection() {
  const [shapeClass, setShapeClass] = useState(2);
  const [patchSize, setPatchSize] = useState(4);
  const [dModel, setDModel] = useState(16);
  const [useCls, setUseCls] = useState(true);
  const [selectedToken, setSelectedToken] = useState(0);

  const pixels = useMemo(() => makeTinyShapeImage(shapeClass, 42), [shapeClass]);
  const pass = useMemo(
    () => runViTPatchPass(pixels, { patchSize, dModel, useCls, seed: 42 }),
    [pixels, patchSize, dModel, useCls],
  );
  const clampedSelected = Math.min(selectedToken, pass.tokenCount - 1);
  const attentionRow = pass.attentionWeights[clampedSelected] ?? [];
  const maxWeight = Math.max(...attentionRow, 1e-12);
  const tokenLabel = (index: number) => (useCls && index === 0 ? "CLS" : `patch ${index - (useCls ? 1 : 0)}`);

  return (
    <section className="card" aria-labelledby="vit-title" style={{ marginTop: "1rem" }}>
      <h2 id="vit-title">Vision Transformer mechanics · patches → embeddings → attention (untrained)</h2>
      <p>
        The same synthetic shapes as the CNN sections, tokenized the ViT way: the 16×16 image is cut into
        patches, each flattened and linearly projected to a token, position embeddings are added, and one
        bidirectional self-attention block mixes the tokens. Projections here are <strong>seeded random initializations, not trained weights</strong> —
        nothing was learned from data, so attention patterns show routing mechanics (softmax rows, CLS aggregation, token homogenization under mixing),
        not learned visual understanding. A trained ViT would learn these projections end-to-end; that training is out of scope for this fixture.
      </p>

      <div className="mt-4 flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="text-muted-foreground">Shape class</span>
          <select aria-label="ViT shape class" value={shapeClass} onChange={(event) => setShapeClass(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {CLASS_LABELS.map((label, i) => <option key={label} value={i}>{label}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Patch size</span>
          <select aria-label="ViT patch size" value={patchSize} onChange={(event) => { setPatchSize(Number(event.target.value)); setSelectedToken(0); }} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[2, 4, 8, 16].map((n) => <option key={n} value={n}>{n}×{n}</option>)}
          </select>
        </label>
        <label className="text-sm">
          <span className="text-muted-foreground">Token dimension</span>
          <select aria-label="ViT token dimension" value={dModel} onChange={(event) => setDModel(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
            {[8, 16, 32].map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={useCls} onChange={(event) => { setUseCls(event.target.checked); setSelectedToken(0); }} className="accent-blue-600" />
          Prepend CLS token
        </label>
        <label className="text-sm">
          <span className="flex justify-between gap-3 text-muted-foreground"><span>Inspect token</span><output className="font-mono">{tokenLabel(clampedSelected)}</output></span>
          <input aria-label="ViT inspected token" type="range" min={0} max={Math.max(0, pass.tokenCount - 1)} step={1} value={clampedSelected} onChange={(event) => setSelectedToken(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
        </label>
      </div>

      <div className="mt-4 flex flex-wrap gap-5">
        <figure>
          <ImageCanvas pixels={pixels} label={`Input shape: ${CLASS_LABELS[shapeClass]}`} />
          <figcaption className="mt-1 text-xs font-semibold">Input 16×16 · {CLASS_LABELS[shapeClass]}</figcaption>
        </figure>
        <figure>
          <div className="inline-grid gap-px rounded border border-border bg-background p-1" style={{ gridTemplateColumns: `repeat(${pass.gridSize}, 22px)` }} role="img" aria-label={`Patch grid ${pass.gridSize} by ${pass.gridSize}, brightness is mean pixel intensity per patch`}>
            {pass.patches.map((patch) => {
              const tokenIndex = patch.index + (useCls ? 1 : 0);
              const isSelected = tokenIndex === clampedSelected;
              return (
                <button
                  key={patch.index}
                  type="button"
                  onClick={() => setSelectedToken(tokenIndex)}
                  aria-label={`Inspect ${tokenLabel(tokenIndex)} (grid ${patch.gridX}, ${patch.gridY}), mean intensity ${patch.meanIntensity.toFixed(2)}`}
                  aria-pressed={isSelected}
                  className={`flex h-[22px] w-[22px] items-center justify-center rounded-sm text-[9px] font-semibold ${isSelected ? "outline outline-2 outline-blue-600" : ""}`}
                  style={{ backgroundColor: `rgba(37, 99, 235, ${Math.min(1, patch.meanIntensity)})`, color: patch.meanIntensity > 0.55 ? "#fff" : "inherit" }}
                >
                  {patch.index}
                </button>
              );
            })}
          </div>
          <figcaption className="mt-1 text-xs font-semibold">Patches ({pass.patchCount}) · click a cell to inspect its token</figcaption>
        </figure>
      </div>

      <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Tokens</dt><dd className="mt-1 font-mono text-base">{pass.tokenCount}{useCls ? " (incl. CLS)" : ""} × {pass.dModel}d</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean token cosine (before)</dt><dd className="mt-1 font-mono text-base">{pass.meanTokenCosineBefore.toFixed(3)}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean token cosine (after attention)</dt><dd className="mt-1 font-mono text-base">{pass.meanTokenCosineAfter.toFixed(3)}</dd></div>
      </dl>
      <p className="mt-2 text-xs text-muted-foreground">
        Attention mixing pulls tokens toward each other (cosine rises) — with random untrained projections this homogenization is expected; trained ViTs learn projections that keep tokens discriminative through the block.
      </p>

      <div className="mt-4">
        <h3 className="text-sm font-semibold">Attention from {tokenLabel(clampedSelected)} (bidirectional — no causal mask)</h3>
        <ol className="mt-2 space-y-1" aria-label={`Attention weights from token ${tokenLabel(clampedSelected)}`}>
          {attentionRow.map((weight, source) => (
            <li key={source} className="flex items-center gap-2 text-xs">
              <span className="w-20 shrink-0 font-medium">→ {tokenLabel(source)}</span>
              <span className="h-3 flex-1 rounded bg-secondary">
                <span className="block h-3 rounded bg-blue-600" style={{ width: `${Math.max(1, (weight / maxWeight) * 100)}%` }} />
              </span>
              <span className="w-14 shrink-0 font-mono">{weight.toFixed(3)}</span>
            </li>
          ))}
        </ol>
        <p className="mt-1 text-xs text-muted-foreground">Softmax(QKᵀ/√d)·V with √d scaling — rows sum to 1. ViT attention is not causal: every patch attends to every other patch, unlike the language-model block above.</p>
      </div>
    </section>
  );
}
