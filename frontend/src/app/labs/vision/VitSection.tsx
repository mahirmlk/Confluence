"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { makeTinyShapeImage, runViTPatchPass } from "@confluence/vision-core/vit-core";

const CLASS_LABELS = ["horizontal bar", "vertical bar", "plus"] as const;
const PATCH_TEX = "x_p=\\mathrm{flatten}(\\mathrm{patch}_p)\\,E+e_p";
const ATTN_TEX = "\\mathrm{Attention}(Q,K,V)=\\mathrm{softmax}\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V";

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
  const [prediction, setPrediction] = useState<"rises" | "falls" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [activePanel, setActivePanel] = useState<"patches" | "attention" | null>(null);
  useEffect(() => { setPredictionChecked(false); }, [shapeClass, patchSize, dModel, useCls]);
  const equationHtml = useMemo(() => ({
    patch: katex.renderToString(PATCH_TEX, { throwOnError: false }),
    attn: katex.renderToString(ATTN_TEX, { throwOnError: false }),
  }), []);
  const actualDirection: "rises" | "falls" = pass.meanTokenCosineAfter > pass.meanTokenCosineBefore ? "rises" : "falls";
  const exportPython = () => {
    const lines = [
      "# Verify the inspected attention row in plain Python.",
      `row = [${attentionRow.map((value) => value.toFixed(6)).join(", ")}]`,
      "total = sum(row)",
      "top = max(range(len(row)), key=lambda i: row[i])",
      `print(f"selected token {clampedSelected}: row sum={total:.4f} (softmax rows sum to 1)")`,
      `print(f"largest weight at source index {top} (lesson list above)")`,
      `print(f"mean token cosine before={pass.meanTokenCosineBefore:.4f} after={pass.meanTokenCosineAfter:.4f} (lesson measured)")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "vit-attention-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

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

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="vit-predict-title">
        <h3 id="vit-predict-title" className="text-sm font-semibold">Predict before you attend</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          Each patch token is <span role="math" aria-label="patch embedding" dangerouslySetInnerHTML={{ __html: equationHtml.patch }} /> (flattened patch projected by E, plus position embedding e<sub>p</sub>). With random untrained projections, predict what one bidirectional attention block does to mean pairwise token cosine: does it rise (tokens homogenize toward each other) or fall? The check grades against the measured before/after cosines below. Changing shape, patch size, dimension, or CLS resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Token cosine prediction">
          <button type="button" aria-pressed={prediction === "rises"} onClick={() => { setPrediction("rises"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "rises" ? "bg-secondary" : ""}`}>mean cosine rises (homogenizes)</button>
          <button type="button" aria-pressed={prediction === "falls"} onClick={() => { setPrediction("falls"); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === "falls" ? "bg-secondary" : ""}`}>mean cosine falls</button>
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && (
          <p role="status" className="mt-2 text-sm">{prediction === actualDirection
            ? `Correct: mean token cosine ${actualDirection} (${pass.meanTokenCosineBefore.toFixed(3)} → ${pass.meanTokenCosineAfter.toFixed(3)}). Untrained mixing pulls tokens together; trained projections learn to stay discriminative.`
            : `Not this time: mean token cosine ${actualDirection} (${pass.meanTokenCosineBefore.toFixed(3)} → ${pass.meanTokenCosineAfter.toFixed(3)}). Attention outputs are convex combinations of value vectors, so tokens move toward their shared mean — cosine rises unless projections actively separate them.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Cut patches</strong> — 16×16 image at patch size 2/4/8/16, plus optional CLS.</li>
          <li><strong className="text-foreground">2. Embed tokens</strong> — flatten → linear projection → add position embeddings.</li>
          <li><strong className="text-foreground">3. Attend bidirectionally</strong> — every token attends to every other; no causal mask.</li>
        </ol>
        <details className="mt-3 rounded-lg border border-border p-3">
          <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable): why untrained attention homogenizes tokens</summary>
          <p className="mt-2 text-xs leading-5 text-muted-foreground">
            An attention output row is a convex combination Σⱼ αᵢⱼvⱼ of value vectors (softmax weights α ≥ 0 sum to 1), so every output token lies inside the convex hull of the inputs and typically closer to their mean than any input was. Averaged over all pairs, directions therefore align — mean cosine rises — which is precisely the homogenization measured below. The √d_k scaling keeps QKᵀ scores at unit variance so softmax rows stay responsive instead of collapsing to one-hot or uniform extremes. Two contrasts with the language-model microscope: there is no causal mask (future patches are legitimate context for an image), and with a CLS token prepended, the CLS row is read as the aggregate representation — trained ViTs learn projections that keep patch tokens discriminative through this mixing; random projections cannot, which is why this fixture shows mechanics, not understanding.
          </p>
        </details>
      </div>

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

      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="ViT panel highlighting and export">
        <span className="font-medium">Highlight panel:</span>
        {([["patches", "patches"], ["attention", "attention"]] as const).map(([panel, label]) => (
          <button key={panel} type="button" aria-pressed={activePanel === panel} onClick={() => setActivePanel((current) => (current === panel ? null : panel))} className={`rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary ${activePanel === panel ? "bg-secondary text-foreground" : ""}`}>{label}</button>
        ))}
        <button type="button" onClick={exportPython} className="rounded-md border border-border px-2 py-1 font-medium hover:bg-secondary">Export Python</button>
      </div>

      <div className="mt-4 flex flex-wrap gap-5">
        <figure>
          <ImageCanvas pixels={pixels} label={`Input shape: ${CLASS_LABELS[shapeClass]}`} />
          <figcaption className="mt-1 text-xs font-semibold">Input 16×16 · {CLASS_LABELS[shapeClass]}</figcaption>
        </figure>
        <figure style={activePanel !== null && activePanel !== "patches" ? { opacity: 0.15 } : undefined}>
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

      <div className="mt-4" style={activePanel !== null && activePanel !== "attention" ? { opacity: 0.15 } : undefined}>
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
        <p className="mt-1 text-xs text-muted-foreground"><span role="math" aria-label="scaled dot-product attention" dangerouslySetInnerHTML={{ __html: equationHtml.attn }} /> — rows sum to 1. ViT attention is not causal: every patch attends to every other patch, unlike the language-model block above.</p>
      </div>

      <p className="mt-4 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the ViT subsection: KaTeX patch-embedding/attention formulas, homogenization prediction, step strip, expandable convex-combination derivation, panel highlighting, Python attention-row check) · live computation uses only the current browser page. Next in this lab: <a className="underline underline-offset-2" href="#multimodal-title">multimodal retrieval below</a> (follow-up audit).</p>
    </section>
  );
}
