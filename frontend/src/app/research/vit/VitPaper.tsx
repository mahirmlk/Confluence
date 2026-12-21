"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => n.toLocaleString();
const CHALLENGE = [
  { label: "Halving patch size doubles the token count", correct: false },
  { label: "Halving patch size quadruples the patch count", correct: true },
  { label: "Patch size does not affect sequence length", correct: false },
  { label: "The class token replaces all patch tokens", correct: false },
];
export function VitPaper() {
  const [image, setImage] = useState(224);
  const [patch, setPatch] = useState(16);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const { perSide, patches, sequence, scores } = useMemo(() => {
    const side = Math.max(1, Math.floor(image / patch));
    const n = side * side;
    const seq = n + 1;
    return { perSide: side, patches: n, sequence: seq, scores: seq * seq };
  }, [image, patch]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Computer vision</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">An Image Is Worth 16×16 Words</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Alexey Dosovitskiy et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2010.11929">arXiv:2010.11929</a> (2020). This page counts image tokens exactly for chosen sizes. No classifier runs here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: transformers expect sequences</h2>
        <p>Vision transformers treat an image as a sequence of patches, just as text models treat words. Patch size then sets the sequence length before any learning happens. Predict first: a 224 image with patch side 16 gives how many patches?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: grid, flatten, project</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">patches = (image / patch)²; tokens = patches + 1 class token</p>
        <p>Each flattened patch is projected to the model width. Attention score matrices grow with the square of sequence length, so halving patch side raises cost fast. This page assumes sizes that divide evenly.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: count the tokens</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="text-muted-foreground">Image side (px, square)</span><select aria-label="Image side in pixels" value={image} onChange={(e) => setImage(Number(e.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5"><option value={224}>224</option><option value={336}>336</option><option value={384}>384</option></select></label>
          <label className="text-sm"><span className="text-muted-foreground">Patch side (px)</span><select aria-label="Patch side in pixels" value={patch} onChange={(e) => setPatch(Number(e.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5"><option value={8}>8</option><option value={14}>14</option><option value={16}>16</option><option value={32}>32</option></select></label>
        </div>
        <div className="mt-4 flex flex-wrap gap-1" aria-hidden="true">{Array.from({ length: Math.min(perSide * perSide, 120) }, (_, i) => <span key={i} className="h-3 w-3 rounded-sm bg-blue-600/70" />)}{perSide * perSide > 120 ? <span className="ml-2 text-xs text-muted-foreground">+ {fmt(perSide * perSide - 120)} more</span> : null}<span className="ml-2 h-3 w-3 rounded-sm bg-amber-500" title="Class token" /></div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Patches per side</dt><dd className="mt-1 font-mono text-lg">{perSide}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Patch tokens</dt><dd className="mt-1 font-mono text-lg">{fmt(patches)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Tokens with class</dt><dd className="mt-1 font-mono text-lg">{fmt(sequence)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Scores per head</dt><dd className="mt-1 font-mono text-lg">{fmt(scores)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">224 with patch 16 gives 196 patches and 197 tokens. Patch 8 quadruples the patch count to 784.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Patch side halves at a fixed image size. What happens to the patch count?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Patch halving effect">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="vit-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. Both grid dimensions double, so patches quadruple. At current settings the count is ${fmt(patches)}.` : "Not quite. Each side gains twice as many patches, and the total multiplies: two times two."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>Counts only. No image is classified and no accuracy is claimed.</li><li>Sizes here divide evenly. Real pipelines resize, crop or pad first.</li><li>Finer patches cost more attention work. Whether they help needs trained models.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2010.11929">Dosovitskiy et al. (arXiv:2010.11929)</a>. Related: <Link href="/labs/vision" className="underline underline-offset-4 hover:text-foreground">vision lab</Link> · <Link href="/research/attention" className="underline underline-offset-4 hover:text-foreground">Attention file</Link>.</p>
      </section>
    </div>
  );
}
