"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "The generator maximizes V directly through the real-sample term", correct: false },
  { label: "The discriminator pushes V up and the generator pushes it down through generated scores", correct: true },
  { label: "Both networks maximize V together", correct: false },
  { label: "V is measured on held-out images from a trained model", correct: false },
];
export function GanPaper() {
  const [gen0, setGen0] = useState(30);
  const [gen1, setGen1] = useState(20);
  const [real0, setReal0] = useState(90);
  const [real1, setReal1] = useState(80);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const { realTerm, genTerm, value } = useMemo(() => {
    const clamp = (p: number) => Math.min(0.999, Math.max(0.001, p / 100));
    const r = [clamp(real0), clamp(real1)];
    const g = [clamp(gen0), clamp(gen1)];
    const rt = (Math.log(r[0]) + Math.log(r[1])) / 2;
    const gt = (Math.log(1 - g[0]) + Math.log(1 - g[1])) / 2;
    return { realTerm: rt, genTerm: gt, value: rt + gt };
  }, [gen0, gen1, real0, real1]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Generative models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Generative Adversarial Nets</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Ian Goodfellow et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1406.2661">arXiv:1406.2661</a> (2014). This page scores four discriminator outputs with the minimax value. No networks are trained here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: learning without paired targets</h2>
        <p>A generator that needs a fixed target image for every output cannot invent new samples freely. Adversarial training replaces targets with an opponent. The discriminator learns to separate real from generated samples, and the generator learns to fool it. Predict first: if generated scores rise toward the real scores, does V rise or fall?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: one value, opposite pushes</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">V = mean log D(real) + mean log(1 − D(generated))</p>
        <p>The discriminator raises V by scoring real samples high and generated samples low. The generator lowers V by scoring its samples high. Probabilities are clamped away from exactly zero and one on this page so the logs stay finite. Real implementations handle the extremes with care.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: move the four scores</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Real score 1 (%)</span><output className="font-mono">{real0}</output></span><input aria-label="First real score percent" type="range" min={1} max={99} step={1} value={real0} onChange={(e) => setReal0(Number(e.target.value))} className="mt-2 w-40 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Real score 2 (%)</span><output className="font-mono">{real1}</output></span><input aria-label="Second real score percent" type="range" min={1} max={99} step={1} value={real1} onChange={(e) => setReal1(Number(e.target.value))} className="mt-2 w-40 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Generated score 1 (%)</span><output className="font-mono">{gen0}</output></span><input aria-label="First generated score percent" type="range" min={1} max={99} step={1} value={gen0} onChange={(e) => setGen0(Number(e.target.value))} className="mt-2 w-40 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Generated score 2 (%)</span><output className="font-mono">{gen1}</output></span><input aria-label="Second generated score percent" type="range" min={1} max={99} step={1} value={gen1} onChange={(e) => setGen1(Number(e.target.value))} className="mt-2 w-40 accent-blue-600" /></label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Real term</dt><dd className="mt-1 font-mono text-lg">{fmt(realTerm)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Generated term</dt><dd className="mt-1 font-mono text-lg">{fmt(genTerm)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Value V</dt><dd className="mt-1 font-mono text-lg">{fmt(value)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Defaults give V near −0.4542. The ideal equilibrium value is −2·log 2 ≈ −1.3863, when every score sits at one half.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Who pushes V which way?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Adversarial value direction">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="gan-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? "Correct. The discriminator maximizes V and the generator minimizes it, acting only through the generated term. At current scores V is " + fmt(value) + "." : "Not quite. The two players oppose each other on the same value, acting through different terms of the sum."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>No generator or discriminator is trained, so sample quality never enters the counters.</li><li>A favourable V records scores only. It does not show that samples look real.</li><li>The equilibrium value describes the ideal formula, not a training outcome.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1406.2661">Goodfellow et al. (arXiv:1406.2661)</a>. Related: <Link href="/labs/generative" className="underline underline-offset-4 hover:text-foreground">generative lab</Link> · <Link href="/research/ddpm" className="underline underline-offset-4 hover:text-foreground">Diffusion file</Link>.</p>
      </section>
    </div>
  );
}
