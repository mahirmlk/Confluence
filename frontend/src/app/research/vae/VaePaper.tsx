"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "The KL term rewards moving far from the prior", correct: false },
  { label: "Reconstruction is scored, then the KL charge to the prior is subtracted", correct: true },
  { label: "The bound averages reconstruction over the dataset prior", correct: false },
  { label: "Sampling the code needs no gradient path to the encoder", correct: false },
];
export function VaePaper() {
  const [mu, setMu] = useState(0.5);
  const [sig2, setSig2] = useState(0.25);
  const [recon, setRecon] = useState(3.2);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const kl = useMemo(() => 0.5 * (sig2 + mu * mu - 1 - Math.log(Math.max(sig2, 1e-9))), [mu, sig2]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Generative models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Auto-Encoding Variational Bayes</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Diederik Kingma and Max Welling · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1312.6114">arXiv:1312.6114</a> (2013). This page splits the variational bound for one latent variable. The reconstruction score is held fixed so the KL charge stays visible. No decoder is trained here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: codes with no distribution</h2>
        <p>A plain autoencoder maps each input to one code point. Sampling new codes then has no stated rule. The variational approach encodes a distribution instead, centred at a mean with a variance, and trains a bound that trades reconstruction against distance from a standard Gaussian prior. Predict first: what KL charge does the prior itself pay?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: reconstruct, minus KL</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">bound = reconstruction − ½(σ² + μ² − 1 − log σ²)</p>
        <p>Samples use reparameterization, z = μ + σ·noise, so gradients still reach the encoder. The KL formula is exact for two Gaussians and costs zero at μ = 0, σ² = 1.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: pay for distance from the prior</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Posterior mean μ</span><output className="font-mono">{mu.toFixed(2)}</output></span><input aria-label="Posterior mean mu" type="range" min={-2} max={2} step={0.1} value={mu} onChange={(e) => setMu(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Posterior variance σ²</span><output className="font-mono">{sig2.toFixed(2)}</output></span><input aria-label="Posterior variance sigma squared" type="range" min={0.01} max={2} step={0.01} value={sig2} onChange={(e) => setSig2(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Reconstruction (nats)</span><output className="font-mono">{recon.toFixed(1)}</output></span><input aria-label="Reconstruction score in nats" type="range" min={0} max={6} step={0.1} value={recon} onChange={(e) => setRecon(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">KL charge (nats)</dt><dd className="mt-1 font-mono text-lg">{fmt(kl)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Reconstruction</dt><dd className="mt-1 font-mono text-lg">{fmt(recon)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Bound</dt><dd className="mt-1 font-mono text-lg">{fmt(recon - kl)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Defaults: μ = 0.5 and σ² = 0.25 give a KL charge near 0.4431 nats. Shrinking σ² toward zero inflates the charge through the log term.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">How is the bound assembled?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Variational bound assembly">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="vae-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. The bound adds the reconstruction score and subtracts the KL charge. At current settings that is ${fmt(recon)} minus ${fmt(kl)}.` : "Not quite. Reconstruction is scored first, then the distance charge to the prior comes off the total."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>Reconstruction is a chosen number here. In training it moves against the KL charge.</li><li>No samples are generated, so nothing here judges sample quality.</li><li>One latent variable is shown. Real models sum the KL over every latent dimension.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1312.6114">Kingma and Welling (arXiv:1312.6114)</a>. Related: <Link href="/labs/generative" className="underline underline-offset-4 hover:text-foreground">generative lab</Link> · <Link href="/research/gan" className="underline underline-offset-4 hover:text-foreground">GAN file</Link>.</p>
      </section>
    </div>
  );
}
