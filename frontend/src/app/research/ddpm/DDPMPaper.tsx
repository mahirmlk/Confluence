"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  alphaBarAt,
  forwardSample,
  linearBetaSchedule,
  posteriorMean,
  signalToNoise,
} from "@confluence/research-core/ddpm-math";

const CHALLENGE_OPTIONS = [
  { label: "The signal is amplified until it dominates the noise", correct: false },
  { label: "The signal coefficient √ᾱ_t shrinks toward 0 while the noise coefficient √(1−ᾱ_t) grows toward 1", correct: true },
  { label: "The distribution stays the same; only the timestep label changes", correct: false },
  { label: "x_t becomes exactly the noise ε with no signal term", correct: false },
];

function AlphaBarCurve({ betas, t }: { betas: number[]; t: number }) {
  const width = 640;
  const height = 180;
  const margins = { left: 40, right: 12, top: 10, bottom: 24 };
  const values = useMemo(() => {
    const sampled: number[] = [];
    let running = 1;
    betas.forEach((beta, i) => {
      if (i % 10 === 0 || i === betas.length - 1) sampled.push(running * (1 - beta));
      running *= 1 - beta;
    });
    return sampled;
  }, [betas]);
  const px = (index: number) => margins.left + (index / (values.length - 1)) * (width - margins.left - margins.right);
  const py = (value: number) => margins.top + (1 - value) * (height - margins.top - margins.bottom);
  const path = values.map((value, i) => `${i === 0 ? "M" : "L"} ${px(i).toFixed(1)} ${py(value).toFixed(1)}`).join(" ");
  const pointX = margins.left + ((t - 1) / (betas.length - 1)) * (width - margins.left - margins.right);
  const pointY = py(alphaBarAt(Math.max(1, t), betas));
  return (
    <figure aria-labelledby="ddpm-curve-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="ddpm-curve-title ddpm-curve-desc">
        <title id="ddpm-curve-title">ᾱ_t decays from 1 toward 0 over 1000 diffusion steps</title>
        <desc id="ddpm-curve-desc">Cumulative signal retention ᾱ_t = product of (1 − β_s) for the linear β schedule, marker at the selected timestep {t}.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <line x1={margins.left} x2={width - margins.right} y1={height - margins.bottom} y2={height - margins.bottom} stroke="currentColor" strokeOpacity="0.35" />
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">t=1</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">t=1000</text>
        <path d={path} fill="none" stroke="var(--data-blue)" strokeWidth="2" />
        <circle cx={pointX} cy={pointY} r="4" fill="var(--data-amber)" />
      </svg>
      <figcaption id="ddpm-curve-caption" className="mt-2 text-xs text-muted-foreground">ᾱ_t for the paper&apos;s linear schedule (β: 1e-4 → 0.02); amber marker = your timestep.</figcaption>
    </figure>
  );
}

export function DDPMPaper() {
  const [t, setT] = useState(250);
  const [x0, setX0] = useState(1);
  const [epsilon, setEpsilon] = useState(0.5);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const betas = useMemo(() => linearBetaSchedule(), []);
  const alphaBar = alphaBarAt(t, betas);
  const snr = signalToNoise(alphaBar);
  const xt = forwardSample(x0, epsilon, alphaBar);
  const posterior = posteriorMean(xt, x0, t, betas);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 05 / 08 · generative models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Denoising Diffusion Probabilistic Models</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Jonathan Ho, Ajay Jain, Pieter Abbeel · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2006.11239">arXiv:2006.11239</a> (2020).
          Move through the noise schedule to see how much of a clean value remains at each step. The page calculates the forward sample and an analytic reverse posterior with the clean value supplied. It does not run a learned denoiser.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The idea: destroy structure gradually, learn to invert it</h2>
        <p>
          A diffusion model defines a fixed <strong className="text-foreground">forward process</strong> that gradually adds Gaussian noise to data until it is (nearly) pure noise, and learns a{" "}
          <strong className="text-foreground">reverse process</strong> that removes noise step by step. Generation is reverse diffusion from noise. The forward chain is{" "}
          <span className="font-mono text-foreground">q(x_t|x_{"t−1"}) = 𝒩(√(1−β_t)·x_{"t−1"}, β_t·I)</span> for a variance schedule β₁…β_T.
        </p>
        <p>
          The key algebraic convenience: marginalizing the chain gives any timestep directly from the clean data,
          <span className="font-mono text-foreground"> q(x_t|x_0) = 𝒩(√ᾱ_t·x_0, (1−ᾱ_t)·I)</span> where <span className="font-mono text-foreground">ᾱ_t = Π(1−β_s)</span>.
          Training samples a random t, noises x₀ in closed form, and teaches a network to predict the noise (or x₀, or the score) — no unrolling the chain needed.
        </p>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: schedule, posterior, prediction target</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Schedule:</strong> the paper uses a linear β from 1e-4 to 0.02 over T = 1000 steps. By t = 1000, ᾱ_t ≈ 4e-5 — the signal is essentially gone. Other schedules (cosine, learned) change the SNR-vs-t curve, which is a modeling choice this page lets you feel.</li>
          <li><strong className="text-foreground">Reverse posterior with x₀ known:</strong> q(x_{"t−1"}|x_t, x₀) is Gaussian with closed-form mean μ̃_t(x_t, x₀). At your current sliders that posterior mean is {posterior.toFixed(3)} (for x_t = {xt.toFixed(3)}, x₀ = {x0.toFixed(2)}). A learned model replaces the unknown x₀ by a prediction — that substitution is the whole generation problem.</li>
          <li><strong className="text-foreground">Prediction target:</strong> predicting ε, x₀, or the score are algebraically related reparameterizations of the same reverse step; losses weight timesteps differently, which matters in practice and is why samplers/schedules are tuned per application.</li>
          <li><strong className="text-foreground">Sampling ≠ forward:</strong> generation iterates the learned reverse transitions with fresh noise — a stochastic sampler, distinct from deterministic ODE/flow formulations (see the flow-matching page and the generative lab).</li>
        </ul>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: forward noising at one timestep</h2>
        <p className="mt-3 rounded-lg border border-border bg-background p-3 text-sm leading-6">
          <strong>Predict first:</strong> at t = 500, roughly what fraction of x_t is still signal? {prediction ? `You guessed: “${prediction}”. Check ᾱ₅₀₀ below — the square roots, not ᾱ itself, scale signal and noise.` : "Commit, then slide t and compare."}
        </p>
        <label className="mt-3 block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. about a quarter" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Timestep t (of 1000)</span><output className="font-mono">{t}</output></span>
            <input aria-label="Diffusion timestep" type="range" min={1} max={1000} step={1} value={t} onChange={(event) => setT(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Clean value x₀</span><output className="font-mono">{x0.toFixed(1)}</output></span>
            <input aria-label="Clean data value x0" type="range" min={-2} max={2} step={0.5} value={x0} onChange={(event) => setX0(Number(event.target.value))} className="mt-2 w-32 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Noise draw ε</span><output className="font-mono">{epsilon.toFixed(1)}</output></span>
            <input aria-label="Noise draw epsilon" type="range" min={-2} max={2} step={0.25} value={epsilon} onChange={(event) => setEpsilon(Number(event.target.value))} className="mt-2 w-32 accent-blue-600" />
          </label>
        </div>
        <AlphaBarCurve betas={betas} t={t} />
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ᾱ_t</dt>
            <dd className="mt-1 font-mono text-base">{alphaBar.toExponential(3)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Signal scale √ᾱ_t</dt>
            <dd className="mt-1 font-mono text-base">{Math.sqrt(alphaBar).toFixed(4)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Noise scale √(1−ᾱ_t)</dt>
            <dd className="mt-1 font-mono text-base">{Math.sqrt(1 - alphaBar).toFixed(4)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">SNR ᾱ/(1−ᾱ)</dt>
            <dd className="mt-1 font-mono text-base">{Number.isFinite(snr) ? snr.toExponential(2) : "∞"}</dd>
          </div>
        </dl>
        <p className="mt-3 text-sm" role="status">
          x_{t} = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε = <span className="font-mono">{xt.toFixed(3)}</span> · posterior mean μ̃ (x₀ known) = <span className="font-mono">{posterior.toFixed(3)}</span>
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">As t increases along the forward schedule, what happens?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Forward diffusion behavior">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="ddpm-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span>{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? `Correct — ᾱ_t is a shrinking product, so signal scale √ᾱ_t decays and noise scale grows; at your t=${t}, ᾱ=${alphaBar.toExponential(2)}, SNR=${Number.isFinite(snr) ? snr.toExponential(2) : "∞"}.`
              : "Not quite — each step multiplies ᾱ by another (1−β_s) < 1, so √ᾱ_t decays toward 0 and √(1−ᾱ_t) grows toward 1. Watch the curve as you raise t."}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>The posterior mean above conditions on the true x₀ (teacher forcing). Generation must predict it; no network here does, and no image is sampled on this page.</li>
          <li>One scalar coordinate stands in for a full data point; per-dimension schedules, latent-space diffusion and guidance are described in the generative lab, not computed here.</li>
          <li>Sampler quality, NFE and FID-style metrics from the paper are not replicated; the generative lab&apos;s analytic 1D diffusion is the runnable sibling, honestly labeled as non-trained.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2006.11239">Ho et al., Denoising Diffusion Probabilistic Models (arXiv:2006.11239)</a>.
          Related in Confluence: <Link href="/labs/generative" className="underline underline-offset-4 hover:text-foreground">generative lab (diffusion + flow matching)</Link> ·{" "}
          <Link href="/research/flash-attention" className="underline underline-offset-4 hover:text-foreground">FlashAttention paper page</Link>.
        </p>
      </section>
    </div>
  );
}
