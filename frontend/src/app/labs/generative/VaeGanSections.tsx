"use client";

import { useMemo, useState } from "react";
import {
  klToStandardNormal,
  optimizePosterior,
  reparameterize,
  variationalElbo,
} from "@/lib/generative/vae-core.mjs";
import { trainTinyGan, type GanRunResult } from "@/lib/generative/gan-core.mjs";

function SliderRow({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format = (v: number) => v.toFixed(2),
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
  format?: (v: number) => string;
}) {
  return (
    <label className="text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output className="font-mono">{format(value)}</output></span>
      <input aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
    </label>
  );
}

export function VaeSection() {
  const [x, setX] = useState(2);
  const [mu, setMu] = useState(0);
  const [logvar, setLogvar] = useState(0);
  const [decoderSigma, setDecoderSigma] = useState(0.5);
  const [optimized, setOptimized] = useState<ReturnType<typeof optimizePosterior> | null>(null);

  const { elbo, expectedLogLikelihood, kl } = useMemo(
    () => variationalElbo(x, mu, logvar, decoderSigma),
    [x, mu, logvar, decoderSigma],
  );
  const samples = [-1.5, -0.5, 0.5, 1.5].map((eps) => reparameterize(mu, logvar, eps));
  const lineMin = -4;
  const lineMax = 5;
  const px = (v: number) => 24 + ((v - lineMin) / (lineMax - lineMin)) * 512;

  return (
    <section aria-labelledby="vae-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="vae-title" className="text-base font-semibold">VAE · analytic ELBO on one data point</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        One data point x, encoder q(z|x) = N(μ, exp(logσ²)), prior N(0,1), decoder p(x|z) = N(z, σ²) with identity mean. The ELBO below is exact closed-form arithmetic (expected reconstruction uses E[(x−z)²] = (x−μ)² + Var), not a trained VAE network. Sampling z = μ + σ·ε (reparameterization) is shown separately so gradients can flow through μ and σ. Press “optimize posterior” to grid-search the best (μ, logσ²): notice μ shrinks from x toward the prior — the KL term pulling, measured.
      </p>
      <div className="mt-4 flex flex-wrap gap-5">
        <SliderRow label="Data point x" value={x} min={-3} max={4} step={0.1} onChange={(v) => { setX(v); setOptimized(null); }} />
        <SliderRow label="Encoder mean μ" value={mu} min={-4} max={4} step={0.1} onChange={(v) => { setMu(v); setOptimized(null); }} />
        <SliderRow label="Encoder log-variance" value={logvar} min={-4} max={1.5} step={0.1} onChange={(v) => { setLogvar(v); setOptimized(null); }} />
        <SliderRow label="Decoder sigma" value={decoderSigma} min={0.1} max={2} step={0.1} onChange={(v) => { setDecoderSigma(v); setOptimized(null); }} />
      </div>
      <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">ELBO</dt><dd className="mt-1 font-mono text-base">{elbo.toFixed(3)}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Expected log p(x|z)</dt><dd className="mt-1 font-mono text-base">{expectedLogLikelihood.toFixed(3)}</dd></div>
        <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">KL(q ‖ prior)</dt><dd className="mt-1 font-mono text-base">{kl.toFixed(3)}</dd></div>
      </dl>
      <figure className="mt-4" aria-label="Reparameterized latent samples on the number line">
        <svg viewBox="0 0 560 64" className="h-auto w-full" role="img" aria-label={`Latent samples at the current mu and log-variance: ${samples.map((v) => v.toFixed(2)).join(", ")}`}>
          <rect width="560" height="64" fill="var(--background)" />
          <line x1={px(lineMin)} x2={px(lineMax)} y1={36} y2={36} stroke="currentColor" strokeOpacity="0.35" />
          <circle cx={px(x)} cy={36} r="5" fill="#d97706" />
          <text x={px(x)} y={16} textAnchor="middle" fontSize="10" className="fill-muted-foreground">x={x.toFixed(1)}</text>
          <circle cx={px(mu)} cy={36} r="5" fill="#2563eb" />
          <text x={px(mu)} y={56} textAnchor="middle" fontSize="10" className="fill-muted-foreground">μ={mu.toFixed(1)}</text>
          {samples.map((z, i) => (
            <circle key={i} cx={px(z)} cy={36} r="3" fill="#7c3aed" opacity="0.75" />
          ))}
        </svg>
        <figcaption className="mt-1 text-xs text-muted-foreground">Purple dots: z = μ + σε for ε ∈ {"{-1.5, -0.5, 0.5, 1.5}"}; spread grows with log-variance. Decoder mean is z itself in this toy.</figcaption>
      </figure>
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => {
            const best = optimizePosterior(x, decoderSigma);
            setMu(best.mu);
            setLogvar(best.logvar);
            setOptimized(best);
          }}
          className="rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background"
        >
          Optimize posterior for this x
        </button>
        {optimized && (
          <p className="text-xs text-muted-foreground" role="status">
            Grid optimum: μ = {optimized.mu.toFixed(2)}, logσ² = {optimized.logvar.toFixed(2)} · ELBO {optimized.elbo.toFixed(3)} (KL {optimized.kl.toFixed(3)}). μ sits between prior 0 and x={x.toFixed(1)} — shrinkage is the ELBO trading reconstruction against KL.
          </p>
        )}
      </div>
      <p className="mt-2 text-xs text-muted-foreground">KL at the prior (μ=0, logσ²=0) is {klToStandardNormal(0, 0).toFixed(3)} by construction. A real VAE amortizes this encoder over a dataset with neural networks; here one posterior is optimized directly so every term stays inspectable.</p>
    </section>
  );
}

function GanLossChart({ result }: { result: GanRunResult }) {
  const width = 560;
  const height = 180;
  const margins = { left: 44, right: 12, top: 10, bottom: 22 };
  const all = result.history.flatMap((h) => [h.discriminatorLoss, h.generatorLoss]).filter(Number.isFinite);
  const lo = Math.min(0, ...all);
  const hi = Math.max(1, ...all);
  const px = (step: number) => margins.left + (step / Math.max(1, result.history.at(-1)?.step ?? 1)) * (width - margins.left - margins.right);
  const py = (v: number) => margins.top + (1 - (v - lo) / Math.max(1e-9, hi - lo)) * (height - margins.top - margins.bottom);
  const pathFor = (key: "discriminatorLoss" | "generatorLoss") =>
    result.history.map((h, i) => `${i === 0 ? "M" : "L"} ${px(h.step).toFixed(1)} ${py(Math.max(lo, Math.min(hi, h[key]))).toFixed(1)}`).join(" ");
  return (
    <figure aria-labelledby="gan-loss-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="gan-loss-title gan-loss-desc">
        <title id="gan-loss-title">Discriminator and generator losses over alternating steps</title>
        <desc id="gan-loss-desc">Blue discriminator loss and amber generator (non-saturating) loss per alternating step on seeded batches. Losses are clipped to the plotted range; divergence at high learning rates is visible.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <path d={pathFor("discriminatorLoss")} fill="none" stroke="#2563eb" strokeWidth="2" />
        <path d={pathFor("generatorLoss")} fill="none" stroke="#d97706" strokeWidth="2" />
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">step 0 · D {result.history[0].discriminatorLoss.toFixed(2)} / G {result.history[0].generatorLoss.toFixed(2)}</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">step {result.history.at(-1)?.step} · D {result.history.at(-1)?.discriminatorLoss.toFixed(2)} / G {result.history.at(-1)?.generatorLoss.toFixed(2)}</text>
      </svg>
      <figcaption id="gan-loss-caption" className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />discriminator</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />generator (non-saturating)</span>
      </figcaption>
    </figure>
  );
}

export function GanSection() {
  const [steps, setSteps] = useState(200);
  const [learningRate, setLearningRate] = useState(0.3);
  const [result, setResult] = useState<GanRunResult | null>(null);
  const [error, setError] = useState("");

  const run = () => {
    setError("");
    try {
      setResult(trainTinyGan({ steps, learningRate, seed: 42, batchSize: 64 }));
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "GAN run failed.");
    }
  };

  const final = result?.history.at(-1) ?? null;
  const stripMin = -6;
  const stripMax = 6;
  const stripPx = (v: number) => 24 + ((Math.max(stripMin, Math.min(stripMax, v)) - stripMin) / (stripMax - stripMin)) * 512;

  return (
    <section aria-labelledby="gan-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="gan-title" className="text-base font-semibold">GAN · alternating updates against a bimodal target (mode collapse is the lesson)</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Generator G(z) = a·z + b over z ~ U[−1,1] (unimodal — a single stretched uniform) versus a bimodal target: equal mixture of N(−2, 0.4²) and N(+2, 0.4²). Discriminator logit is quadratic (w·x + q·x² + c) so “both tails are real” is expressible. Training alternates finite-difference gradient steps on seeded batches. Watch coverage: the generator can stretch (a grows) but its mass also fills the empty middle — and at high learning rates training diverges outright. Both failure modes are measured below; neither is hidden.
      </p>
      <div className="mt-4 flex flex-wrap gap-5">
        <SliderRow label="Alternating steps" value={steps} min={40} max={400} step={20} onChange={setSteps} format={(v) => `${v}`} />
        <SliderRow label="Learning rate" value={learningRate} min={0.05} max={2} step={0.05} onChange={setLearningRate} />
      </div>
      <button type="button" onClick={run} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background">
        Run alternating training
      </button>
      {error && <p className="mt-2 text-sm text-destructive" role="alert">{error}</p>}

      {result && final && (
        <div className="mt-4 space-y-4">
          <GanLossChart result={result} />
          <dl className="grid gap-2 text-sm sm:grid-cols-4" role="status">
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mode coverage</dt><dd className="mt-1 font-mono text-base">{(final.coverage * 100).toFixed(0)}% (L {(final.leftShare * 100).toFixed(0)}% / R {(final.rightShare * 100).toFixed(0)}%)</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Discriminator accuracy</dt><dd className="mt-1 font-mono text-base">{(final.discriminatorAccuracy * 100).toFixed(0)}%</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Generator a / b</dt><dd className="mt-1 font-mono text-base">{result.generator.a.toFixed(2)} / {result.generator.b.toFixed(2)}</dd></div>
            <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Steps</dt><dd className="mt-1 font-mono text-base">{final.step}</dd></div>
          </dl>
          <figure aria-label="Final generated and real samples on the number line">
            <svg viewBox="0 0 560 72" className="h-auto w-full" role="img" aria-label="Final generated samples in amber and real target samples in blue along the same axis; target modes are at minus two and plus two">
              <rect width="560" height="72" fill="var(--background)" />
              <line x1={stripPx(stripMin)} x2={stripPx(stripMax)} y1={36} y2={36} stroke="currentColor" strokeOpacity="0.35" />
              {result.targetModes.map((mode) => (
                <g key={mode}>
                  <line x1={stripPx(mode)} x2={stripPx(mode)} y1={8} y2={64} stroke="#2563eb" strokeOpacity="0.35" strokeDasharray="3 3" />
                  <text x={stripPx(mode)} y={70} textAnchor="middle" fontSize="10" className="fill-muted-foreground">{mode > 0 ? "+2" : "−2"}</text>
                </g>
              ))}
              {result.finalReal.map((x, i) => (
                <circle key={`r${i}`} cx={stripPx(x)} cy={28} r="2.5" fill="#2563eb" opacity="0.7" />
              ))}
              {result.finalSamples.map((x, i) => (
                <circle key={`g${i}`} cx={stripPx(x)} cy={44} r="2.5" fill="#d97706" opacity="0.8" />
              ))}
            </svg>
            <figcaption className="mt-1 text-xs text-muted-foreground">Blue (top): fresh target samples. Amber (bottom): final generator samples. A unimodal generator stretched over both modes also fills the center where the target has no mass — coverage and the gap are both visible.</figcaption>
          </figure>
          <p className="text-xs text-muted-foreground">
            Try learning rate 1.0+: losses explode and coverage collapses to zero — alternating GAN updates have no convergence guarantee, and this four-parameter system shows it without any image-sized machinery. Real GANs add capacity, normalization, and stabilization machinery precisely because of failure modes like these.
          </p>
        </div>
      )}
    </section>
  );
}
