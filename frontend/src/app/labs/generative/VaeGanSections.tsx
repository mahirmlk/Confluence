"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { resolveCssVarsInSvg } from "@confluence/visualization/colors";
import {
  klToStandardNormal,
  optimizePosterior,
  reparameterize,
  variationalElbo,
} from "@confluence/generative-core/vae-core";
import { trainTinyGan, type GanRunResult } from "@confluence/generative-core/gan-core";

const ELBO_TEX = "\\mathcal{L}=\\mathbb{E}_q[\\log p(x\\mid z)]-D_{\\mathrm{KL}}\\left(q(z\\mid x)\\,\\|\\,p(z)\\right)";
const KL_TEX = "D_{\\mathrm{KL}}=\\frac{1}{2}\\left(\\mu^2+e^{\\log\\sigma^2}-1-\\log\\sigma^2\\right)";
const REPARAM_TEX = "z=\\mu+\\sigma\\varepsilon";
const MINMAX_TEX = "\\min_G\\max_D\\;\\mathbb{E}_{x}[\\log D(x)]+\\mathbb{E}_{z}[\\log(1-D(G(z)))]";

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
  const [klPrediction, setKlPrediction] = useState<"low" | "mid" | "high" | null>(null);
  const [klPredictionChecked, setKlPredictionChecked] = useState(false);
  const [activeGroup, setActiveGroup] = useState<"data" | "mean" | "samples" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  useEffect(() => { setKlPredictionChecked(false); }, [x, mu, logvar, decoderSigma]);
  const equationHtml = useMemo(() => ({
    elbo: katex.renderToString(ELBO_TEX, { throwOnError: false }),
    kl: katex.renderToString(KL_TEX, { throwOnError: false }),
    reparam: katex.renderToString(REPARAM_TEX, { throwOnError: false }),
  }), []);
  const actualKlBand: "low" | "mid" | "high" = kl < 0.5 ? "low" : kl <= 2 ? "mid" : "high";
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "64");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "vae-latent-line.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const exportPythonVae = () => {
    const lines = [
      "# Recompute the exact ELBO terms for the current sliders in plain Python.",
      "import math",
      `x, mu, logvar, sigma_d = ${x}, ${mu}, ${logvar}, ${decoderSigma}`,
      "variance = math.exp(logvar)",
      "kl = 0.5 * (mu * mu + variance - 1 - logvar)",
      "expected_ll = -0.5 * math.log(2 * math.pi * sigma_d ** 2) - ((x - mu) ** 2 + variance) / (2 * sigma_d ** 2)",
      `print(f"KL recomputed={kl:.4f} lesson computed: {kl.toFixed(4)}")`,
      `print(f"E[log p(x|z)] recomputed={expected_ll:.4f} lesson computed: {expectedLogLikelihood.toFixed(4)}")`,
      `print(f"ELBO recomputed={expected_ll - kl:.4f} lesson computed: {elbo.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "vae-elbo-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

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
      <p className="mt-2 overflow-x-auto text-sm leading-7"><span role="math" aria-label="ELBO" dangerouslySetInnerHTML={{ __html: equationHtml.elbo }} /> · <span role="math" aria-label="Gaussian KL to prior" dangerouslySetInnerHTML={{ __html: equationHtml.kl }} /> · <span role="math" aria-label="reparameterization" dangerouslySetInnerHTML={{ __html: equationHtml.reparam }} /></p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="vae-predict-title">
        <h3 id="vae-predict-title" className="text-sm font-semibold">Predict before you move μ</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the slider values currently shown, predict the KL(q‖prior) band: under 0.5, 0.5–2, or above 2 nats. The check grades against the measured KL card below. Moving any slider resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="KL band prediction">
          {([["low", "KL < 0.5"], ["mid", "KL 0.5–2"], ["high", "KL > 2"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={klPrediction === option} onClick={() => { setKlPrediction(option); setKlPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${klPrediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setKlPredictionChecked(true)} disabled={!klPrediction} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {klPredictionChecked && (
          <p role="status" className="mt-2 text-sm">{klPrediction === actualKlBand
            ? `Correct: measured KL is ${kl.toFixed(3)} nats (ELBO ${elbo.toFixed(3)} = ${expectedLogLikelihood.toFixed(3)} − ${kl.toFixed(3)}).`
            : `Not this time: measured KL is ${kl.toFixed(3)} nats. The μ² and variance terms each add up — drag μ toward 0 and logσ² toward 0 and watch KL fall to 0 at the prior.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Set the posterior</strong> — x, μ, logσ², decoder σ define q exactly.</li>
          <li><strong className="text-foreground">2. Read the ELBO split</strong> — reconstruction expectation minus KL pull.</li>
          <li><strong className="text-foreground">3. Optimize the posterior</strong> — grid search shows μ shrinking toward the prior.</li>
        </ol>
      </div>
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
      <div className="mt-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground" role="group" aria-label="Latent line highlighting and export">
        <span className="font-medium">Highlight:</span>
        {([["data", "data x"], ["mean", "posterior mean μ"], ["samples", "samples z"]] as const).map(([group, label]) => (
          <button key={group} type="button" aria-pressed={activeGroup === group} onClick={() => setActiveGroup((current) => (current === group ? null : group))} className={`rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary ${activeGroup === group ? "bg-secondary text-foreground" : ""}`}>{label}</button>
        ))}
        <button type="button" onClick={exportFigureSvg} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary">Export figure SVG</button>
        <button type="button" onClick={exportPythonVae} className="rounded-full border border-border px-2.5 py-1 font-medium hover:bg-secondary">Export Python</button>
      </div>
      <figure className="mt-4" aria-label="Reparameterized latent samples on the number line">
        <svg ref={svgRef} viewBox="0 0 560 64" className="h-auto w-full" role="img" aria-label={`Latent samples at the current mu and log-variance: ${samples.map((v) => v.toFixed(2)).join(", ")}`}>
          <rect width="560" height="64" fill="var(--background)" />
          <line x1={px(lineMin)} x2={px(lineMax)} y1={36} y2={36} stroke="currentColor" strokeOpacity="0.35" />
          <g opacity={activeGroup === null || activeGroup === "data" ? 1 : 0.15}>
            <circle cx={px(x)} cy={36} r="5" fill="var(--data-amber)" />
            <text x={px(x)} y={16} textAnchor="middle" fontSize="10" className="fill-muted-foreground">x={x.toFixed(1)}</text>
          </g>
          <g opacity={activeGroup === null || activeGroup === "mean" ? 1 : 0.15}>
            <circle cx={px(mu)} cy={36} r="5" fill="var(--data-blue)" />
            <text x={px(mu)} y={56} textAnchor="middle" fontSize="10" className="fill-muted-foreground">μ={mu.toFixed(1)}</text>
          </g>
          <g opacity={activeGroup === null || activeGroup === "samples" ? 1 : 0.15}>
            {samples.map((z, i) => (
              <circle key={i} cx={px(z)} cy={36} r="3" fill="var(--data-purple)" opacity="0.75" />
            ))}
          </g>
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
      <details className="mt-3 rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
        <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): from log p(x) to the ELBO, and why μ shrinks</summary>
        <p className="mt-2">
          Start from log p(x) = log ∫p(x|z)p(z)dz. Multiply and divide by any posterior q(z): log p(x) = log E_q[p(x|z)p(z)/q(z)], and Jensen&apos;s inequality (log is concave, so log of an expectation ≥ expectation of the log) gives log p(x) ≥ E_q[log p(x|z)] − KL(q‖p) — the ELBO, a lower bound whose gap is exactly KL(q‖true posterior). Both terms are closed form here: with decoder N(z,σ_d²) and identity mean, E_q[log N(x;z,σ_d²)] needs only E[(x−z)²]=(x−μ)²+Var(z); and the Gaussian KL above follows by integrating log(q/p) term by term. Optimizing the sum trades reconstruction (pulling μ toward x) against KL (pulling μ,σ² toward the prior 0,1) — the grid optimum sitting strictly between 0 and x is that trade-off made visible. Reparameterization z=μ+σε with ε∼N(0,1) fixed then makes samples differentiable in μ and σ without changing their distribution.
        </p>
      </details>
      <p className="mt-3 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the VAE subsection: KaTeX ELBO/KL/reparameterization formulas, KL-band prediction, step strip, expandable Jensen derivation, latent-line highlighting, SVG + Python exports) · live computation uses only the current browser page.</p>
    </section>
  );
}

function GanLossChart({ result }: { result: GanRunResult }) {
  const [activeLine, setActiveLine] = useState<"discriminator" | "generator" | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const exportFigureSvg = () => {
    const node = svgRef.current;
    if (!node) return;
    const clone = node.cloneNode(true) as SVGSVGElement;
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    clone.setAttribute("width", "560");
    clone.setAttribute("height", "180");
    const text = resolveCssVarsInSvg(new XMLSerializer().serializeToString(clone));
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "gan-loss-chart.svg";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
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
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="gan-loss-title gan-loss-desc">
        <title id="gan-loss-title">Discriminator and generator losses over alternating steps</title>
        <desc id="gan-loss-desc">Blue discriminator loss and amber generator (non-saturating) loss per alternating step on seeded batches. Losses are clipped to the plotted range; divergence at high learning rates is visible.</desc>
        <rect width={width} height={height} fill="var(--background)" />
        <path d={pathFor("discriminatorLoss")} fill="none" stroke="var(--data-blue)" strokeWidth="2" opacity={activeLine === null || activeLine === "discriminator" ? 1 : 0.15} />
        <path d={pathFor("generatorLoss")} fill="none" stroke="var(--data-amber)" strokeWidth="2" opacity={activeLine === null || activeLine === "generator" ? 1 : 0.15} />
        <text x={margins.left} y={height - 6} fontSize="10" className="fill-muted-foreground">step 0 · D {result.history[0].discriminatorLoss.toFixed(2)} / G {result.history[0].generatorLoss.toFixed(2)}</text>
        <text x={width - margins.right} y={height - 6} textAnchor="end" fontSize="10" className="fill-muted-foreground">step {result.history.at(-1)?.step} · D {result.history.at(-1)?.discriminatorLoss.toFixed(2)} / G {result.history.at(-1)?.generatorLoss.toFixed(2)}</text>
      </svg>
      <figcaption id="gan-loss-caption" className="mt-2 flex flex-wrap items-center gap-4 text-xs text-muted-foreground">
        <button type="button" aria-pressed={activeLine === "discriminator"} onClick={() => setActiveLine((current) => (current === "discriminator" ? null : "discriminator"))} className={`inline-flex items-center rounded px-1 ${activeLine === "discriminator" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />discriminator</button>
        <button type="button" aria-pressed={activeLine === "generator"} onClick={() => setActiveLine((current) => (current === "generator" ? null : "generator"))} className={`inline-flex items-center rounded px-1 ${activeLine === "generator" ? "bg-secondary text-foreground" : ""}`}><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />generator (non-saturating)</button>
        <button type="button" onClick={exportFigureSvg} className="rounded border border-border px-2 py-1 hover:bg-secondary">Export figure SVG</button>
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

  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  useEffect(() => { setPredictionChecked(false); }, [steps, learningRate]);
  const minimaxHtml = useMemo(() => katex.renderToString(MINMAX_TEX, { throwOnError: false }), []);
  const final = result?.history.at(-1) ?? null;
  const actualCoverageBand: "high" | "mid" | "low" | null = !final ? null
    : final.coverage >= 0.75 ? "high" : final.coverage >= 0.25 ? "mid" : "low";
  const exportPythonGan = () => {
    if (!result || !final) return;
    const lines = [
      "# Recompute mode coverage from the final generator samples in plain Python.",
      `samples = [${result.finalSamples.map((value) => value.toFixed(4)).join(", ")}]`,
      "modes = [-2.0, 2.0]",
      "covered = [x for x in samples if any(abs(x - m) <= 0.75 for m in modes)]",
      "left = sum(1 for x in samples if abs(x - modes[0]) <= 0.75) / len(samples)",
      "right = sum(1 for x in samples if abs(x - modes[1]) <= 0.75) / len(samples)",
      `print(f"coverage recomputed={len(covered) / len(samples):.4f} lesson computed: {final.coverage.toFixed(4)}")`,
      `print(f"left share recomputed={left:.4f} lesson: {final.leftShare.toFixed(4)}; right share recomputed={right:.4f} lesson: {final.rightShare.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "gan-coverage-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };
  const stripMin = -6;
  const stripMax = 6;
  const stripPx = (v: number) => 24 + ((Math.max(stripMin, Math.min(stripMax, v)) - stripMin) / (stripMax - stripMin)) * 512;

  return (
    <section aria-labelledby="gan-title" className="mt-6 rounded-lg border border-border bg-card p-5">
      <h2 id="gan-title" className="text-base font-semibold">GAN · alternating updates against a bimodal target (mode collapse is the lesson)</h2>
      <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">
        Generator G(z) = a·z + b over z ~ U[−1,1] (unimodal — a single stretched uniform) versus a bimodal target: equal mixture of N(−2, 0.4²) and N(+2, 0.4²). Discriminator logit is quadratic (w·x + q·x² + c) so “both tails are real” is expressible. Training alternates finite-difference gradient steps on seeded batches. Watch coverage: the generator can stretch (a grows) but its mass also fills the empty middle — and at high learning rates training diverges outright. Both failure modes are measured below; neither is hidden.
      </p>
      <p className="mt-2 overflow-x-auto text-sm leading-7"><span role="math" aria-label="GAN minimax objective" dangerouslySetInnerHTML={{ __html: minimaxHtml }} /> — this fixture trains the generator with the non-saturating form instead (below).</p>

      <div className="mt-4 rounded-lg border border-border bg-background p-4" aria-labelledby="gan-predict-title">
        <h3 id="gan-predict-title" className="text-sm font-semibold">Predict before you train</h3>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          At the current steps and learning rate, predict final mode coverage (fraction of generator samples within 0.75 of either target mode at ±2): at least 75%, 25–75%, or under 25%. The check grades against the measured coverage after the run. Changing steps or learning rate resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Mode coverage prediction">
          {([["high", "coverage ≥ 75%"], ["mid", "coverage 25–75%"], ["low", "coverage < 25%"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-md border border-border px-3 py-1.5 text-xs font-medium hover:bg-secondary ${prediction === option ? "bg-secondary" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !final} className="rounded-md bg-foreground px-3 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && final && actualCoverageBand && (
          <p role="status" className="mt-2 text-sm">{prediction === actualCoverageBand
            ? `Correct: measured coverage is ${(final.coverage * 100).toFixed(0)}% (L ${(final.leftShare * 100).toFixed(0)}% / R ${(final.rightShare * 100).toFixed(0)}%).`
            : `Not this time: measured coverage is ${(final.coverage * 100).toFixed(0)}% (L ${(final.leftShare * 100).toFixed(0)}% / R ${(final.rightShare * 100).toFixed(0)}%). A unimodal linear generator stretched over two modes necessarily fills the empty middle — coverage counts only mass near ±2.`}</p>
        )}
        <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Alternate updates</strong> — discriminator and generator take turns on seeded batches.</li>
          <li><strong className="text-foreground">2. Watch coverage</strong> — stretch (a grows) fills the middle; high lr diverges.</li>
          <li><strong className="text-foreground">3. Measure both modes</strong> — left/right shares expose one-sided collapse.</li>
        </ol>
      </div>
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
                  <line x1={stripPx(mode)} x2={stripPx(mode)} y1={8} y2={64} stroke="var(--data-blue)" strokeOpacity="0.35" strokeDasharray="3 3" />
                  <text x={stripPx(mode)} y={70} textAnchor="middle" fontSize="10" className="fill-muted-foreground">{mode > 0 ? "+2" : "−2"}</text>
                </g>
              ))}
              {result.finalReal.map((x, i) => (
                <circle key={`r${i}`} cx={stripPx(x)} cy={28} r="2.5" fill="var(--data-blue)" opacity="0.7" />
              ))}
              {result.finalSamples.map((x, i) => (
                <circle key={`g${i}`} cx={stripPx(x)} cy={44} r="2.5" fill="var(--data-amber)" opacity="0.8" />
              ))}
            </svg>
            <figcaption className="mt-1 text-xs text-muted-foreground">Blue (top): fresh target samples. Amber (bottom): final generator samples. A unimodal generator stretched over both modes also fills the center where the target has no mass — coverage and the gap are both visible.</figcaption>
          </figure>
          <p className="text-xs text-muted-foreground">
            Try learning rate 1.0+: losses explode and coverage collapses to zero — alternating GAN updates have no convergence guarantee, and this four-parameter system shows it without any image-sized machinery. Real GANs add capacity, normalization, and stabilization machinery precisely because of failure modes like these.
          </p>
          <button type="button" onClick={exportPythonGan} className="rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-secondary">Export Python</button>
          <details className="rounded-lg border border-border p-3 text-xs leading-5 text-muted-foreground">
            <summary className="cursor-pointer font-semibold text-foreground">Derivation (expandable): the minimax game, the non-saturating trick, and why one line cannot cover two modes</summary>
            <p className="mt-2">
              The discriminator maximizes E[log D(x)] + E[log(1−D(G(z)))] — reward for scoring real samples high and generated samples low — while the generator minimizes the same value, which at the ideal equilibrium (D*=1/2 everywhere) corresponds to minimizing a Jensen–Shannon divergence between distributions. Early in training D easily rejects G(z), saturating log(1−D(G(z))) with near-zero gradients; the non-saturating generator loss −log D(G(z)) used here keeps gradient signal precisely then. Capacity is the other lesson: G(z)=az+b over z∼U[−1,1] is one stretched uniform interval, so covering modes at −2 and +2 (a≈2) forces uniform mass across the empty middle where the target has none — coverage (mass within 0.75 of a mode) can look decent while the middle is wrongly filled, and left/right shares expose one-sided collapse that a single coverage number would average away. Alternating finite-difference steps on this game have no convergence guarantee: at high learning rates the updates overshoot and losses diverge, exactly as measured above.
            </p>
          </details>
          <p className="text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass on the VAE+GAN subsections: KaTeX ELBO/KL/minimax formulas, KL-band and coverage predictions, step strips, expandable Jensen/minimax derivations, chart+line highlighting, SVG + Python exports) · live computation uses only the current browser page. Next in this lab: guidance below (follow-up audit).</p>
        </div>
      )}
    </section>
  );
}
