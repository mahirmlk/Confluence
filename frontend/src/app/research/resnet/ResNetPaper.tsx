"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  gradientFactor,
  gradientTrace,
} from "@confluence/research-core/residual-gradients";

const CHALLENGE_OPTIONS = [
  { label: "a^L — every block multiplies the gradient by its Jacobian", correct: false },
  { label: "(1 + a)^L — the shortcut adds derivative 1 to each block's a", correct: true },
  { label: "1 + a^L — depth only matters once, at the end", correct: false },
  { label: "Depth has no effect once a shortcut exists", correct: false },
];

function formatFactor(value: number): string {
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 0.001 && magnitude <= 10000) return value.toFixed(4);
  return value.toExponential(2);
}

function GradientChart({ jacobian, maxDepth }: { jacobian: number; maxDepth: number }) {
  const trace = useMemo(() => gradientTrace(maxDepth, jacobian), [jacobian, maxDepth]);
  const width = 640;
  const height = 220;
  const margins = { left: 52, right: 14, top: 12, bottom: 28 };
  const logOf = (value: number) => (value === 0 ? -Infinity : Math.log10(Math.abs(value)));
  const finiteLogs = trace.flatMap((row) => [logOf(row.plain), logOf(row.residual)]).filter(Number.isFinite);
  const lo = Math.min(-2, ...finiteLogs);
  const hi = Math.max(2, ...finiteLogs);
  const px = (depth: number) => margins.left + (depth / Math.max(1, maxDepth)) * (width - margins.left - margins.right);
  const py = (log: number) => {
    const clamped = Math.max(lo, Math.min(hi, log));
    return margins.top + (1 - (clamped - lo) / (hi - lo)) * (height - margins.top - margins.bottom);
  };
  const pathFor = (key: "plain" | "residual") =>
    trace
      .map((row) => `L ${px(row.depth).toFixed(1)} ${py(logOf(row[key])).toFixed(1)}`)
      .join(" ")
      .replace(/^L/, "M");
  return (
    <figure aria-labelledby="resnet-chart-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="resnet-chart-title resnet-chart-desc">
        <title id="resnet-chart-title">Log magnitude of the gradient multiplier versus depth</title>
        <desc id="resnet-chart-desc">
          Plain stack multiplier a to the power L versus residual stack multiplier (1 + a) to the power L,
          for per-block Jacobian a = {jacobian.toFixed(2)}, plotted on a log10 scale. The plain curve
          collapses toward zero depth by depth while the residual curve stays near the identity path.
        </desc>
        <rect width={width} height={height} fill="var(--background)" />
        {[0, -10, -20, -30, -40, -50, -60].filter((tick) => tick >= lo - 0.01 && tick <= hi + 0.01).map((tick) => (
          <g key={tick}>
            <line x1={margins.left} x2={width - margins.right} y1={py(tick)} y2={py(tick)} stroke="currentColor" strokeOpacity="0.12" />
            <text x={margins.left - 6} y={py(tick) + 3} textAnchor="end" fontSize="10" className="fill-muted-foreground">10^{tick}</text>
          </g>
        ))}
        <line x1={margins.left} x2={width - margins.right} y1={py(0)} y2={py(0)} stroke="currentColor" strokeOpacity="0.35" strokeDasharray="4 3" />
        <text x={margins.left} y={height - 8} fontSize="10" className="fill-muted-foreground">0 blocks</text>
        <text x={width - margins.right} y={height - 8} textAnchor="end" fontSize="10" className="fill-muted-foreground">{maxDepth} blocks</text>
        <path d={pathFor("plain")} fill="none" stroke="var(--data-amber)" strokeWidth="2" />
        <path d={pathFor("residual")} fill="none" stroke="var(--data-blue)" strokeWidth="2" />
      </svg>
      <figcaption id="resnet-chart-caption" className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-amber-600" />plain stack: a^L</span>
        <span><span className="mr-1 inline-block h-0 w-3 border-t-2 border-blue-600" />residual stack: (1+a)^L</span>
        <span>y axis: log₁₀ magnitude, clamped at the plotted range</span>
      </figcaption>
    </figure>
  );
}

export function ResNetPaper() {
  const [depth, setDepth] = useState(20);
  const [jacobian, setJacobian] = useState(0.1);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const plain = gradientFactor(depth, jacobian, false);
  const residual = gradientFactor(depth, jacobian, true);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 02 / 08 · computer vision</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Deep Residual Learning for Image Recognition</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Kaiming He et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1512.03385">arXiv:1512.03385</a> (2015).
          A residual block adds its input to a learned branch. Change depth and the branch derivative below to see how that shortcut affects one gradient path. The paper studies trained convolutional networks; this scalar calculation isolates the shortcut&apos;s derivative.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: degradation, not overfitting</h2>
        <p>
          Empirically, making a plain network deeper eventually makes it <em>harder to optimize</em>: beyond a point, the deeper model&apos;s
          <strong className="text-foreground"> training error is higher</strong> than the shallower model&apos;s — even though the deeper model can in principle
          represent the shallower one by copying its layers and setting the extra layers to the identity. That is not overfitting (training error itself rises);
          it is an optimization failure. Solvers struggle to learn identity maps through stacked nonlinear layers, and gradients must pass through every layer&apos;s Jacobian.
        </p>
        <p>
          The paper&apos;s reformulation: instead of asking stacked layers to fit a desired mapping <span className="font-mono text-foreground">H(x)</span> directly,
          let them fit the <strong className="text-foreground">residual</strong> <span className="font-mono text-foreground">F(x) = H(x) − x</span>, with the output{" "}
          <span className="font-mono text-foreground">y = F(x) + x</span>. If the identity is already close to optimal, the solver only has to push{" "}
          <span className="font-mono text-foreground">F → 0</span> — plausibly far easier than fitting an identity through nonlinearities.
        </p>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: shortcuts change the gradient algebra</h2>
        <p>
          A residual block computes <span className="font-mono text-foreground">y = F(x, {"{W}"}) + x</span>, then applies the activation. When input and output
          dimensions match, the shortcut is parameter-free identity. When dimensions change, the paper uses a projection shortcut (a 1×1 convolution, typically with stride)
          so the addition is well-defined. Two block designs carry the paper:
        </p>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Basic block</strong> (ResNet-34 style): two 3×3 convolutions with batch normalization and ReLU, shortcut added before the final activation.</li>
          <li><strong className="text-foreground">Bottleneck block</strong> (ResNet-50 and deeper): 1×1 reduces channels, 3×3 convolves at the reduced width, 1×1 expands back — e.g. a 256-channel stage input squeezed to 64 for the 3×3, then restored to 256. Cheap per block, so depth stays affordable.</li>
        </ul>
        <p>
          The gradient consequence is the heart of this page. Model each block&apos;s learned branch by one number <span className="font-mono text-foreground">a</span> — its derivative w.r.t. its input.
          A plain stack multiplies the gradient by <span className="font-mono text-foreground">a</span> at every block, giving <span className="font-mono text-foreground">a^L</span> after L blocks:
          vanishing (|a| &lt; 1) or exploding (|a| &gt; 1) exponentially. A residual block&apos;s derivative is <span className="font-mono text-foreground">1 + a</span> — the shortcut contributes its own
          derivative of 1 — so L blocks give <span className="font-mono text-foreground">(1 + a)^L</span>, which stays near 1 when the learned branch is small. The identity path is always open for both signal and gradient.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: gradient multipliers vs depth</h2>
        <p className="mt-3 rounded-lg border border-border bg-background p-3 text-sm leading-6">
          <strong>Predict first:</strong> with a = 0.10 and 20 blocks, will the plain stack&apos;s gradient be larger or smaller than the residual stack&apos;s — and by roughly what factor?
          {prediction && <span className="mt-1 block text-muted-foreground">Your prediction is recorded above the sliders; check it against the numbers after you move them. (No score — the point is to commit before seeing the multipliers.)</span>}
        </p>
        <label className="mt-3 block text-sm">
          <span className="text-muted-foreground">Your prediction (optional, for the challenge below)</span>
          <input
            type="text"
            value={prediction}
            onChange={(event) => setPrediction(event.target.value)}
            placeholder="e.g. plain vanishes, residual stays near 1"
            className="mt-1 w-full max-w-md rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
          />
        </label>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Depth (blocks)</span><output className="font-mono">{depth}</output></span>
            <input aria-label="Residual blocks depth" type="range" min={1} max={60} step={1} value={depth} onChange={(event) => setDepth(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Per-block Jacobian a</span><output className="font-mono">{jacobian.toFixed(2)}</output></span>
            <input aria-label="Per-block Jacobian" type="range" min={-0.4} max={0.4} step={0.05} value={jacobian} onChange={(event) => setJacobian(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
        </div>
        <div className="mt-4 grid gap-2 text-sm sm:grid-cols-2" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Plain stack multiplier a^L</span>
            <p className="mt-1 font-mono text-lg">{formatFactor(plain)}</p>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Residual stack multiplier (1+a)^L</span>
            <p className="mt-1 font-mono text-lg">{formatFactor(residual)}</p>
          </div>
        </div>
        <div className="mt-4">
          <GradientChart jacobian={jacobian} maxDepth={depth} />
        </div>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          Try a negative a: the plain multiplier alternates sign with depth parity while the residual multiplier stays positive (for a &gt; −1) and decays far more slowly. Try a = 0.40 at depth 60: the residual multiplier explodes upward while the plain one vanishes — shortcuts protect the identity path, but persistently positive branch Jacobians still compound; structure does not repeal explosion.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">
          With per-block Jacobian a and L stacked blocks, the residual network&apos;s gradient multiplier is:
        </p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Residual gradient multiplier">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="resnet-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span className="font-mono text-xs sm:text-sm">{option.label}</span>
            </label>
          ))}
        </div>
        <button
          type="button"
          disabled={challengeChoice === null}
          onClick={() => setChallengeChecked(true)}
          className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40"
        >
          Check answer
        </button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? `Correct — each residual block contributes derivative 1 + a, so L blocks give (1 + a)^L. At your current sliders that is ${formatFactor(residual)} versus the plain ${formatFactor(plain)}.`
              : "Not quite — differentiate y = F(x) + x: the shortcut x contributes derivative 1 alongside the branch's a, giving 1 + a per block, compounded to (1 + a)^L over L blocks."}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>The demo is an exact <strong className="text-foreground">scalar</strong> model (one number per block). Real ResNets have matrix Jacobians, batch normalization, activations and learned weights; no trained ResNet runs here, and no ImageNet/CIFAR numbers are replicated or claimed.</li>
          <li>Convolution mechanics live in the <Link href="/labs/vision" className="underline underline-offset-4 hover:text-foreground">vision lab</Link>, which uses fixed 3×3 kernels on a synthetic 9×9 image (correlation, stride, ReLU, pooling, components). A learned CNN trained end-to-end is a tracked gap in the audit, not something this page implies.</li>
          <li>Block channel counts (basic 3×3 pairs; bottleneck 1×1→3×3→1×1) describe the paper&apos;s ResNet-34/50 designs; they are architecture descriptions, not measurements from this site.</li>
          <li>Shortcuts ease optimization; they do not guarantee it. Depth, initialization, normalization and learning-rate schedules still matter — see the neural lab&apos;s builder, optimizer race and sequence lessons for the optimization side taught here.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1512.03385">He et al., Deep Residual Learning for Image Recognition (arXiv:1512.03385)</a>.
          Related in Confluence: <Link href="/labs/vision" className="underline underline-offset-4 hover:text-foreground">vision lab</Link> ·{" "}
          <Link href="/labs/neural" className="underline underline-offset-4 hover:text-foreground">neural lab</Link> ·{" "}
          <Link href="/research/attention" className="underline underline-offset-4 hover:text-foreground">Attention paper page</Link>.
        </p>
      </section>
    </div>
  );
}
