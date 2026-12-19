"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  conditionalPath,
  conditionalVelocity,
  integrateMidpoint,
  makeParticlePairs,
  type Vec2,
} from "@confluence/research-core/flow-matching-math";

const CHALLENGE_OPTIONS = [
  { label: "It integrates a learned velocity field (an ODE) from noise to data", correct: true },
  { label: "It gradually destroys data with a β noise schedule, like DDPM", correct: false },
  { label: "It stacks invertible transforms and computes exact likelihoods", correct: false },
  { label: "It alternates a generator and discriminator", correct: false },
];

function ParticleField({ t, pairs }: { t: number; pairs: Array<{ x0: Vec2; x1: Vec2 }> }) {
  const width = 640;
  const height = 280;
  const toPx = (p: Vec2): [number, number] => [((p[0] + 3) / 8) * width, height - ((p[1] + 3) / 6) * height];
  return (
    <figure aria-labelledby="flow-field-caption">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" role="img" aria-labelledby="flow-field-title flow-field-desc">
        <title id="flow-field-title">Particles transported along conditional optimal-transport paths</title>
        <desc id="flow-field-desc">
          Each faint line is one conditional path from a source particle (grey) to its target (outline). At time t = {t.toFixed(2)} the blue dots sit at (1−t)·x0 + t·x1; velocity along each path is the constant x1 − x0.
        </desc>
        <rect width={width} height={height} fill="var(--background)" />
        <line x1={toPx([0, -3])[0]} x2={toPx([0, 3])[0]} y1={toPx([0, -3])[1]} y2={toPx([0, 3])[1]} stroke="currentColor" strokeOpacity="0.15" strokeDasharray="3 4" />
        <line x1={toPx([-3, 0])[0]} x2={toPx([5, 0])[0]} y1={toPx([-3, 0])[1]} y2={toPx([5, 0])[1]} stroke="currentColor" strokeOpacity="0.15" strokeDasharray="3 4" />
        {pairs.map((pair, i) => {
          const [sx, sy] = toPx(pair.x0);
          const [ex, ey] = toPx(pair.x1);
          return <line key={i} x1={sx} y1={sy} x2={ex} y2={ey} stroke="currentColor" strokeOpacity="0.18" />;
        })}
        {pairs.map((pair, i) => {
          const [ex, ey] = toPx(pair.x1);
          return <circle key={`end${i}`} cx={ex} cy={ey} r="4" fill="none" stroke="var(--data-amber)" strokeWidth="1.5" />;
        })}
        {pairs.map((pair, i) => {
          const [px, py] = toPx(conditionalPath(pair.x0, pair.x1, t));
          return <circle key={`now${i}`} cx={px} cy={py} r="3.5" fill="var(--data-blue)" />;
        })}
        {pairs.slice(0, 3).map((pair, i) => {
          const [px, py] = toPx(conditionalPath(pair.x0, pair.x1, t));
          const v = conditionalVelocity(pair.x0, pair.x1);
          const scale = 0.12;
          return <line key={`vel${i}`} x1={px} y1={py} x2={px + v[0] * scale * (width / 8)} y2={py - v[1] * scale * (height / 6)} stroke="var(--data-blue)" strokeWidth="2" />;
        })}
      </svg>
      <figcaption id="flow-field-caption" className="mt-2 flex flex-wrap gap-4 text-xs text-muted-foreground">
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-blue-600" />particle at time t</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full border border-amber-600" />target x₁</span>
        <span>faint lines: conditional OT paths (1−t)x₀ + t·x₁</span>
      </figcaption>
    </figure>
  );
}

export function FlowMatchingPaper() {
  const [t, setT] = useState(0.4);
  const [steps, setSteps] = useState(4);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const pairs = useMemo(() => makeParticlePairs(14, 42), []);
  const integrations = useMemo(() => pairs.slice(0, 5).map((pair) => {
    const end = integrateMidpoint(pair.x0, (_time, point) => {
      // Conditional velocity for the pair owning this trajectory is constant;
      // recover it as (x1 - x0) via the path derivative identity at any point on the line.
      void point;
      return conditionalVelocity(pair.x0, pair.x1);
    }, steps);
    return Math.hypot(end[0] - pair.x1[0], end[1] - pair.x1[1]);
  }), [pairs, steps]);
  const maxError = Math.max(...integrations);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 08 / 08 · generative models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Flow Matching for Generative Modeling</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Yaron Lipman et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2210.02747">arXiv:2210.02747</a> (2022).
          Follow paired particles along straight conditional paths and inspect their constant velocities. The <Link href="/labs/generative#flow-matching" className="underline underline-offset-4 hover:text-foreground">generative lab</Link> also integrates a curved analytic field. This page does not train a velocity network.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The idea: learn a velocity field, integrate an ODE</h2>
        <p>
          Flow matching defines a time-dependent probability path p_t from a simple source p₀ (usually Gaussian noise) to the data distribution p₁, and trains a network v_t(x) to match the path&apos;s
          velocity field u_t(x). Generation integrates the ODE dx/dt = v_t(x) from noise to data. The marginal velocity is intractable directly, so training uses{" "}
          <strong className="text-foreground">conditional</strong> paths built from coupled pairs (x₀, x₁): pick a path p_t(x|x₁) per data point, regress v_t onto its conditional velocity u_t(x|x₁) —
          the conditional objective has the same optimum as the marginal one.
        </p>
        <p>
          <strong className="text-foreground">Predict first:</strong> along the straight conditional OT path x_t = (1−t)x₀ + tx₁, how does the velocity change with t?
          {prediction ? ` You said: “${prediction}”. For this path it does not change: u_t = x₁ − x₀ at every t — which is why the step counter below cannot introduce error for the conditional field.` : " Commit, then drag t and steps."}
        </p>
        <label className="block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. it grows near t=1" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">Three mechanisms that must not be conflated</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Diffusion (DDPM):</strong> a fixed forward SDE adds noise; generation reverses it with a learned score/ε-prediction and stochastic sampling. Flow matching prescribes the probability path and a deterministic velocity instead — the generative lab runs both side by side.</li>
          <li><strong className="text-foreground">Flow matching:</strong> regression onto conditional velocities along chosen paths (OT displacement interpolation here); sampling is ODE integration, step count trades accuracy for NFE on learned fields.</li>
          <li><strong className="text-foreground">Normalizing flows:</strong> a single invertible transform with change-of-variables likelihood; no time-parameterized path or conditional regression. Same word “flow”, different object.</li>
          <li><strong className="text-foreground">Why conditional paths are exact here:</strong> with constant conditional velocity, midpoint integration lands on x₁ exactly for any step count (max endpoint error below, over 5 tracked particles). Learned marginal fields are not constant — step count matters there, and the generative lab&apos;s Euler-vs-midpoint comparison measures it on an analytic field.</li>
        </ul>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: particles along conditional OT paths</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Time t</span><output className="font-mono">{t.toFixed(2)}</output></span>
            <input aria-label="Flow time t" type="range" min={0} max={1} step={0.05} value={t} onChange={(event) => setT(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">ODE steps (midpoint)</span>
            <select aria-label="ODE integration steps" value={steps} onChange={(event) => setSteps(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value={1}>1</option><option value={4}>4</option><option value={16}>16</option><option value={64}>64</option>
            </select>
          </label>
        </div>
        <div className="mt-4"><ParticleField t={t} pairs={pairs} /></div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Conditional velocity u_t</dt>
            <dd className="mt-1 font-mono text-base">x₁ − x₀ (constant in t)</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Max endpoint error · {steps} steps</dt>
            <dd className="mt-1 font-mono text-base">{maxError.toExponential(1)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Particles shown</dt>
            <dd className="mt-1 font-mono text-base">14 seeded pairs</dd>
          </div>
        </dl>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          Raising steps cannot improve the conditional-field result (already exact); with a learned field, more steps reduce integration error at linearly growing NFE. The generative lab&apos;s analytic Gaussian-mixture field is where Confluence demonstrates that trade numerically.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">What kind of object is a flow-matching model?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Flow matching mechanism">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="flow-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span>{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? "Correct — a learned velocity field defines an ODE; integrating from source samples transports them along the probability path to data-like samples."
              : "Not quite — the β-schedule SDE is diffusion (DDPM page), invertible transforms with exact likelihoods are normalizing flows, and generator/discriminator alternation is GANs. Flow matching regresses velocities and integrates an ODE."}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>No velocity network is trained; particles follow the analytic conditional field. The gap between conditional and learned marginal fields is exactly the training problem the paper solves — described, not executed, here.</li>
          <li>The coupling is the fixed affine map in the demo (x₁ = [2 + 1.5x, −1 + 0.5y]); minibatch-OT couplings, stochastic interpolants and guidance variants are orientation only.</li>
          <li>For numerical integration of analytic fields (Euler vs midpoint, step counts, NFE), use the generative lab&apos;s flow-matching section, which measures a true curved field rather than straight conditional paths.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2210.02747">Lipman et al., Flow Matching for Generative Modeling (arXiv:2210.02747)</a>.
          Related in Confluence: <Link href="/labs/generative#flow-matching" className="underline underline-offset-4 hover:text-foreground">generative lab · flow-matching section</Link> ·{" "}
          <Link href="/research/ddpm" className="underline underline-offset-4 hover:text-foreground">DDPM paper page</Link>.
        </p>
      </section>
    </div>
  );
}
