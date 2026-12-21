"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "When the ratio passes the bound, the raw term keeps growing the objective", correct: false },
  { label: "The clipped term caps the objective once the clip binds", correct: true },
  { label: "The clip changes the advantage estimate itself", correct: false },
  { label: "A flat objective proves the policy stopped changing", correct: false },
];
export function PpoPaper() {
  const [ratio, setRatio] = useState(1.5);
  const [adv, setAdv] = useState(2);
  const [eps, setEps] = useState(0.2);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const { raw, clipped, objective, binding } = useMemo(() => {
    const lo = 1 - eps, hi = 1 + eps;
    const r = ratio * adv;
    const c = Math.min(hi, Math.max(lo, ratio)) * adv;
    const obj = Math.min(r, c);
    return { raw: r, clipped: c, objective: obj, binding: obj === c && c !== r };
  }, [ratio, adv, eps]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Reinforcement learning</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Proximal Policy Optimization Algorithms</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          John Schulman et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1707.06347">arXiv:1707.06347</a> (2017). This page evaluates the clipped surrogate for one action. No policy is trained here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: one update can wreck the policy</h2>
        <p>Policy gradient data comes from the old policy. A large update makes that data stale, because action probabilities under the new policy no longer match the collected behaviour. PPO limits how far the probability ratio can move the objective. Predict first: advantage is positive and the ratio climbs past the bound. What happens to the objective?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: take the pessimistic term</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">objective = min(r·A, clip(r, 1−eps, 1+eps)·A)</p>
        <p>The minimum picks whichever term is worse for the update direction advantage favours. Beyond the bound, further movement in that direction earns nothing from this sample.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: find where the clip binds</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Probability ratio r</span><output className="font-mono">{ratio.toFixed(2)}</output></span><input aria-label="Probability ratio r" type="range" min={0} max={3} step={0.05} value={ratio} onChange={(e) => setRatio(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Advantage A</span><output className="font-mono">{adv.toFixed(1)}</output></span><input aria-label="Advantage A" type="range" min={-3} max={3} step={0.5} value={adv} onChange={(e) => setAdv(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Clip width eps</span><output className="font-mono">{eps.toFixed(2)}</output></span><input aria-label="Clip width epsilon" type="range" min={0} max={0.5} step={0.05} value={eps} onChange={(e) => setEps(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Raw term r·A</dt><dd className="mt-1 font-mono text-lg">{fmt(raw)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Clipped term</dt><dd className="mt-1 font-mono text-lg">{fmt(clipped)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Objective used</dt><dd className="mt-1 font-mono text-lg">{fmt(objective)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Clip status</dt><dd className="mt-1 font-mono text-base">{binding ? "Binding" : "Not binding"}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Defaults (r 1.5, A 2, eps 0.2) use 2.4, from the clipped ratio 1.2. Try A negative with r below 0.8 to see the other side bind.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Past the bound with positive advantage, what happens to the objective?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Clip behaviour past bound">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="ppo-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. The minimum selects the clipped term, currently ${fmt(objective)}. Raising r further leaves it unchanged while the raw term (${fmt(raw)}) keeps climbing.` : "Not quite. The minimum discards the growing raw term once the clip binds, so this sample stops rewarding further movement that way."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>One sample is scored here. Learning needs collected rollouts, advantage estimates and repeated updates.</li><li>A flat objective region does not prove parameters stopped changing.</li><li>Advantage values are taken as given. Their estimation error passes straight into the bound.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1707.06347">Schulman et al. (arXiv:1707.06347)</a>. Related: <Link href="/labs/reinforcement" className="underline underline-offset-4 hover:text-foreground">reinforcement lab</Link> · <Link href="/research/dpo" className="underline underline-offset-4 hover:text-foreground">DPO file</Link>.</p>
      </section>
    </div>
  );
}
