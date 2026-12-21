"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "It divides the raw first average by the raw second average with no correction", correct: false },
  { label: "Bias-corrected averages rescale the step, so early steps keep the right size", correct: true },
  { label: "It takes larger steps whenever a gradient flips sign", correct: false },
  { label: "It removes the need to choose a learning rate", correct: false },
];
const EDGE = 1e-8;
function run(grads: number[], b1: number, b2: number, eta: number, correctBias: boolean) {
  let m = 0, v = 0;
  return grads.map((g, i) => {
    const t = i + 1;
    m = b1 * m + (1 - b1) * g;
    v = b2 * v + (1 - b2) * g * g;
    const mh = correctBias ? m / (1 - b1 ** t) : m;
    const vh = correctBias ? v / (1 - b2 ** t) : v;
    return { g, mh, vh, step: (eta * mh) / (Math.sqrt(vh) + EDGE) };
  });
}
export function AdamPaper() {
  const [mode, setMode] = useState<"steady" | "flip">("steady");
  const [eta, setEta] = useState(0.1);
  const [b1, setB1] = useState(0.9);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const rows = useMemo(() => {
    const grads = mode === "steady" ? [2, 2, 2, 2] : [2, -2, 2, -2];
    return run(grads, b1, 0.999, eta, true);
  }, [mode, eta, b1]);
  const rawFirst = useMemo(() => run([2], b1, 0.999, eta, false)[0], [b1, eta]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Optimization</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Adam: A Method for Stochastic Optimization</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Diederik Kingma and Jimmy Ba · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1412.6980">arXiv:1412.6980</a> (2014). This page runs Adam for one parameter through four gradients. No model is optimized here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: one learning rate fits badly</h2>
        <p>Plain gradient descent moves every parameter by the learning rate times its gradient. Parameters with tiny gradients crawl and parameters with large gradients jump. Adam keeps running averages of gradients and squared gradients so each parameter step is rescaled to a comparable size. Predict first: with a steady gradient, how large is the first corrected step?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: two averages and a correction</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">m, v updated each step; mhat = m/(1−beta1^t); step = eta·mhat/(sqrt(vhat)+eps)</p>
        <p>Both averages start at zero, which pulls early estimates toward zero. Dividing by 1 minus beta to the power of t repairs that startup bias. Later steps need the repair less because the factor tends to one.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: steady gradients, then a sign flip</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="text-muted-foreground">Gradient pattern</span><select aria-label="Gradient pattern" value={mode} onChange={(e) => setMode(e.target.value as "steady" | "flip")} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5"><option value="steady">Steady +2</option><option value="flip">Alternating ±2</option></select></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Learning rate eta</span><output className="font-mono">{eta.toFixed(2)}</output></span><input aria-label="Learning rate eta" type="range" min={0.01} max={0.3} step={0.01} value={eta} onChange={(e) => setEta(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Beta1 decay</span><output className="font-mono">{b1.toFixed(2)}</output></span><input aria-label="Beta1 decay" type="range" min={0} max={0.99} step={0.05} value={b1} onChange={(e) => setB1(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <div className="mt-4 overflow-x-auto rounded-lg border border-border"><table className="w-full min-w-[520px] text-left text-sm"><caption className="sr-only">Adam steps for one parameter</caption><thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Step</th><th className="px-3 py-2">Gradient</th><th className="px-3 py-2">Corrected mean mhat</th><th className="px-3 py-2">Corrected mean square vhat</th><th className="px-3 py-2">Step size</th></tr></thead><tbody className="divide-y divide-border">{rows.map((r, i) => <tr key={i}><td className="px-3 py-2 font-mono">{i + 1}</td><td className="px-3 py-2 font-mono">{r.g}</td><td className="px-3 py-2 font-mono">{fmt(r.mh)}</td><td className="px-3 py-2 font-mono">{fmt(r.vh)}</td><td className="px-3 py-2 font-mono">{fmt(r.step)}</td></tr>)}</tbody></table></div>
        <p className="mt-3 text-xs text-muted-foreground" role="status">Without bias correction the first step here would be {fmt(rawFirst.step)} instead of {fmt(rows[0].step)}. Correction matters most at the start.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Why does the first Adam step come out near eta for steady gradients?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Adam first step">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="adam-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. Reduced to steady-gradient arithmetic, the corrected ratio is essentially one, so the step magnitude sits near eta (${fmt(rows[0].step)} at current settings).` : "Not quite. Bias correction restores both averages, so their ratio stays near one for steady gradients and the step lands near eta."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>One parameter is updated here. Full-model training quality needs data, gradients and held-out evaluation.</li><li>Eta still has to be chosen. Rescaling does not remove that decision.</li><li>Try beta1 at zero to see the memory effect vanish when signs flip.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1412.6980">Kingma and Ba (arXiv:1412.6980)</a>. Related: <Link href="/labs/foundations/optimization" className="underline underline-offset-4 hover:text-foreground">optimization lab</Link> · <Link href="/research/batch-norm" className="underline underline-offset-4 hover:text-foreground">Batch Normalization file</Link>.</p>
      </section>
    </div>
  );
}
