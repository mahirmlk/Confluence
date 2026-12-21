"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "Each example is normalized on its own, with no batch statistics", correct: false },
  { label: "Mean and variance come from the current mini-batch, then gamma and beta rescale", correct: true },
  { label: "Running averages from training are used during training batches", correct: false },
  { label: "The batch is sorted before statistics are computed", correct: false },
];

export function BatchNormPaper() {
  const [last, setLast] = useState(6);
  const [gamma, setGamma] = useState(2);
  const [beta, setBeta] = useState(1);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const { batch, mu, sd, xhat, y } = useMemo(() => {
    const values = [2, 4, 4, last];
    const m = values.reduce((a, b) => a + b, 0) / values.length;
    const v = values.reduce((a, b) => a + (b - m) ** 2, 0) / values.length;
    const s = Math.sqrt(v + 1e-5);
    const xh = values.map((x) => (x - m) / s);
    return { batch: values, mu: m, sd: Math.sqrt(v), xhat: xh, y: xh.map((x) => gamma * x + beta) };
  }, [last, gamma, beta]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Network training</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Batch Normalization: Accelerating Deep Network Training</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Sergey Ioffe and Christian Szegedy · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1502.03167">arXiv:1502.03167</a> (2015). This page normalizes one four-value batch exactly. Change the last value, gamma and beta, and read the statistics move. It does not train a network.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: scales drift between layers</h2>
        <p>Each layer in a deep network receives activations from the layer before it. As weights update, those distributions shift, so later layers repeatedly adapt to moving inputs. The paper standardizes each feature over a mini-batch and then learns a scale and shift per feature. Predict first: if the last batch value rises from 6 to 10, what happens to the first value after normalization?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: centre, rescale, then learn</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">xhat = (x − mean) / sqrt(variance + eps); &nbsp; y = gamma·xhat + beta</p>
        <p>Training uses the current batch mean and variance. Inference normally uses running averages gathered during training. Gamma and beta can restore any mean and spread the next layer needs, including the original distribution.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: one batch, moving statistics</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Fourth value</span><output className="font-mono">{last}</output></span><input aria-label="Fourth batch value" type="range" min={0} max={12} step={1} value={last} onChange={(e) => setLast(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Gamma</span><output className="font-mono">{gamma.toFixed(1)}</output></span><input aria-label="Gamma scale" type="range" min={0} max={3} step={0.5} value={gamma} onChange={(e) => setGamma(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Beta</span><output className="font-mono">{beta.toFixed(1)}</output></span><input aria-label="Beta shift" type="range" min={-2} max={3} step={0.5} value={beta} onChange={(e) => setBeta(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <div className="mt-4 overflow-x-auto rounded-lg border border-border"><table className="w-full min-w-[480px] text-left text-sm"><caption className="sr-only">Batch values with normalized and output values</caption><thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Batch x</th><th className="px-3 py-2">Normalized xhat</th><th className="px-3 py-2">Output y</th></tr></thead><tbody className="divide-y divide-border">{batch.map((x, i) => <tr key={i}><td className="px-3 py-2 font-mono">{x}</td><td className="px-3 py-2 font-mono">{fmt(xhat[i])}</td><td className="px-3 py-2 font-mono">{fmt(y[i])}</td></tr>)}</tbody></table></div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Batch mean</dt><dd className="mt-1 font-mono text-lg">{fmt(mu)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Batch std</dt><dd className="mt-1 font-mono text-lg">{fmt(sd)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mean of xhat</dt><dd className="mt-1 font-mono text-lg">{fmt(xhat.reduce((a, b) => a + b, 0) / xhat.length)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Raising the fourth value moves the mean and standard deviation, so the first normalized value changes even though its own input stayed at 2.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Where do the mean and variance come from during training?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Batch normalization statistics source">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="bn-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? "Correct. Training batches supply their own statistics. Running averages are the inference-time rule, and gamma and beta then rescale the result." : "Not quite. During training the current mini-batch supplies the mean and variance. Running averages belong to inference."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>No network is trained here, so no speed or accuracy claim from the paper is tested.</li><li>Gradients through the batch statistics are described in the guide below, not computed live.</li><li>One feature is shown. Real layers normalize each feature with its own statistics and parameters.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1502.03167">Ioffe and Szegedy (arXiv:1502.03167)</a>. Related: <Link href="/labs/neural" className="underline underline-offset-4 hover:text-foreground">neural network lab</Link> · <Link href="/research/adam" className="underline underline-offset-4 hover:text-foreground">Adam reading file</Link>.</p>
      </section>
    </div>
  );
}
