"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "Every token contributes to the masked loss", correct: false },
  { label: "Only masked targets contribute, averaged over targets", correct: true },
  { label: "Unmasked tokens are always the targets", correct: false },
  { label: "The loss sums over the vocabulary for each position", correct: false },
];
export function BertPaper() {
  const [tokens, setTokens] = useState(20);
  const [rate, setRate] = useState(15);
  const [p0, setP0] = useState(40);
  const [p1, setP1] = useState(70);
  const [p2, setP2] = useState(20);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const targets = Math.max(1, Math.round((rate / 100) * tokens));
  const loss = useMemo(() => {
    const probs = [p0, p1, p2].map((p) => Math.min(0.999, Math.max(0.001, p / 100)));
    const used = probs.slice(0, Math.min(3, targets));
    return -used.reduce((a, p) => a + Math.log(p), 0) / used.length;
  }, [p0, p1, p2, targets]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Language models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">BERT: Pre-training of Deep Bidirectional Transformers</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Jacob Devlin et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1810.04805">arXiv:1810.04805</a> (2018). This page counts masked targets and averages their losses in a short sequence. BERT is not pretrained here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: context on one side only</h2>
        <p>Next-token prediction trains a model to use left context only. BERT hides a share of tokens and predicts them from both sides, which gives a richer pretraining signal. Predict first: in a 20 token sequence at fifteen percent, how many targets carry loss?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: hide a share, predict it</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">targets ≈ rate × tokens; loss = average −log(true-token probability) over targets</p>
        <p>Most targets become a mask symbol. A small share becomes a random token and the rest stay unchanged, so the model cannot trust the mask symbol alone. Fine-tuning afterwards adapts the pretrained model to a task.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: count targets, average the loss</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Tokens in sequence</span><output className="font-mono">{tokens}</output></span><input aria-label="Tokens in sequence" type="range" min={10} max={200} step={10} value={tokens} onChange={(e) => setTokens(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Mask rate (%)</span><output className="font-mono">{rate}</output></span><input aria-label="Mask rate percent" type="range" min={5} max={40} step={5} value={rate} onChange={(e) => setRate(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>True-token prob 1 (%)</span><output className="font-mono">{p0}</output></span><input aria-label="First true token probability percent" type="range" min={1} max={99} step={1} value={p0} onChange={(e) => setP0(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>True-token prob 2 (%)</span><output className="font-mono">{p1}</output></span><input aria-label="Second true token probability percent" type="range" min={1} max={99} step={1} value={p1} onChange={(e) => setP1(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>True-token prob 3 (%)</span><output className="font-mono">{p2}</output></span><input aria-label="Third true token probability percent" type="range" min={1} max={99} step={1} value={p2} onChange={(e) => setP2(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Masked targets</dt><dd className="mt-1 font-mono text-lg">{targets}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Visible context</dt><dd className="mt-1 font-mono text-lg">{tokens - targets}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Masked loss (nats)</dt><dd className="mt-1 font-mono text-lg">{fmt(loss)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Loss uses up to three example target probabilities, so the counter stays readable when the target count grows. Doubling tokens doubles targets at a fixed rate.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Which tokens enter the masked language modelling loss?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Masked loss contributors">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="bert-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. Only the ${targets} masked targets carry loss terms here. Visible tokens provide context without scoring.` : "Not quite. The average runs over masked targets only. Visible tokens condition the prediction but do not add loss terms."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>No BERT weights run here, so no downstream accuracy is implied.</li><li>Masked loss measures held-token prediction. Task scores need fine-tuning and task data.</li><li>The corruption mix is simplified to counting targets for this demo.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1810.04805">Devlin et al. (arXiv:1810.04805)</a>. Related: <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> · <Link href="/research/attention" className="underline underline-offset-4 hover:text-foreground">Attention file</Link>.</p>
      </section>
    </div>
  );
}
