"use client";

import Link from "next/link";
import { useMemo, useState } from "react";

const fmt = (n: number) => (Number.isFinite(n) ? n.toFixed(4) : "Undefined");
const CHALLENGE = [
  { label: "Lowering temperature changes which caption ranks first", correct: false },
  { label: "Temperature sharpens probabilities without changing the ranking", correct: true },
  { label: "Temperature averages all caption scores together", correct: false },
  { label: "The best score always sits off the diagonal", correct: false },
];
export function ClipPaper() {
  const [matchCos, setMatchCos] = useState(0.8);
  const [missCos, setMissCos] = useState(0.1);
  const [tau, setTau] = useState(0.5);
  const [choice, setChoice] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const { scores, matchProb, loss } = useMemo(() => {
    const s = [matchCos / tau, missCos / tau];
    const mx = Math.max(...s);
    const e = s.map((x) => Math.exp(x - mx));
    const p = e[0] / (e[0] + e[1]);
    return { scores: s, matchProb: p, loss: -Math.log(Math.max(p, 1e-12)) };
  }, [matchCos, missCos, tau]);
  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Multimodal models</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Learning Transferable Visual Models From Natural Language Supervision</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Alec Radford et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2103.00020">arXiv:2103.00020</a> (2021). This page scores one image against two captions with scaled cosine similarity. No encoders run here.
        </p>
      </header>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: labels fixed in advance</h2>
        <p>Standard classifiers predict from a label list fixed before training. CLIP trains image and text encoders together so matching pairs score above mismatches, and text can then act as the classifier. Every image meets every caption in the batch. Predict first: the match cosine is 0.8 and the mismatch is 0.1. What does lowering temperature do to the match probability?</p>
      </section>
      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: cosine, scale, softmax</h2>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">score = cosine / tau; match probability = softmax over the row</p>
        <p>Cosine compares vector directions. Dividing by temperature tau sharpens or softens the row distribution. Training rewards the diagonal match in each row and column of the batch matrix.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: one image, two captions</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Matched cosine</span><output className="font-mono">{matchCos.toFixed(2)}</output></span><input aria-label="Matched cosine similarity" type="range" min={-0.5} max={1} step={0.05} value={matchCos} onChange={(e) => setMatchCos(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Mismatched cosine</span><output className="font-mono">{missCos.toFixed(2)}</output></span><input aria-label="Mismatched cosine similarity" type="range" min={-0.5} max={1} step={0.05} value={missCos} onChange={(e) => setMissCos(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
          <label className="text-sm"><span className="flex justify-between gap-3 text-muted-foreground"><span>Temperature tau</span><output className="font-mono">{tau.toFixed(2)}</output></span><input aria-label="Temperature tau" type="range" min={0.1} max={2} step={0.05} value={tau} onChange={(e) => setTau(Number(e.target.value))} className="mt-2 w-44 accent-blue-600" /></label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" role="status">
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Match score</dt><dd className="mt-1 font-mono text-lg">{fmt(scores[0])}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Mismatch score</dt><dd className="mt-1 font-mono text-lg">{fmt(scores[1])}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Match probability</dt><dd className="mt-1 font-mono text-lg">{fmt(matchProb)}</dd></div>
          <div className="rounded-lg border border-border bg-background p-3"><dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Loss (nats)</dt><dd className="mt-1 font-mono text-lg">{fmt(loss)}</dd></div>
        </dl>
        <p className="mt-3 text-xs text-muted-foreground">Defaults (0.8, 0.1, tau 0.5) give a match probability near 0.8022. Try tau 1 for about 0.6682. Ranking stays fixed either way.</p>
      </section>
      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">What does temperature change in this row?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="Temperature effect">{CHALLENGE.map((o, i) => <label key={o.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm"><input type="radio" name="clip-challenge" className="mt-1" checked={choice === i} onChange={() => { setChoice(i); setChecked(false); }} /><span>{o.label}</span></label>)}</div>
        <button type="button" disabled={choice === null} onClick={() => setChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {checked && choice !== null && <p className="mt-3 text-sm" role="status">{CHALLENGE[choice].correct ? `Correct. Scaling by a positive constant preserves order. At current settings the match probability is ${fmt(matchProb)} with the same winner.` : "Not quite. Temperature rescales every score in the row by the same positive factor, so confidence moves while ranking stays."}</p>}
      </section>
      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5"><li>Vectors are chosen numbers. No image or text encoder runs here.</li><li>A high match probability in a two-caption row does not imply open-world accuracy.</li><li>Identical captions tie at every temperature and split probability between them.</li></ul>
        <p>Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2103.00020">Radford et al. (arXiv:2103.00020)</a>. Related: <Link href="/labs/retrieval" className="underline underline-offset-4 hover:text-foreground">retrieval lab</Link> · <Link href="/research/vit" className="underline underline-offset-4 hover:text-foreground">Vision Transformer file</Link>.</p>
      </section>
    </div>
  );
}
