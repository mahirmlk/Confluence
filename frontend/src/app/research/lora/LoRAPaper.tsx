"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  bestRank1Approximation,
  frobeniusNorm,
  mergeLoraUpdate,
  parameterCounts,
  plantedDelta,
  subtract,
} from "@confluence/research-core/lora-math";

function MatrixTable({ caption, matrix }: { caption: string; matrix: number[][] }) {
  return (
    <figure>
      <figcaption className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{caption}</figcaption>
      <table className="mt-1 border-collapse font-mono text-xs" aria-label={caption}>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              {row.map((value, j) => (
                <td key={j} className="border border-border px-2 py-1 text-right">{Number.isInteger(value) || Math.abs(value) < 0.01 ? value.toFixed(0) : value.toFixed(2)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

const CHALLENGE_OPTIONS = [
  { label: "d · r", correct: false },
  { label: "2 · d · r (one d×r and one r×d factor)", correct: true },
  { label: "d² / r", correct: false },
  { label: "r²", correct: false },
];

export function LoRAPaper() {
  const [dimension, setDimension] = useState(768);
  const [rank, setRank] = useState(8);
  const [scale, setScale] = useState(1);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const counts = parameterCounts(dimension, Math.min(rank, dimension));
  const planted = useMemo(() => plantedDelta(), []);
  const rank1 = useMemo(() => bestRank1Approximation(planted.target), [planted]);
  const rank1Error = rank1 ? frobeniusNorm(subtract(planted.target, rank1.approximation)) : 0;
  const targetNorm = frobeniusNorm(planted.target);
  const merged = useMemo(() => {
    const identity = planted.target.map((row, i) => row.map((_, j) => (i === j ? 1 : 0)));
    return mergeLoraUpdate(identity, planted.factorsB, planted.factorsA, scale * 2, 2);
  }, [planted, scale]);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 03 / 08 · model adaptation</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">LoRA: Low-Rank Adaptation of Large Language Models</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Edward Hu et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2106.09685">arXiv:2106.09685</a> (2021).
          LoRA freezes a weight matrix and trains a smaller update through two factors. Use the controls to check parameter counts and a small matrix factorization. The original paper evaluates adapted language models; this file computes the update and its storage cost.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: full fine-tuning is expensive to store and serve</h2>
        <p>
          Fine-tuning updates every weight of a pretrained model. For a square projection of width <span className="font-mono text-foreground">d</span>, that is{" "}
          <span className="font-mono text-foreground">d²</span> trainable parameters per matrix — and a separate full copy of the model per downstream task. The paper&apos;s hypothesis:
          the <em>update</em> ΔW needed for adaptation has low intrinsic rank, so it can be represented far more cheaply than the weights themselves.
        </p>
        <p>
          LoRA freezes the pretrained weight <span className="font-mono text-foreground">W</span> and parametrizes the update as a product of two thin matrices:{" "}
          <span className="font-mono text-foreground">ΔW = B·A</span> with <span className="font-mono text-foreground">B</span> of shape d×r and <span className="font-mono text-foreground">A</span> of shape r×d,{" "}
          <span className="font-mono text-foreground">r ≪ d</span>. Forward: <span className="font-mono text-foreground">h = Wx + (α/r)·BAx</span>. Only A and B train.
        </p>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: rank is the budget</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Trainable count:</strong> 2·d·r instead of d². At d = 768, r = 8: 12,288 vs 589,824 — about 2.1% (try it below). The frozen W still occupies memory; optimizer state and per-task storage shrink with r.</li>
          <li><strong className="text-foreground">Initialization:</strong> A starts random Gaussian, B starts at zero — so ΔW = 0 at step zero and training begins exactly at the pretrained model.</li>
          <li><strong className="text-foreground">Scaling α/r:</strong> a constant (α over rank) normalizes the update magnitude as r changes, so you can sweep r without retuning the step size purely for scale.</li>
          <li><strong className="text-foreground">Merging at inference:</strong> W′ = W + (α/r)·BA folds the adapter back into the base weights — zero added latency when merged, as demonstrated numerically below. (Deploy unmerged when you need to swap adapters per request.)</li>
          <li><strong className="text-foreground">Where it applies:</strong> the paper applies LoRA to attention projections (Wq, Wv in its main experiments) and studies which matrices to adapt; adapting more matrices at the same rank costs more trainables — rank and placement are separate budget dials.</li>
        </ul>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: parameter budget and an exact factorization</h2>
        <p className="mt-3 rounded-lg border border-border bg-background p-3 text-sm leading-6">
          <strong>Predict first:</strong> at d = 768, going from r = 8 to r = 16 — how much does the trainable count grow, and what fraction of full fine-tuning is it then?
          {prediction && <span className="mt-1 block text-muted-foreground">Your prediction: “{prediction}” — check it against the counters after moving the sliders. It doubles linearly in r; the fraction of d² stays tiny while r ≪ d/2.</span>}
        </p>
        <label className="mt-3 block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. doubles, still only a few percent" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Projection width d</span><output className="font-mono">{dimension}</output></span>
            <input aria-label="Projection width d" type="range" min={64} max={4096} step={64} value={dimension} onChange={(event) => setDimension(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>LoRA rank r</span><output className="font-mono">{rank}</output></span>
            <input aria-label="LoRA rank r" type="range" min={1} max={64} step={1} value={rank} onChange={(event) => setRank(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Merge scale α/r</span>
            <select aria-label="Merge scale alpha over r" value={scale} onChange={(event) => setScale(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value={0.5}>0.5</option>
              <option value={1}>1</option>
              <option value={2}>2</option>
            </select>
          </label>
        </div>
        <div className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Full fine-tune (d²)</span>
            <p className="mt-1 font-mono text-lg">{counts.full.toLocaleString()}</p>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">LoRA trainable (2dr)</span>
            <p className="mt-1 font-mono text-lg">{counts.lora.toLocaleString()}</p>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Share of full</span>
            <p className="mt-1 font-mono text-lg">{counts.ratioPercent.toFixed(2)}%</p>
          </div>
        </div>

        <div className="mt-6">
          <h3 className="text-sm font-semibold">A planted rank-2 update, factored exactly</h3>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">
            The target ΔW below was built as B*·A* with the factors shown — so rank 2 represents it with <strong className="text-foreground">zero</strong> error.
            The best rank-1 approximation (power iteration, computed live) cannot: its Frobenius error is {rank1Error.toFixed(3)} against ‖ΔW‖<sub>F</sub> = {targetNorm.toFixed(3)}.
            Rank is not a free dial: below the update&apos;s true rank, error is structural. Merging with scale α/r = {scale} applied to W = I gives first row [{merged[0].map((v) => v.toFixed(1)).join(", ")}].
          </p>
          <div className="mt-3 flex flex-wrap gap-6">
            <MatrixTable caption="Target ΔW = B*·A* (4×4)" matrix={planted.target} />
            <MatrixTable caption="B* (4×2)" matrix={planted.factorsB} />
            <MatrixTable caption="A* (2×4)" matrix={planted.factorsA} />
            {rank1 && <MatrixTable caption={`Best rank-1 approx (σ=${rank1.singularValue.toFixed(2)})`} matrix={rank1.approximation} />}
          </div>
        </div>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">
          For a square d×d projection adapted at rank r, the trainable parameter count is:
        </p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="LoRA trainable parameter count">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="lora-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span className="font-mono text-xs sm:text-sm">{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">
          Check answer
        </button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? `Correct — B has d·r entries and A has r·d, totaling 2·d·r. At your current sliders (d=${dimension}, r=${rank}) that is ${counts.lora.toLocaleString()} vs ${counts.full.toLocaleString()} full.`
              : `Not quite — both factors train: B is d×r and A is r×d, so 2·d·r total. At your current sliders that is ${counts.lora.toLocaleString()} vs ${counts.full.toLocaleString()} full.`}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>No pretrained model is adapted here. The <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> is a tiny teaching transformer inspected by hand; LoRA training on it (or any real model) is not implemented, and no quality claim is made.</li>
          <li>Parameter counts are exact arithmetic for one square projection. Whole-model savings depend on which matrices are adapted and at what rank — the paper&apos;s ablations, not this page, are the evidence.</li>
          <li>The planted ΔW is rank-2 by construction to make exactness checkable; real adaptation updates are not guaranteed to be exactly low-rank, which is why rank choice is an empirical dial.</li>
          <li>Quantized-base variants (e.g. QLoRA) and serving-time adapter swapping are related techniques mentioned for orientation only; neither runs here.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2106.09685">Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (arXiv:2106.09685)</a>.
          Related in Confluence: <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> ·{" "}
          <Link href="/labs/text-generation" className="underline underline-offset-4 hover:text-foreground">token sampling lesson</Link> ·{" "}
          <Link href="/research/resnet" className="underline underline-offset-4 hover:text-foreground">ResNet paper page</Link>.
        </p>
      </section>
    </div>
  );
}
