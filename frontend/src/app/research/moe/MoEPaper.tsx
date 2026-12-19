"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  expertCapacity,
  loadBalancingLoss,
  top1Routing,
} from "@confluence/research-core/moe-math";

const DEMO_BATCH = [
  [2, 0, -1, 0.5],
  [0.5, 2.2, 0, -1],
  [-1, 0, 2.4, 0.2],
  [0.2, -0.5, 0.3, 2.6],
  [1.8, 0.4, 0.1, 0],
  [0, 1.6, 0.4, -0.2],
  [-0.4, 0.1, 1.9, 0.6],
  [0.3, 0, -0.3, 1.5],
];

const CHALLENGE_OPTIONS = [
  { label: "Without a balancing loss, the router can collapse most tokens onto one expert", correct: true },
  { label: "MoE runs only the single largest expert, so routing is free", correct: false },
  { label: "Every token activates every expert, then averages", correct: false },
  { label: "Experts are chosen by the input&apos;s class label", correct: false },
];

export function MoEPaper() {
  const [logits, setLogits] = useState<[number, number, number, number]>([2, 0.5, -0.5, 0]);
  const [capacityFactor, setCapacityFactor] = useState(1.25);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const routing = top1Routing(logits);
  const batch = useMemo(() => [[...logits], ...DEMO_BATCH], [logits]);
  const balanceLoss = loadBalancingLoss(batch);
  const maxProb = Math.max(...routing.probabilities);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 07 / 08 · model architecture</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Mixture of Experts: Switch Transformer</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          William Fedus et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2101.03961">arXiv:2101.03961</a> (2021), building on sparsely-gated MoE.
          Switch routes each token to one expert. Move the four router scores to see the selected expert, probability distribution and batch balancing term. Expert feed-forward networks and distributed training remain outside this local calculation.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The idea: sparse capacity instead of dense width</h2>
        <p>
          A mixture-of-experts layer replaces one feed-forward block with E parallel experts and a small <strong className="text-foreground">router</strong> that sends each token to a few of them.
          Switch simplifies earlier sparse MoE to <strong className="text-foreground">top-1 routing</strong>: each token activates exactly one expert, batched efficiently, while total parameters grow with E.
          Compute per token stays roughly constant as capacity grows — if routing stays balanced.
        </p>
        <p>
          <strong className="text-foreground">Predict first:</strong> if all tokens prefer expert 0, is the model faster or broken?
          {prediction ? ` You said: “${prediction}”. Mostly broken: expert 0 overflows its capacity (tokens get dropped or padded), other experts starve, and effective capacity collapses.` : " Commit, then force one-hot logits below and watch the balancing loss."}
        </p>
        <label className="block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. still fine, just imbalanced" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: router, capacity, balancing loss</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Router:</strong> logits → softmax probabilities over E experts; top-1 picks the expert, its probability scales the expert output.</li>
          <li><strong className="text-foreground">Capacity factor:</strong> each expert accepts at most ⌈cf · tokens/E⌉ tokens per batch. Tokens beyond capacity overflow (dropped to the residual path in Switch). Higher cf wastes compute on padding; lower cf drops more.</li>
          <li><strong className="text-foreground">Load-balancing loss:</strong> E·Σᵢ fᵢ·Pᵢ (fᵢ = dispatch fraction, Pᵢ = mean router probability). It equals 1 at perfect balance and grows toward E under collapse — differentiable pressure toward uniform usage, computed live below.</li>
          <li><strong className="text-foreground">Why it matters at scale:</strong> imbalance concentrates tokens on hot experts (memory/throughput bottlenecks across devices) while cold experts undertrain — sparsity gains evaporate without routing discipline.</li>
        </ul>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: route one token, watch the batch balance</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          {logits.map((value, expert) => (
            <label key={expert} className="text-sm">
              <span className="flex justify-between gap-3 text-muted-foreground"><span>Logit · expert {expert}</span><output className="font-mono">{value.toFixed(1)}</output></span>
              <input
                aria-label={`Router logit expert ${expert}`}
                type="range" min={-4} max={4} step={0.5} value={value}
                onChange={(event) => setLogits((current) => current.map((v, i) => (i === expert ? Number(event.target.value) : v)) as [number, number, number, number])}
                className="mt-2 w-36 accent-blue-600"
              />
            </label>
          ))}
          <label className="text-sm">
            <span className="text-muted-foreground">Capacity factor</span>
            <select aria-label="Capacity factor" value={capacityFactor} onChange={(event) => setCapacityFactor(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value={1}>1.0</option><option value={1.25}>1.25</option><option value={2}>2.0</option>
            </select>
          </label>
        </div>
        <div className="mt-4 space-y-1" role="img" aria-label={`Router probabilities: ${routing.probabilities.map((p, i) => `expert ${i} ${(p * 100).toFixed(1)}%`).join(", ")}`}>
          {routing.probabilities.map((p, expert) => (
            <div key={expert} className="flex items-center gap-2 text-xs">
              <span className={`w-20 font-medium ${expert === routing.expert ? "text-blue-700 dark:text-blue-300" : "text-muted-foreground"}`}>expert {expert}{expert === routing.expert ? " ← top-1" : ""}</span>
              <div className="h-3 flex-1 rounded bg-secondary"><div className={`h-3 rounded ${expert === routing.expert ? "bg-blue-600" : "bg-amber-600/70"}`} style={{ width: `${Math.max(1, (p / maxProb) * 100)}%` }} /></div>
              <span className="w-14 font-mono">{(p * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-3" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Dispatched to</dt>
            <dd className="mt-1 font-mono text-base">expert {routing.expert} · p={routing.probability.toFixed(3)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Batch balance loss E·ΣfᵢPᵢ</dt>
            <dd className="mt-1 font-mono text-base">{balanceLoss.toFixed(3)} (1.0 = balanced)</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Capacity/expert (1024 tok)</dt>
            <dd className="mt-1 font-mono text-base">{expertCapacity(1024, 4, capacityFactor)} tokens</dd>
          </div>
        </dl>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          The first batch row is your token; the other eight are fixed demo tokens. Push your logits to [4, −4, −4, −4] and watch the dispatch and balancing term. Equal logits produce equal probabilities, though a deterministic top-1 tie can still send tokens unevenly. Check assignments as well as the loss.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">Why does Switch need a load-balancing loss and capacity limits?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="MoE routing challenge">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="moe-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span>{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? `Correct — routers are rich-get-richer systems; Switch adds E·ΣfᵢPᵢ (currently ${balanceLoss.toFixed(2)} on the demo batch) and caps per-expert tokens.`
              : `Not quite — top-1 routing without pressure collapses onto a few experts: capacity overflows, tokens drop, and most parameters never train. Watch the balance loss as you skew the logits.`}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>No expert feed-forward networks run here — routing probabilities and losses are exact, expert outputs are not computed. The transformer microscope&apos;s MLP is dense and labeled as such.</li>
          <li>Multi-device expert parallelism, all-to-all communication, token dropping effects and trained-model load statistics from the paper are described, not replicated.</li>
          <li>Top-k (k &gt; 1) variants, shared experts and fine-grained expert-choice routing are later designs; this page teaches the Switch top-1 core.</li>
        </ul>
        <p>
          Primary sources: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2101.03961">Fedus et al., Switch Transformers (arXiv:2101.03961)</a> ·{" "}
          <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1701.0658">Shazeer et al., Outrageously Large Neural Networks (arXiv:1701.0658)</a>.
          Related in Confluence: <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> ·{" "}
          <Link href="/labs/inference-efficiency" className="underline underline-offset-4 hover:text-foreground">inference-efficiency lab</Link>.
        </p>
      </section>
    </div>
  );
}
