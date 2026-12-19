"use client";

import Link from "next/link";
import { useState } from "react";
import {
  dpoLoss,
  implicitReward,
  logRatioAdvantage,
  winProbability,
} from "@confluence/research-core/dpo-math";

function LogProbSlider({ label, value, onChange }: { label: string; value: number; onChange: (next: number) => void }) {
  return (
    <label className="text-sm">
      <span className="flex justify-between gap-3 text-muted-foreground"><span>{label}</span><output className="font-mono">{value.toFixed(1)}</output></span>
      <input aria-label={label} type="range" min={-12} max={0} step={0.5} value={value} onChange={(event) => onChange(Number(event.target.value))} className="mt-2 w-40 accent-blue-600" />
    </label>
  );
}

const CHALLENGE_OPTIONS = [
  { label: "It trains a separate reward model, then runs PPO against it", correct: false },
  { label: "It reparameterizes the reward in terms of the policy/reference log-ratios and optimizes the preference likelihood directly", correct: true },
  { label: "It averages the chosen and rejected responses into one target", correct: false },
  { label: "It copies the reference model&apos;s weights into the policy each epoch", correct: false },
];

export function DPOPaper() {
  const [chosenPolicy, setChosenPolicy] = useState(-2);
  const [chosenRef, setChosenRef] = useState(-3);
  const [rejectedPolicy, setRejectedPolicy] = useState(-4);
  const [rejectedRef, setRejectedRef] = useState(-3);
  const [beta, setBeta] = useState(0.1);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const chosenAdv = logRatioAdvantage(chosenPolicy, chosenRef);
  const rejectedAdv = logRatioAdvantage(rejectedPolicy, rejectedRef);
  const margin = implicitReward(chosenPolicy, chosenRef, beta) - implicitReward(rejectedPolicy, rejectedRef, beta);
  const loss = dpoLoss(chosenPolicy, chosenRef, rejectedPolicy, rejectedRef, beta);
  const winProb = winProbability(chosenPolicy, chosenRef, rejectedPolicy, rejectedRef, beta);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 06 / 08 · language model alignment</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Direct Preference Optimization</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Rafael Rafailov et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2305.18290">arXiv:2305.18290</a> (2023).
          Change four response log probabilities to see how a preferred and rejected pair enters the DPO loss. The calculation is exact for the chosen numbers. Training a policy requires many such pairs and model updates, which this page does not run.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: RLHF&apos;s reward model + RL loop is indirect</h2>
        <p>
          Classic RLHF first fits a reward model r(x, y) to human preferences, then optimizes the policy against that reward with a KL penalty to a reference model — a two-stage,
          unstable pipeline. DPO&apos;s observation: for the KL-regularized objective, the optimal policy has a closed form in terms of the reward —
          <span className="font-mono text-foreground"> π*(y|x) ∝ π_ref(y|x)·exp(r(x,y)/β)</span>. Inverting it expresses the reward itself through log-ratios:
          <span className="font-mono text-foreground"> r(x,y) = β·log(π(y|x)/π_ref(y|x)) + const(x)</span>.
        </p>
        <p>
          Substitute that reward into the Bradley–Terry preference model and the unknown partition term cancels in pairwise differences. Preferences become a direct classification loss on the policy — no reward model, no RL loop.
        </p>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: one loss, four log-probabilities</h2>
        <p>
          For a chosen response y_w and rejected y_l, DPO minimizes{" "}
          <span className="font-mono text-foreground">L = −log σ(β·[(logπ(y_w) − logπ_ref(y_w)) − (logπ(y_l) − logπ_ref(y_l))])</span>.
          The bracketed advantages are exactly the sliders below. β controls how far the policy may move from the reference per unit reward evidence:
          at fixed log-probability differences, a larger β makes the displayed margin sharper. In policy training, β also sets the scale of the reference constraint in the derivation. The slider shows the first effect without fitting a policy.
        </p>
        <p>
          <strong className="text-foreground">Predict first:</strong> if the policy already prefers the chosen response (both advantages equal), what is the loss?
          {prediction ? ` You predicted: “${prediction}”. Equal advantages give margin 0, win-probability σ(0) = 0.5, and loss ln 2 ≈ 0.693 — check with the sliders at defaults.` : " Commit, then set the pairs equal below and verify."}
        </p>
        <label className="block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. loss is 0" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: one preference pair, exact DPO arithmetic</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <LogProbSlider label="log π(y_w) chosen · policy" value={chosenPolicy} onChange={setChosenPolicy} />
          <LogProbSlider label="log π_ref(y_w) chosen · reference" value={chosenRef} onChange={setChosenRef} />
          <LogProbSlider label="log π(y_l) rejected · policy" value={rejectedPolicy} onChange={setRejectedPolicy} />
          <LogProbSlider label="log π_ref(y_l) rejected · reference" value={rejectedRef} onChange={setRejectedRef} />
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>β</span><output className="font-mono">{beta.toFixed(2)}</output></span>
            <input aria-label="DPO beta" type="range" min={0.05} max={1} step={0.05} value={beta} onChange={(event) => setBeta(Number(event.target.value))} className="mt-2 w-40 accent-blue-600" />
          </label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-4" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Chosen advantage → implicit reward</dt>
            <dd className="mt-1 font-mono text-base">{chosenAdv.toFixed(1)} → {(beta * chosenAdv).toFixed(2)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Rejected advantage → implicit reward</dt>
            <dd className="mt-1 font-mono text-base">{rejectedAdv.toFixed(1)} → {(beta * rejectedAdv).toFixed(2)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">DPO loss −log σ(βΔ)</dt>
            <dd className="mt-1 font-mono text-base">{loss.toFixed(4)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Implied win probability σ(βΔ)</dt>
            <dd className="mt-1 font-mono text-base">{winProb.toFixed(4)}</dd>
          </div>
        </dl>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          βΔ (implicit reward margin) is currently <span className="font-mono">{margin.toFixed(3)}</span>. Raising β at fixed log-ratios sharpens both rewards and confidence; lowering β flattens the loss toward ln 2. Note the loss only sees <em>differences</em> to the reference — the policy can satisfy it while degrading absolute chosen likelihoods, a known DPO failure mode discussed in follow-up work, not hidden here.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">What does DPO remove from the RLHF pipeline?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="DPO mechanism">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="dpo-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span>{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? "Correct — the KL-regularized optimum lets reward be written through policy/reference log-ratios, so preference pairs train the policy directly. No reward model is fit and no RL rollouts are needed."
              : "Not quite — DPO inverts the KL-regularized optimum: r(x,y) = β·log(π/π_ref) + const, and the const cancels between chosen and rejected. The separate reward-model + RL stages disappear."}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>One pair of log-probabilities is arithmetic, not training: no gradients flow, no policy updates, and sequence-level log-probs in real DPO sum over tokens with length effects this page does not model.</li>
          <li>The Bradley–Terry preference model, offline-pair assumptions and known issues (likelihood displacement, β sensitivity, preference-data quality) are described, not measured.</li>
          <li>Confluence&apos;s LLM lab teaches with a tiny fixed-weight transformer; preference optimization on a real model is a tracked LLM-05 gap, and this page centers the objective math only.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2305.18290">Rafailov et al., Direct Preference Optimization (arXiv:2305.18290)</a>.
          Related in Confluence: <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> ·{" "}
          <Link href="/labs/text-generation" className="underline underline-offset-4 hover:text-foreground">token sampling lesson</Link> ·{" "}
          <Link href="/research/lora" className="underline underline-offset-4 hover:text-foreground">LoRA paper page</Link>.
        </p>
      </section>
    </div>
  );
}
