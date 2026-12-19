"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  attentionMacs,
  hbmAccessModel,
  materializedBytes,
  mergeSoftmaxBlocks,
  tileWorkingBytes,
} from "@confluence/research-core/flash-attention-math";

function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${(bytes / 1e3).toFixed(0)} KB`;
}

const CHALLENGE_OPTIONS = [
  { label: "It still materializes the full N×N matrix, just faster", correct: false },
  { label: "It tiles over SRAM blocks with an online softmax, so S and P never exist in HBM", correct: true },
  { label: "It approximates softmax with a Taylor series", correct: false },
  { label: "It drops the scaling by √d", correct: false },
];

export function FlashAttentionPaper() {
  const [sequenceLength, setSequenceLength] = useState(2048);
  const [headDim, setHeadDim] = useState(64);
  const [sramElements, setSramElements] = useState(65536);
  const [bytesPerElement, setBytesPerElement] = useState(2);
  const [prediction, setPrediction] = useState("");
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const macs = attentionMacs(sequenceLength, headDim);
  const materialized = materializedBytes(sequenceLength, bytesPerElement);
  const tile = tileWorkingBytes(64, 64, headDim, bytesPerElement);
  const model = hbmAccessModel(sequenceLength, headDim, sramElements);
  const merged = useMemo(() => mergeSoftmaxBlocks(-1, 2.5, 1.5, 8), []);

  return (
    <div className="mx-auto max-w-4xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header>
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Research file 04 / 08 · inference systems</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</h1>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          Tri Dao et al. · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2205.14135">arXiv:2205.14135</a> (2022).
          FlashAttention tiles attention and combines softmax statistics as blocks arrive. Change sequence length and the tile budget to inspect the paper&apos;s memory model. The counters are calculated estimates, not measurements from a GPU kernel.
        </p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">The problem: attention is memory-bound, not FLOP-bound</h2>
        <p>
          Standard attention computes <span className="font-mono text-foreground">S = QKᵀ</span>, applies softmax row-wise to get <span className="font-mono text-foreground">P</span>, then computes{" "}
          <span className="font-mono text-foreground">PV</span>. Both <span className="font-mono text-foreground">S</span> and <span className="font-mono text-foreground">P</span> are N×N matrices that must be written to and read back from
          high-bandwidth memory (HBM). For long sequences the N² term dominates traffic: GPUs spend their time moving the score matrix, not multiplying. The paper&apos;s model puts
          standard attention at <span className="font-mono text-foreground">Θ(N²d)</span> HBM accesses.
        </p>
        <p>
          <strong className="text-foreground">Predict first:</strong> at N = 2048 in FP16, how large are S and P together? {prediction ? `You guessed: “${prediction}”. The counters below show ${formatBytes(materialized)} — quadratic growth means doubling N quadruples it.` : "Commit to a number, then check the counters below."}
        </p>
        <label className="block max-w-md text-sm">
          <span className="text-muted-foreground">Your prediction (optional)</span>
          <input type="text" value={prediction} onChange={(event) => setPrediction(event.target.value)} placeholder="e.g. about 16 MB" className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring" />
        </label>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">The mechanism: never materialize, rescale online</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">Tiling:</strong> loop over blocks of Q (rows) and K/V (columns) that fit in fast SRAM. Each S tile is consumed and discarded; S and P never exist whole in HBM.</li>
          <li><strong className="text-foreground">Online softmax:</strong> track a running row maximum m and unnormalized sum ℓ per row. When a new K/V block arrives, rescale the accumulated output by exp(m_old − m_new) and add the block&apos;s contribution — exact softmax, computed incrementally. The merge used live below: blocks (m=−1, ℓ=2.5) and (m=1.5, ℓ=8) merge to m={merged.max.toFixed(1)}, ℓ={merged.sum.toFixed(3)}.</li>
          <li><strong className="text-foreground">Recomputation in backward:</strong> rather than storing S/P for the backward pass, recompute them tile by tile from Q/K/V — trading cheap FLOPs for expensive memory traffic, the paper&apos;s central IO-aware trade.</li>
          <li><strong className="text-foreground">Complexity model:</strong> with SRAM capacity M elements, FlashAttention&apos;s HBM accesses scale as Θ(N²d²/M) in the paper&apos;s accounting — larger SRAM, fewer passes over HBM. The counters below evaluate that model; they are not timings.</li>
        </ul>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-lg font-semibold">Try it: memory accounting vs sequence length</h2>
        <div className="mt-4 flex flex-wrap gap-6">
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>Sequence length N</span><output className="font-mono">{sequenceLength}</output></span>
            <input aria-label="Sequence length N" type="range" min={128} max={8192} step={128} value={sequenceLength} onChange={(event) => setSequenceLength(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Head dim d</span>
            <select aria-label="Head dimension" value={headDim} onChange={(event) => setHeadDim(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value={64}>64</option><option value={128}>128</option>
            </select>
          </label>
          <label className="text-sm">
            <span className="flex justify-between gap-3 text-muted-foreground"><span>SRAM elements M</span><output className="font-mono">{sramElements.toLocaleString()}</output></span>
            <input aria-label="SRAM elements M" type="range" min={16384} max={262144} step={16384} value={sramElements} onChange={(event) => setSramElements(Number(event.target.value))} className="mt-2 w-44 accent-blue-600" />
          </label>
          <label className="text-sm">
            <span className="text-muted-foreground">Element size</span>
            <select aria-label="Bytes per element" value={bytesPerElement} onChange={(event) => setBytesPerElement(Number(event.target.value))} className="mt-1 block rounded-md border border-border bg-background px-2 py-1.5">
              <option value={2}>FP16 · 2 B</option><option value={4}>FP32 · 4 B</option>
            </select>
          </label>
        </div>
        <dl className="mt-4 grid gap-2 text-sm sm:grid-cols-2" role="status">
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Materialized S+P (standard)</dt>
            <dd className="mt-1 font-mono text-lg">{formatBytes(materialized)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Attention FLOPs (QKᵀ + PV)</dt>
            <dd className="mt-1 font-mono text-lg">{(2 * macs).toLocaleString()}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">One tile working set (64×64 schematic)</dt>
            <dd className="mt-1 font-mono text-lg">{formatBytes(tile)}</dd>
          </div>
          <div className="rounded-lg border border-border bg-background p-3">
            <dt className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">HBM-access model ratio (standard ÷ flash)</dt>
            <dd className="mt-1 font-mono text-lg">{model.ratio.toFixed(0)}×</dd>
          </div>
        </dl>
        <p className="mt-3 text-xs leading-5 text-muted-foreground">
          Model values at current settings: standard ≈ {model.standard.toExponential(2)} element accesses, flash ≈ {model.flash.toExponential(2)} — the paper&apos;s Θ(N²d) vs Θ(N²d²/M) accounting, evaluated exactly. It is a scaling model, not a measured kernel time; real speedups depend on hardware, kernels and fusion.
        </p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <h2 id="challenge-heading" className="text-lg font-semibold">Challenge</h2>
        <p className="mt-3 text-sm leading-6 text-muted-foreground">How does FlashAttention avoid the N×N HBM traffic?</p>
        <div className="mt-3 space-y-2" role="radiogroup" aria-label="FlashAttention mechanism">
          {CHALLENGE_OPTIONS.map((option, index) => (
            <label key={option.label} className="flex items-start gap-2 rounded-md border border-border bg-background px-3 py-2 text-sm">
              <input type="radio" name="flash-challenge" className="mt-1" checked={challengeChoice === index} onChange={() => { setChallengeChoice(index); setChallengeChecked(false); }} />
              <span>{option.label}</span>
            </label>
          ))}
        </div>
        <button type="button" disabled={challengeChoice === null} onClick={() => setChallengeChecked(true)} className="mt-3 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background disabled:opacity-40">Check answer</button>
        {challengeChecked && challengeChoice !== null && (
          <p className="mt-3 text-sm" role="status">
            {CHALLENGE_OPTIONS[challengeChoice].correct
              ? `Correct — tiling plus online-softmax rescaling keeps S/P tiles in SRAM; the output is exact attention, and the backward pass recomputes tiles instead of storing them. At N=${sequenceLength} that avoids materializing ${formatBytes(materialized)}.`
              : "Not quite — FlashAttention is exact attention: it tiles Q/K/V blocks in SRAM and merges partial softmax statistics online, so the full S and P matrices never exist in HBM."}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li>No FlashAttention kernel runs on this device; the transformer microscope uses a tiny teaching attention computed directly. Speedup numbers from the paper (e.g. wall-clock ratios on specific GPUs) are not replicated or claimed here.</li>
          <li>Tile working-set and HBM-access figures are formula evaluations under stated assumptions (block 64×64, perfect SRAM fit), not profiler output.</li>
          <li>Causal masking, dropout and backward recomputation are described, not executed numerically beyond the online-softmax merge example.</li>
        </ul>
        <p>
          Primary source: <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/2205.14135">Dao et al., FlashAttention (arXiv:2205.14135)</a>.
          Related in Confluence: <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">transformer microscope</Link> ·{" "}
          <Link href="/labs/inference-efficiency" className="underline underline-offset-4 hover:text-foreground">inference-efficiency lab</Link> ·{" "}
          <Link href="/research/attention" className="underline underline-offset-4 hover:text-foreground">Attention paper page</Link>.
        </p>
      </section>
    </div>
  );
}
