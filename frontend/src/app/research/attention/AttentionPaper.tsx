"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import {
  MAX_PROMPT_CHARS,
  MODEL_PROVENANCE,
  runTinyTransformer,
  type TinyTransformerResult,
} from "@confluence/transformer-core/tiny-transformer";

const PRESET_PROMPTS = ["the cat sat", "the cat sat on the mat"] as const;

function tryRun(prompt: string): { result: TinyTransformerResult | null; error: string } {
  try {
    return { result: runTinyTransformer(prompt), error: "" };
  } catch (error) {
    return { result: null, error: error instanceof Error ? error.message : "This prompt is outside the fixture's bounds." };
  }
}

function AttentionGrid({ result, headIndex }: { result: TinyTransformerResult; headIndex: number }) {
  const head = result.heads[headIndex];
  const [selectedRow, setSelectedRow] = useState(result.tokens.length - 1);
  const safeRow = Math.min(selectedRow, result.tokens.length - 1);
  const rowWeights = head.weights[safeRow];
  const rowScores = head.scores[safeRow];
  const rowSum = rowWeights.reduce((sum, value) => sum + value, 0);

  return (
    <div>
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[440px] text-left text-sm">
          <caption className="sr-only">Causal attention weights for head {headIndex + 1}; masked future positions have no score and zero weight</caption>
          <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2">Query ↓ / Key →</th>
              {result.tokens.map((token, index) => (
                <th key={index} scope="col" className="px-3 py-2 font-mono normal-case">{token.text}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {result.tokens.map((queryToken, row) => (
              <tr key={row} className={row === safeRow ? "bg-secondary/70" : undefined}>
                <th scope="row" className="px-3 py-2">
                  <button
                    type="button"
                    onClick={() => setSelectedRow(row)}
                    aria-pressed={row === safeRow}
                    className="font-mono underline-offset-4 hover:underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
                  >
                    {queryToken.text}
                  </button>
                </th>
                {head.weights[row].map((weight, column) => {
                  const masked = head.scores[row][column] === null;
                  return (
                    <td key={column} className="px-3 py-2 font-mono tabular-nums" style={masked ? undefined : { backgroundColor: `rgba(37, 99, 235, ${Math.min(0.85, weight).toFixed(3)})`, color: weight > 0.45 ? "#fff" : undefined }}>
                      {masked ? "masked" : weight.toFixed(3)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-sm text-muted-foreground">
        Selected query <span className="font-mono text-foreground">{result.tokens[safeRow].text}</span>: weights sum to{" "}
        <span className="font-mono text-foreground">{rowSum.toFixed(6)}</span> over allowed positions; every future position is masked before the softmax, so it receives exactly zero weight.
      </p>
      <div className="mt-3 overflow-x-auto rounded-lg border border-border">
        <table className="w-full min-w-[440px] text-left text-sm">
          <caption className="sr-only">Scores and weights for the selected query row in head {headIndex + 1}</caption>
          <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Key token</th><th className="px-3 py-2">Score Q·K/√d</th><th className="px-3 py-2">Weight</th></tr></thead>
          <tbody className="divide-y divide-border">
            {result.tokens.map((token, column) => (
              <tr key={column}>
                <th scope="row" className="px-3 py-2 font-mono font-medium">{token.text}</th>
                <td className="px-3 py-2 font-mono">{rowScores[column] === null ? "masked (−∞)" : rowScores[column]!.toFixed(4)}</td>
                <td className="px-3 py-2 font-mono">{rowWeights[column].toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function AttentionPaper() {
  const [prompt, setPrompt] = useState<string>(PRESET_PROMPTS[0]);
  const [headIndex, setHeadIndex] = useState(0);
  const [challengeChoice, setChallengeChoice] = useState<number | null>(null);
  const [challengeChecked, setChallengeChecked] = useState(false);

  const { result, error } = useMemo(() => tryRun(prompt), [prompt]);
  const challengeTarget = useMemo(() => {
    if (!result) return null;
    const lastRow = result.heads[1].weights[result.heads[1].weights.length - 1];
    return lastRow.indexOf(Math.max(...lastRow));
  }, [result]);
  const challengePassed = Boolean(result && challengeTarget !== null && challengeChoice === challengeTarget);

  return (
    <div className="mx-auto max-w-5xl px-4 pb-16 pt-10 sm:px-6 lg:px-8">
      <header className="max-w-3xl">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Interactive research paper · attention mechanisms</p>
        <h1 className="mt-3 text-4xl font-semibold tracking-tight sm:text-5xl">Attention Is All You Need</h1>
        <p className="mt-3 text-base leading-7 text-muted-foreground">
          Ashish Vaswani et al., 2017 · <a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">arXiv:1706.03762</a>
        </p>
        <p className="mt-4 text-base leading-7 text-muted-foreground">
          The paper replaced recurrence and convolution with a single operation: let every position look at every other position, weight what it finds by relevance, and mix accordingly. This page explains that mechanism and lets you compute it live on a tiny, fixed-weight teaching transformer — the same fixture as the <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">Transformer microscope lab</Link>. It is a conceptual demonstration at miniature scale, not a replication of the paper&apos;s training runs or benchmarks.
        </p>
        <p className="mt-3 inline-flex rounded-full border border-emerald-700/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-medium text-emerald-800 dark:text-emerald-300">Live local computation · {MODEL_PROVENANCE}</p>
      </header>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="problem-heading">
        <h2 id="problem-heading" className="text-xl font-semibold text-foreground">1 · The problem: sequence models had to be sequential</h2>
        <p>Recurrent networks process tokens one step at a time: information from token 1 must survive every intervening step to influence token 100, and training cannot be parallelized across positions. Convolutional alternatives shorten that path only with many stacked layers. The paper asks what happens if the path length between any two positions is always one step — and nothing else connects them.</p>
        <div className="overflow-x-auto rounded-lg border border-border">
          <table className="w-full min-w-[480px] text-left text-sm">
            <caption className="sr-only">Per-layer complexity, sequential operations and maximum path length from the paper</caption>
            <thead className="bg-secondary/60 text-xs uppercase tracking-wide text-muted-foreground"><tr><th className="px-3 py-2">Layer type</th><th className="px-3 py-2">Complexity per layer</th><th className="px-3 py-2">Sequential operations</th><th className="px-3 py-2">Maximum path length</th></tr></thead>
            <tbody className="divide-y divide-border">
              <tr><th scope="row" className="px-3 py-2 font-medium">Self-attention</th><td className="px-3 py-2 font-mono">O(n² · d)</td><td className="px-3 py-2 font-mono">O(1)</td><td className="px-3 py-2 font-mono">O(1)</td></tr>
              <tr><th scope="row" className="px-3 py-2 font-medium">Recurrent</th><td className="px-3 py-2 font-mono">O(n · d²)</td><td className="px-3 py-2 font-mono">O(n)</td><td className="px-3 py-2 font-mono">O(n)</td></tr>
              <tr><th scope="row" className="px-3 py-2 font-medium">Convolutional (kernel k)</th><td className="px-3 py-2 font-mono">O(k · n · d²)</td><td className="px-3 py-2 font-mono">O(1)</td><td className="px-3 py-2 font-mono">O(log n)*</td></tr>
            </tbody>
          </table>
        </div>
        <p className="text-xs">*with dilated convolutions; O(n/k) otherwise. Values follow Table 1 of the paper (n = sequence length, d = model dimension). Self-attention trades quadratic compute in sequence length for constant path length and full parallelism.</p>
      </section>

      <section className="mt-8 space-y-4 text-sm leading-7 text-muted-foreground" aria-labelledby="mechanism-heading">
        <h2 id="mechanism-heading" className="text-xl font-semibold text-foreground">2 · The mechanism: scaled dot-product attention</h2>
        <p>Each position produces three vectors: a <strong className="text-foreground">query</strong> (“what am I looking for?”), a <strong className="text-foreground">key</strong> (“what do I offer?”) and a <strong className="text-foreground">value</strong> (“what will be mixed if selected?”). Attention scores every key against the query, normalizes with a softmax, and returns the weighted sum of values:</p>
        <p className="rounded-lg border border-border bg-secondary/50 p-4 font-mono text-sm text-foreground">Attention(Q, K, V) = softmax(QKᵀ / √dₖ + mask) · V</p>
        <p>Dividing by √dₖ keeps dot products from growing with dimension, which would push the softmax into saturated regions with tiny gradients. In this decoder-style fixture the mask adds −∞ to future positions before the softmax, so a token can never attend to what comes later — inspect the grid below: masked cells show <span className="font-mono text-foreground">null</span> scores and exactly zero weight. <strong className="text-foreground">Multi-head</strong> attention runs several of these in parallel with different projections, letting different heads track different relations; the demo below uses the fixture&apos;s real two heads, whose weights are fixed teaching values, not learned ones.</p>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="demo-heading">
        <h2 id="demo-heading" className="text-xl font-semibold">3 · Compute it: masked attention on the tiny fixture</h2>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          Predict first: in head 2, which token does the last position attend to most? Then run the fixture. Editing the prompt recomputes queries, keys, scores and weights immediately; only the fixture&apos;s bounded vocabulary behaviour applies (unknown words still tokenize, sequences are capped at 7 words plus BOS).
        </p>

        <div className="mt-5 space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <label className="min-w-[220px] flex-1 text-sm">
              <span className="text-muted-foreground">Prompt (fixture words work best: the cat sat on mat .)</span>
              <input
                aria-label="Attention demo prompt"
                type="text"
                value={prompt}
                maxLength={MAX_PROMPT_CHARS}
                onChange={(event) => { setPrompt(event.target.value); setChallengeChoice(null); setChallengeChecked(false); }}
                className="mt-1 w-full rounded-md border border-border bg-background px-3 py-2 font-mono text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
              />
            </label>
            <div className="flex flex-wrap gap-2" aria-label="Preset prompts">
              {PRESET_PROMPTS.map((preset) => (
                <button key={preset} type="button" onClick={() => { setPrompt(preset); setChallengeChoice(null); setChallengeChecked(false); }} className="rounded-lg border border-border px-3 py-2 font-mono text-xs hover:bg-secondary focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">{preset}</button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Attention head">
            {[0, 1].map((index) => (
              <button
                key={index}
                type="button"
                aria-pressed={headIndex === index}
                onClick={() => setHeadIndex(index)}
                className={`rounded-lg border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${headIndex === index ? "border-primary bg-secondary font-semibold" : "border-border hover:bg-secondary"}`}
              >
                Head {index + 1}
              </button>
            ))}
            <span className="text-xs text-muted-foreground">Select a query row in the grid to inspect its exact scores.</span>
          </div>

          {error && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{error}</p>}
          {result && <AttentionGrid key={`${result.prompt}-${headIndex}`} result={result} headIndex={headIndex} />}
        </div>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-card p-5 sm:p-6" aria-labelledby="challenge-heading">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Try it · computed challenge</p>
        <h2 id="challenge-heading" className="mt-1 text-lg font-semibold">Read the last row of head 2</h2>
        <p className="mt-2 text-sm leading-6 text-muted-foreground">
          With the current prompt, the last token&apos;s query in head 2 puts its largest weight on one key. Choose it, then check against the computed grid — the answer is read from the same live fixture result, so changing the prompt changes the question.
        </p>
        {result && challengeTarget !== null && (
          <div className="mt-4 flex flex-wrap gap-2" role="group" aria-label="Challenge choices">
            {result.tokens.map((token, index) => (
              <button
                key={index}
                type="button"
                aria-pressed={challengeChoice === index}
                onClick={() => { setChallengeChoice(index); setChallengeChecked(false); }}
                className={`rounded-lg border px-3 py-2 font-mono text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${challengeChoice === index ? "border-primary bg-secondary font-semibold" : "border-border hover:bg-secondary"}`}
              >
                {token.text}
              </button>
            ))}
          </div>
        )}
        <button type="button" onClick={() => setChallengeChecked(true)} disabled={!result || challengeChoice === null} className="mt-4 rounded-lg bg-foreground px-4 py-2 text-sm font-semibold text-background focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:cursor-not-allowed disabled:opacity-50">Check answer</button>
        {challengeChecked && result && challengeTarget !== null && (
          <p role="status" className="mt-3 text-sm">
            {challengePassed
              ? `Correct: head 2's last query attends most to “${result.tokens[challengeTarget].text}” with weight ${result.heads[1].weights[result.heads[1].weights.length - 1][challengeTarget].toFixed(4)}. Switch to head 1 in the demo and compare — the heads genuinely disagree.`
              : `Not yet: the largest head-2 weight for the last query is on “${result.tokens[challengeTarget].text}”. Look at the last row of the head-2 grid and try again.`}
          </p>
        )}
      </section>

      <section className="mt-8 space-y-3 text-sm leading-7 text-muted-foreground" aria-labelledby="limits-heading">
        <h2 id="limits-heading" className="text-xl font-semibold text-foreground">4 · What this page does not show</h2>
        <ul className="list-disc space-y-2 pl-5">
          <li><strong className="text-foreground">No training and no benchmark replication.</strong> The fixture&apos;s weights are hand-authored constants chosen so the arithmetic is inspectable. Nothing here was optimized on data, and no WMT scores or ablation conclusions from the paper are reproduced.</li>
          <li><strong className="text-foreground">Attention weights are not explanations.</strong> A large weight shows where this fixed computation mixes information; it does not prove the model “reasoned” about that token. Treat the grid as measured computation, not as a causal story.</li>
          <li><strong className="text-foreground">Scale is deliberately tiny</strong> (≤ 8 positions, 2 heads, 4-dim fixture vectors). The O(n²) cost discussion above is real, but at this size you will never feel it — that is the point of a teaching fixture.</li>
        </ul>
      </section>

      <footer className="mt-8 space-y-3 border-t border-border pt-5 text-xs leading-5 text-muted-foreground">
        <h2 className="font-semibold text-foreground">Primary source and next steps</h2>
        <ul className="space-y-1">
          <li><a className="underline underline-offset-4 hover:text-foreground" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Vaswani et al. (2017), Attention Is All You Need — arXiv:1706.03762</a> Attribution: the complexity table follows Table 1; all demo values are computed by the linked fixture, not taken from the paper.</li>
        </ul>
        <p>Content v1.0.0 · reviewed 11 Dec 2026 · computation runs locally in this page from the current prompt; no network or model download.</p>
        <p>
          <Link href="/labs/transformer" className="underline underline-offset-4 hover:text-foreground">Open the Transformer microscope lab →</Link>
          {" · "}
          <Link href="/labs/tokenizer" className="underline underline-offset-4 hover:text-foreground">or revisit tokenization first</Link>
        </p>
      </footer>
    </div>
  );
}
