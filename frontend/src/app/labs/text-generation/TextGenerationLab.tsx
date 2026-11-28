"use client";

import Link from "next/link";
import { useState } from "react";
import type { FormEvent } from "react";
import { runSamplingExperiment } from "@/lib/transformer/sampling.mjs";
import type { SamplingMode, SamplingResult } from "@/lib/transformer/sampling.mjs";

const MAX_NEW_TOKENS = 6;

export function TextGenerationLab() {
  const [prompt, setPrompt] = useState("the cat");
  const [mode, setMode] = useState<SamplingMode>("greedy");
  const [seed, setSeed] = useState(42);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(3);
  const [maxNewTokens, setMaxNewTokens] = useState(4);
  const [result, setResult] = useState<SamplingResult | null>(null);
  const [error, setError] = useState("");

  const run = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setError("");
    try {
      setResult(runSamplingExperiment(prompt, { mode, seed, temperature, topK, maxNewTokens }));
    } catch (runError) {
      setResult(null);
      setError(runError instanceof Error ? runError.message : "Sampling could not run.");
    }
  };

  return (
    <main className="min-h-screen bg-background text-foreground">
      <div className="mx-auto max-w-6xl space-y-6 px-4 py-8 md:px-8 md:py-12">
        <header className="space-y-3">
          <Link href="/labs/transformer" className="text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">← Back to the transformer microscope</Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="text-3xl font-semibold tracking-tight">Next-token sampling</h1>
            <span className="rounded-full border border-amber-700/30 bg-amber-500/10 px-2.5 py-1 text-xs font-medium text-amber-900 dark:text-amber-200">Untrained teaching fixture</span>
          </div>
          <p className="max-w-3xl text-sm leading-6 text-muted-foreground">Follow the tiny transformer’s computed logits into a greedy choice or a seeded temperature/top-k sample. Each step shows the input context, token IDs, full output distribution, and selected token.</p>
        </header>

        <aside className="rounded-xl border border-amber-700/30 bg-amber-500/10 p-4 text-sm leading-6" aria-label="Model limitation">
          This hand-authored fixed-weight model is not trained or pretrained and is not a capable language model. The output demonstrates sampling mechanics only. There are no model downloads, provider calls, quality scores, or hidden reasoning traces.
        </aside>

        <div className="grid gap-5 lg:grid-cols-[minmax(17rem,0.72fr)_minmax(0,1.28fr)]">
          <form onSubmit={run} className="space-y-5 rounded-xl border border-border bg-card p-5 md:p-6">
            <div className="space-y-2">
              <label htmlFor="sampling-prompt" className="block text-sm font-medium">Prompt</label>
              <textarea id="sampling-prompt" value={prompt} onChange={(event) => setPrompt(event.target.value)} maxLength={120} rows={3} className="w-full resize-y rounded-md border border-border bg-background px-3 py-2 text-sm" aria-describedby="prompt-hint" />
              <p id="prompt-hint" className="text-xs text-muted-foreground">120 characters maximum; the fixed vocabulary maps unknown words to [UNK]. Generation is limited by the model’s eight-position context.</p>
            </div>

            <fieldset className="space-y-2">
              <legend className="text-sm font-medium">Selection rule</legend>
              <label className="flex items-start gap-2 rounded-md border border-border p-3 text-sm">
                <input type="radio" name="sampling-mode" value="greedy" checked={mode === "greedy"} onChange={() => setMode("greedy")} className="mt-1" />
                <span><strong>Greedy</strong><span className="block text-xs text-muted-foreground">Choose the token with the largest model probability; ties use vocabulary order.</span></span>
              </label>
              <label className="flex items-start gap-2 rounded-md border border-border p-3 text-sm">
                <input type="radio" name="sampling-mode" value="sample" checked={mode === "sample"} onChange={() => setMode("sample")} className="mt-1" />
                <span><strong>Seeded sample</strong><span className="block text-xs text-muted-foreground">Renormalize top-k logits after dividing by temperature, then sample from the seeded PRNG.</span></span>
              </label>
            </fieldset>

            {mode === "sample" && <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <label htmlFor="sampling-temperature" className="block text-sm font-medium">Temperature</label>
                <input id="sampling-temperature" type="number" min="0.1" max="2" step="0.1" value={temperature} onChange={(event) => setTemperature(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
                <p className="text-xs text-muted-foreground">0.1–2.0</p>
              </div>
              <div className="space-y-1.5">
                <label htmlFor="sampling-topk" className="block text-sm font-medium">Top-k</label>
                <input id="sampling-topk" type="number" min="1" max="6" step="1" value={topK} onChange={(event) => setTopK(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
                <p className="text-xs text-muted-foreground">1–6 vocabulary tokens</p>
              </div>
              <div className="col-span-2 space-y-1.5">
                <label htmlFor="sampling-seed" className="block text-sm font-medium">Seed</label>
                <input id="sampling-seed" type="number" min="0" max="2147483647" step="1" value={seed} onChange={(event) => setSeed(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
                <p className="text-xs text-muted-foreground">Same prompt, settings, and seed replay the same choices.</p>
              </div>
            </div>}

            <div className="space-y-1.5">
              <label htmlFor="sampling-budget" className="block text-sm font-medium">Requested new tokens</label>
              <input id="sampling-budget" type="number" min="1" max={MAX_NEW_TOKENS} step="1" value={maxNewTokens} onChange={(event) => setMaxNewTokens(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
              <p className="text-xs text-muted-foreground">1–{MAX_NEW_TOKENS}, or fewer if the context fills first.</p>
            </div>

            {error && <p role="alert" className="rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm">{error}</p>}
            <button type="submit" className="w-full rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground">Run local decoding</button>
            <p className="text-xs leading-5 text-muted-foreground">Sampling equations: greedy argmax(p); temperature uses softmax(logit / T); top-k masks all but the k largest logits and renormalizes. The code computes each distribution from the fixed model’s actual logits.</p>
          </form>

          <section className="space-y-4" aria-labelledby="sampling-output-heading">
            <div className="rounded-xl border border-border bg-card p-5 md:p-6">
              <h2 id="sampling-output-heading" className="text-lg font-semibold">Decoded output</h2>
              {result ? <>
                <p className="mt-3 rounded-lg bg-muted/40 p-4 font-mono text-base leading-7" aria-live="polite">{result.prompt}{result.generatedText && !result.generatedText.startsWith(".") ? " " : ""}<span className="text-primary">{result.generatedText || "(no token generated)"}</span></p>
                <dl className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
                  <div><dt className="text-xs text-muted-foreground">Mode</dt><dd className="mt-1 font-medium">{result.mode}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Tokens</dt><dd className="mt-1 font-medium">{result.generatedTokens}/{result.requestedTokens}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Seed</dt><dd className="mt-1 font-medium">{result.seed}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Stop</dt><dd className="mt-1 font-medium">{result.stopReason}</dd></div>
                </dl>
                {result.truncatedByContext && <p role="status" className="mt-3 rounded-md border border-amber-700/30 bg-amber-500/10 p-3 text-sm">The prompt and generated tokens reached the fixed context limit. The requested token budget was capped explicitly.</p>}
              </> : <p className="mt-3 rounded-lg border border-dashed border-border p-4 text-sm text-muted-foreground">Run decoding to see each exact choice and the distribution that produced it.</p>}
            </div>

            {result && <div className="space-y-3">
              <h3 className="text-base font-semibold">Observed decoding steps</h3>
              {result.steps.map((step) => <article key={step.step} className="overflow-hidden rounded-xl border border-border bg-card">
                <header className="flex flex-wrap items-baseline justify-between gap-2 border-b border-border bg-muted/30 px-4 py-3">
                  <h4 className="font-medium">Step {step.step}: selected “{step.selectedToken}”</h4>
                  <p className="text-xs text-muted-foreground">P = {step.selectedProbability.toFixed(5)} · token ID {step.selectedTokenId}</p>
                </header>
                <div className="space-y-3 p-4">
                  <div>
                    <h5 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Input context and IDs</h5>
                    <p className="mt-1 break-words font-mono text-sm">{step.context || "(empty)"}</p>
                    <p className="mt-1 text-xs text-muted-foreground">{step.contextTokens.map((token) => `${token.text}:${token.id}`).join(" · ")}</p>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[24rem] border-collapse text-left text-xs">
                      <caption className="mb-2 text-left font-semibold">Exact output scores used for this choice</caption>
                      <thead><tr className="border-y border-border text-muted-foreground"><th scope="col" className="px-2 py-2">Token</th><th scope="col" className="px-2 py-2">Logit</th><th scope="col" className="px-2 py-2">Choice probability</th><th scope="col" className="px-2 py-2">Selected</th></tr></thead>
                      <tbody>{result.vocabulary.map((token, index) => <tr key={token} className={`border-b border-border ${index === step.selectedTokenId ? "bg-primary/10 font-semibold" : ""}`}>
                        <th scope="row" className="px-2 py-2 font-mono">{token}</th>
                        <td className="px-2 py-2 font-mono">{step.logits[index].toFixed(6)}</td>
                        <td className="px-2 py-2 font-mono">{step.probabilities[index].toFixed(6)}</td>
                        <td className="px-2 py-2">{index === step.selectedTokenId ? "Yes" : "—"}</td>
                      </tr>)}</tbody>
                    </table>
                  </div>
                </div>
              </article>)}
            </div>}
          </section>
        </div>

        <footer className="border-t border-border pt-4 text-xs leading-5 text-muted-foreground">
          <p>{result?.provenance ?? "Confluence Tiny Transformer teaching fixture v1; fixed hand-authored weights, not trained or pretrained."}</p>
          <p className="mt-1">There is no EOS token in this tiny vocabulary; runs stop at the requested-token or context limit.</p>
        </footer>
      </div>
    </main>
  );
}
