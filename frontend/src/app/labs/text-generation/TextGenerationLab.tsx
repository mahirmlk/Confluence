"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { createSamplingArtifact, SAMPLING_PROVENANCE } from "@confluence/llm-core/sampling";
import type { SamplingMode, SamplingOptions, SamplingResult } from "@confluence/llm-core/sampling";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";

const MAX_NEW_TOKENS = 6;

function isUnitDistribution(value: unknown): value is number[] {
  return Array.isArray(value) && value.length === 6
    && value.every((item) => typeof item === "number" && Number.isFinite(item) && item >= 0 && item <= 1)
    && Math.abs(value.reduce((sum, item) => sum + item, 0) - 1) <= 1e-6;
}

function validateSamplingResult(value: unknown, prompt: string, options: SamplingOptions): SamplingResult {
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error("The sampling worker returned an invalid result object.");
  const result = value as SamplingResult;
  if (result.prompt !== prompt.trim() || result.mode !== options.mode || result.seed !== options.seed
    || result.requestedTokens !== options.maxNewTokens || !Number.isInteger(result.generatedTokens)
    || result.generatedTokens < 0 || result.generatedTokens > options.maxNewTokens
    || !Array.isArray(result.steps) || result.steps.length !== result.generatedTokens
    || !Array.isArray(result.vocabulary) || result.vocabulary.length !== 6
    || result.vocabulary.some((token) => typeof token !== "string" || token.length > 32)
    || typeof result.generatedText !== "string" || result.generatedText.length > 256
    || typeof result.finalContext !== "string" || result.finalContext.length > 256
    || result.provenance !== SAMPLING_PROVENANCE
    || typeof result.truncatedByContext !== "boolean"
    || result.stopReason !== (result.truncatedByContext ? "context-limit" : "requested-token-limit")
    || result.truncatedByContext !== (result.generatedTokens < options.maxNewTokens)
    || result.temperature !== (options.mode === "sample" ? options.temperature : null)
    || result.topK !== (options.mode === "sample" ? options.topK ?? null : null)
    || result.topP !== (options.mode === "sample" ? options.topP ?? 1 : null)
    || result.repetitionPenalty !== (options.mode === "sample" ? options.repetitionPenalty ?? 1 : null)) {
    throw new Error("The sampling worker output does not match the submitted prompt and decoding configuration.");
  }
  for (const [index, step] of result.steps.entries()) {
    if (step.step !== index + 1 || typeof step.context !== "string" || step.context.length > 256
      || !Array.isArray(step.contextTokens) || step.contextTokens.length > 8
      || step.contextTokens.some((token) => !Number.isInteger(token.id) || token.id < 0 || token.id >= 6 || typeof token.text !== "string")
      || !Array.isArray(step.logits) || step.logits.length !== 6 || step.logits.some((item) => !Number.isFinite(item))
      || !isUnitDistribution(step.modelProbabilities) || !isUnitDistribution(step.distributionBeforeFiltering)
      || !isUnitDistribution(step.probabilities) || !Array.isArray(step.candidates) || step.candidates.length !== 6
      || step.candidates.some((candidate, tokenId) => candidate.tokenId !== tokenId || typeof candidate.retained !== "boolean"
        || !Number.isFinite(candidate.probabilityAfterTopK) || candidate.probabilityAfterTopK < 0 || candidate.probabilityAfterTopK > 1
        || !Number.isFinite(candidate.probabilityAfterFiltering) || candidate.probabilityAfterFiltering < 0 || candidate.probabilityAfterFiltering > 1)
      || !Number.isInteger(step.selectedTokenId) || step.selectedTokenId < 0 || step.selectedTokenId >= 6
      || step.selectedToken !== result.vocabulary[step.selectedTokenId]
      || !Number.isFinite(step.selectedProbability) || Math.abs(step.selectedProbability - step.probabilities[step.selectedTokenId]) > 1e-8) {
      throw new Error("The sampling worker returned an invalid token-distribution step.");
    }
  }
  return result;
}

export function TextGenerationLab() {
  const [prompt, setPrompt] = useState("the cat");
  const [mode, setMode] = useState<SamplingMode>("greedy");
  const [seed, setSeed] = useState(42);
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState<number | null>(3);
  const [topP, setTopP] = useState(0.9);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1);
  const [maxNewTokens, setMaxNewTokens] = useState(4);
  const [result, setResult] = useState<SamplingResult | null>(null);
  const [error, setError] = useState("");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [running, setRunning] = useState(false);
  const [runStatus, setRunStatus] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [runMeta, setRunMeta] = useState<{
    runId: string;
    completedAt: string;
    provenance: Record<string, unknown>;
    snapshot: { prompt: string; options: SamplingOptions };
  } | null>(null);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const activeRunRef = useRef<string | null>(null);
  const generationRef = useRef(0);
  const currentOptions: SamplingOptions = { mode, seed, temperature, topK, topP, repetitionPenalty, maxNewTokens };
  const currentSnapshot = { prompt, options: currentOptions };
  const resultMatchesCurrentControls = result !== null && runMeta !== null
    && JSON.stringify(runMeta.snapshot) === JSON.stringify(currentSnapshot);

  function coordinator() {
    return coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
      "text-generation": () => new Worker(new URL("./sampling.worker.ts", import.meta.url), { type: "module", name: "confluence-token-sampling" }),
    }));
  }

  function cancelRun() {
    generationRef.current++;
    const runId = activeRunRef.current;
    activeRunRef.current = null;
    if (runId) void coordinatorRef.current?.cancel(runId);
    setRunning(false);
    setRunStatus("The local sampling run was canceled.");
  }

  useEffect(() => () => {
    generationRef.current++;
    if (activeRunRef.current) void coordinatorRef.current?.cancel(activeRunRef.current);
  }, []);

  const run = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (activeRunRef.current) cancelRun();
    const generation = ++generationRef.current;
    const snapshot = { prompt, options: { ...currentOptions } };
    const options = snapshot.options;
    setError("");
    setRunning(true);
    setRunStatus("Starting the fixed-weight local sampling worker…");
    setComputeEstimate(null);
    const task = coordinator().start<unknown>("text-generation", { prompt, options }, (workerEvent: ExperimentEvent) => {
      if (generation !== generationRef.current) return;
      if (workerEvent.type === "queued") setRunStatus(workerEvent.message);
      if (workerEvent.type === "started") setRunStatus("The existing tiny-transformer forward pass and seeded decoding are running in a dedicated local worker.");
    }, (estimate) => {
      if (generation === generationRef.current) setComputeEstimate(estimate);
    });
    activeRunRef.current = task.runId;
    try {
      const output = await task.promise;
      if (generation !== generationRef.current) return;
      const verified = validateSamplingResult(output.result, prompt, options);
      setResult(verified);
      setRunMeta({ runId: task.runId, completedAt: output.completedAt, provenance: output.provenance, snapshot });
      setElapsedMs(output.provenance.worker_elapsed_ms ?? null);
      setRunStatus("The worker completed the requested decoding steps. No network or model provider was used.");
    } catch (runError) {
      if (generation === generationRef.current && !(runError instanceof DOMException && runError.name === "AbortError")) {
        setError(runError instanceof Error ? runError.message : "Sampling could not run.");
        setRunStatus("");
      }
    } finally {
      if (generation === generationRef.current) {
        activeRunRef.current = null;
        setRunning(false);
      }
    }
  };

  const exportRun = () => {
    if (!result) return;
    const artifact = createSamplingArtifact(result);
    const url = URL.createObjectURL(new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `confluence-sampling-seed-${result.seed}.json`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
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
          <p className="max-w-3xl text-sm leading-6 text-muted-foreground">Follow the tiny transformer’s computed logits into a greedy choice or seeded sample. Adjust temperature, top-k, top-p and repetition penalty, then inspect the filtered and renormalized distribution used at every step.</p>
        </header>

        <aside className="rounded-xl border border-amber-700/30 bg-amber-500/10 p-4 text-sm leading-6" aria-label="Model limitation">
          This hand-authored fixed-weight model is not trained or pretrained and is not a capable language model. The output demonstrates sampling mechanics only. There are no model downloads, provider calls, quality scores, or hidden reasoning traces.
        </aside>

        <section aria-labelledby="sampling-context" className="rounded-xl border border-border bg-card p-5">
          <h2 id="sampling-context" className="text-base font-semibold">How a next-token choice is made</h2>
          <p className="mt-2 max-w-4xl text-sm leading-6 text-muted-foreground">The transformer computes one logit for each output token from the current context. A logit is an unnormalized score. Sampling transforms those scores into probabilities, optionally filters candidates, renormalizes the survivors, and draws one token. The chosen token joins the context before the next forward pass.</p>
          <ol className="mt-3 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
            <li className="rounded-lg bg-muted/40 p-3"><strong className="text-foreground">1 · Shape</strong><br />Temperature divides logits before softmax: lower values sharpen the distribution; higher values flatten it.</li>
            <li className="rounded-lg bg-muted/40 p-3"><strong className="text-foreground">2 · Filter</strong><br />Top-k keeps the highest scores. Top-p then keeps the shortest ranked prefix whose probability mass reaches its threshold.</li>
            <li className="rounded-lg bg-muted/40 p-3"><strong className="text-foreground">3 · Draw</strong><br />The retained probabilities are renormalized and sampled using the displayed seed. Repeated tokens can receive a sign-aware logit penalty.</li>
          </ol>
        </section>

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
                <span><strong>Seeded sample</strong><span className="block text-xs text-muted-foreground">Apply repetition penalty, temperature, top-k, then top-p; renormalize and sample with a seeded PRNG.</span></span>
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
                <select id="sampling-topk" value={topK === null ? "all" : topK} onChange={(event) => setTopK(event.target.value === "all" ? null : Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm">
                  <option value="all">All 6 tokens</option>{[1, 2, 3, 4, 5, 6].map((value) => <option key={value} value={value}>{value} token{value === 1 ? "" : "s"}</option>)}
                </select>
                <p className="text-xs text-muted-foreground">Filter by the k highest adjusted logits before top-p.</p>
              </div>
              <div className="space-y-1.5">
                <label htmlFor="sampling-topp" className="block text-sm font-medium">Top-p (nucleus)</label>
                <input id="sampling-topp" type="number" min="0.05" max="1" step="0.05" value={topP} onChange={(event) => setTopP(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
                <p className="text-xs text-muted-foreground">Keep the smallest ranked set reaching this cumulative probability.</p>
              </div>
              <div className="space-y-1.5">
                <label htmlFor="sampling-repetition" className="block text-sm font-medium">Repetition penalty</label>
                <input id="sampling-repetition" type="number" min="1" max="4" step="0.1" value={repetitionPenalty} onChange={(event) => setRepetitionPenalty(Number(event.target.value))} className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm" />
                <p className="text-xs text-muted-foreground">1 leaves logits unchanged; larger values reduce previously seen token scores.</p>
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
            <button type="submit" disabled={running} className="w-full rounded-md bg-primary px-4 py-2.5 text-sm font-medium text-primary-foreground disabled:opacity-50">{running ? "Sampling locally…" : "Run local decoding"}</button>
            {running && <button type="button" onClick={cancelRun} className="w-full rounded-md border border-border px-4 py-2 text-sm">Cancel local run</button>}
            {runStatus && <p role="status" className="text-xs text-muted-foreground">{runStatus}</p>}
            {computeEstimate && <ComputeEstimateNote estimate={computeEstimate} />}
            <p className="text-xs leading-5 text-muted-foreground">Sampling equations: temperature uses softmax(adjusted logit / T); top-k filters first, then top-p keeps the smallest cumulative-mass prefix (including the crossing token); the survivors are renormalized before the seeded draw. Greedy uses argmax of the model distribution.</p>
          </form>

          <section className="space-y-4" aria-labelledby="sampling-output-heading">
            <div className="rounded-xl border border-border bg-card p-5 md:p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 id="sampling-output-heading" className="text-lg font-semibold">Decoded output</h2>
                {result && <button type="button" onClick={exportRun} className="rounded-md border border-border px-3 py-2 text-xs font-medium text-foreground hover:bg-muted/40">Export JSON evidence</button>}
              </div>
              {result && !resultMatchesCurrentControls && <p role="status" className="mt-3 rounded-md border border-amber-700/30 bg-amber-500/10 p-3 text-sm">The displayed result belongs to earlier prompt or decoding settings. Rerun before saving it as the current experiment.</p>}
              {result ? <>
                <p className="mt-3 rounded-lg bg-muted/40 p-4 font-mono text-base leading-7" aria-live="polite">{result.prompt}{result.generatedText && !result.generatedText.startsWith(".") ? " " : ""}<span className="text-primary">{result.generatedText || "(no token generated)"}</span></p>
                <dl className="mt-4 grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
                  <div><dt className="text-xs text-muted-foreground">Mode</dt><dd className="mt-1 font-medium">{result.mode}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Tokens</dt><dd className="mt-1 font-medium">{result.generatedTokens}/{result.requestedTokens}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Seed</dt><dd className="mt-1 font-medium">{result.seed}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Stop</dt><dd className="mt-1 font-medium">{result.stopReason}</dd></div>
                  <div><dt className="text-xs text-muted-foreground">Worker time</dt><dd className="mt-1 font-medium">{elapsedMs === null ? "not reported" : `${elapsedMs} ms in worker`}</dd></div>
                </dl>
                {result.mode === "sample" && <p className="mt-3 text-xs text-muted-foreground">Temperature {result.temperature} · top-k {result.topK ?? "all"} · top-p {result.topP} · repetition penalty {result.repetitionPenalty}. The elapsed time is one local browser measurement, not a benchmark.</p>}
                <div className="mt-4" aria-label={`Context window: ${result.steps[0]?.contextTokens.length ?? 0} prompt tokens and ${result.generatedTokens} generated tokens out of 8 positions`}>
                  <div className="flex justify-between text-xs text-muted-foreground"><span>Context positions</span><span>{(result.steps[0]?.contextTokens.length ?? 0) + result.generatedTokens}/8 used</span></div>
                  <div className="mt-1 flex h-3 overflow-hidden rounded bg-muted" aria-hidden="true">
                    {Array.from({ length: 8 }, (_, index) => <span key={index} className={`flex-1 border-r border-background last:border-0 ${(index < (result.steps[0]?.contextTokens.length ?? 0)) ? "bg-sky-600" : index < ((result.steps[0]?.contextTokens.length ?? 0) + result.generatedTokens) ? "bg-primary" : ""}`} />)}
                  </div>
                  <p className="mt-1 text-xs text-muted-foreground">Blue = prompt plus [BOS]; accent = generated tokens; gray = available positions. Prompt tokens are real tokenizer outputs; the model has 8 total positions.</p>
                </div>
                {result.truncatedByContext && <p role="status" className="mt-3 rounded-md border border-amber-700/30 bg-amber-500/10 p-3 text-sm">The prompt and generated tokens reached the fixed context limit. The requested token budget was capped explicitly.</p>}
                {runMeta && resultMatchesCurrentControls && !running && <div className="mt-4 space-y-2">
                  <p className="text-xs leading-5 text-muted-foreground">Saving stores this prompt and its complete token-distribution trace in this browser’s local workspace. Nothing is uploaded.</p>
                  <SaveGuestLabArtifactButton title="Next-token sampling" buildEnvelope={() => createRunArtifactEnvelope({
                    run_id: runMeta.runId,
                    module_id: "text-generation",
                    execution_mode: "live-local",
                    created_at: runMeta.completedAt,
                    engine_id: "JavaScriptEngine",
                    provenance: runMeta.provenance,
                    config_field: "config",
                    payload: { config: { prompt: runMeta.snapshot.prompt, options: { ...runMeta.snapshot.options } }, result: result as unknown as Record<string, unknown> },
                  })} />
                </div>}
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
                      <caption className="mb-2 text-left font-semibold">Model and decoding evidence for this choice</caption>
                      <thead><tr className="border-y border-border text-muted-foreground"><th scope="col" className="px-2 py-2">Token</th><th scope="col" className="px-2 py-2">Model logit</th><th scope="col" className="px-2 py-2">Model p</th><th scope="col" className="px-2 py-2">Before filters</th><th scope="col" className="px-2 py-2">After filters</th><th scope="col" className="px-2 py-2">Candidate</th><th scope="col" className="px-2 py-2">Selected</th></tr></thead>
                      <tbody>{result.vocabulary.map((token, index) => <tr key={token} className={`border-b border-border ${index === step.selectedTokenId ? "bg-primary/10 font-semibold" : ""}`}>
                        <th scope="row" className="px-2 py-2 font-mono">{token}</th>
                        <td className="px-2 py-2 font-mono">{step.logits[index].toFixed(6)}</td>
                        <td className="px-2 py-2 font-mono">{step.modelProbabilities[index].toFixed(6)}</td>
                        <td className="px-2 py-2 font-mono">{step.distributionBeforeFiltering[index].toFixed(6)}</td>
                        <td className="px-2 py-2 font-mono">{step.probabilities[index].toFixed(6)}<span className="ml-2 inline-block h-2 rounded bg-primary align-middle" style={{ width: `${Math.max(step.probabilities[index] * 84, 1)}px` }} aria-hidden="true" /></td>
                        <td className="px-2 py-2">{step.candidates.find(({ tokenId }) => tokenId === index)?.retained ? "Kept" : "Filtered"}</td>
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
          <p className="mt-1">Sampling controls follow the documented Transformers generation concepts; this small fixture is an educational implementation, not a claim of byte-for-byte library parity. <a className="underline underline-offset-2" href="https://huggingface.co/docs/transformers/main_classes/text_generation" target="_blank" rel="noreferrer">Generation parameter reference</a>.</p>
        </footer>
      </div>
    </main>
  );
}
