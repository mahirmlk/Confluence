"use client";

import { useMemo, useState } from "react";
import { MAX_PROMPT_CHARS, MODEL_PROVENANCE, outputVocabulary, runTinyTransformer, runTinyTransformerWithMlpInputWeights, getTinyTransformerMlpInputWeights, type TinyTransformerResult } from "@/lib/transformer/tiny-transformer";
import { compareProbabilities, computeLoraUpdate, createDefaultLoraFactors } from "@/lib/transformer/lora-adapter";
import type { LoraFactors } from "@/lib/transformer/lora-adapter";

const DEFAULT_PROMPT = "the cat sat";
const format = (value: number) => value.toFixed(3);

function VectorTable({ label, values, names }: { label: string; values: number[][]; names: string[] }) {
  return <div className="overflow-x-auto rounded-lg border border-slate-200">
    <table className="min-w-full text-left text-xs">
      <caption className="px-3 py-2 text-left font-semibold text-slate-700">{label}</caption>
      <thead><tr><th scope="col" className="px-3 py-2">Token</th>{values[0]?.map((_, index) => <th scope="col" key={index} className="px-3 py-2">d{index}</th>)}</tr></thead>
      <tbody>{values.map((row, index) => <tr key={index} className="border-t border-slate-100"><th scope="row" className="px-3 py-2 font-medium">{names[index]}</th>{row.map((value, dimension) => <td key={dimension} className="px-3 py-2 font-mono tabular-nums">{format(value)}</td>)}</tr>)}</tbody>
    </table>
  </div>;
}

function LoraAdapterInspector({ prompt }: { prompt: string }) {
  const [rank, setRank] = useState(1);
  const [alpha, setAlpha] = useState(1);
  const [factors, setFactors] = useState<LoraFactors>(() => createDefaultLoraFactors(1));
  const [prediction, setPrediction] = useState<"same" | "changed" | null>(null);
  const [checkedPrediction, setCheckedPrediction] = useState(false);
  const baseWeights = useMemo(() => getTinyTransformerMlpInputWeights(), []);
  const update = useMemo(() => computeLoraUpdate(baseWeights, { ...factors, alpha }), [baseWeights, factors, alpha]);
  const baseline = useMemo(() => runTinyTransformer(prompt), [prompt]);
  const adapted = useMemo(() => runTinyTransformerWithMlpInputWeights(prompt, update.effectiveWeights), [prompt, update.effectiveWeights]);
  const names = outputVocabulary();
  const probabilityComparison = compareProbabilities(baseline.probabilities, adapted.probabilities);
  const reset = () => {
    setRank(1);
    setAlpha(1);
    setFactors(createDefaultLoraFactors(1));
    setPrediction(null);
    setCheckedPrediction(false);
  };
  const startZeroScaleChallenge = () => {
    setRank(1);
    setAlpha(0);
    setFactors(createDefaultLoraFactors(1));
    setPrediction(null);
    setCheckedPrediction(false);
  };
  const updateFactor = (factor: "A" | "B", row: number, column: number, value: number) => {
    setFactors((current) => ({
      ...current,
      [factor]: current[factor].map((values, rowIndex) => values.map((item, columnIndex) =>
        rowIndex === row && columnIndex === column ? value : item,
      )),
    }));
  };
  const changeRank = (nextRank: number) => {
    setRank(nextRank);
    setAlpha(nextRank);
    setFactors(createDefaultLoraFactors(nextRank));
  };
  return <section aria-labelledby="lora-heading" className="space-y-4 rounded-2xl border border-emerald-200 bg-emerald-50/70 p-5">
    <div>
      <p className="text-xs font-semibold uppercase tracking-[0.16em] text-emerald-800">LLM-05 · post-training mechanics</p>
      <h2 id="lora-heading" className="mt-1 text-xl font-semibold">Low-rank adapter on the actual MLP projection</h2>
      <p className="mt-2 max-w-4xl text-sm leading-6 text-slate-700">The frozen fixture matrix W₁ is combined with ΔW = (α / r)AB, where A is 4×r and B is r×4. Change factors and rerun the same forward pass to see the measured logits. This is an interactive mechanics lesson over hand-authored, untrained weights; it does not fine-tune a language model or measure model quality.</p>
    </div>
    <div className="flex flex-wrap items-center gap-2">
      <button type="button" onClick={reset} className="rounded-md border border-emerald-700 px-3 py-2 text-sm font-medium text-emerald-950 hover:bg-emerald-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800">Reset adapter</button>
      <button type="button" onClick={startZeroScaleChallenge} className="rounded-md border border-emerald-700 px-3 py-2 text-sm font-medium text-emerald-950 hover:bg-emerald-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800">Try zero-scale challenge</button>
    </div>
    <div className="grid gap-4 md:grid-cols-3">
      <label className="text-sm font-medium">Adapter rank r
        <select value={rank} onChange={(event) => changeRank(Number(event.target.value))} className="mt-1 block w-full rounded-md border border-emerald-300 bg-white px-3 py-2"><option value={1}>1</option><option value={2}>2</option><option value={3}>3</option><option value={4}>4</option></select>
      </label>
      <label className="text-sm font-medium">Scale α · {alpha.toFixed(1)}
        <input aria-label="LoRA alpha" type="range" min="0" max="8" step="0.1" value={alpha} onChange={(event) => setAlpha(Number(event.target.value))} className="mt-3 block w-full" />
      </label>
      <div className="rounded-lg border border-emerald-200 bg-white px-3 py-2 text-sm"><p>Frozen W₁ parameters: <strong>{update.baseParameterCount}</strong></p><p>Trainable A/B values: <strong>{update.trainableParameterCount}</strong> ({(update.trainableFraction * 100).toFixed(0)}% of this tiny matrix)</p><p>Applied scale α/r: <strong>{update.scaling.toFixed(3)}</strong></p></div>
    </div>
    <div className="grid gap-4 lg:grid-cols-2">
      <fieldset className="rounded-xl border border-emerald-200 bg-white p-3">
        <legend className="px-1 text-sm font-semibold">A · 4×{rank} trainable factors</legend>
        <div className="grid grid-cols-4 gap-2">{factors.A.flatMap((row, rowIndex) => row.map((value, columnIndex) => <label key={`${rowIndex}-${columnIndex}`} className="text-[11px] text-slate-600">A{rowIndex + 1},{columnIndex + 1}
          <input aria-label={`A ${rowIndex + 1},${columnIndex + 1}`} type="number" min="-4" max="4" step="0.1" value={value} onChange={(event) => updateFactor("A", rowIndex, columnIndex, Math.max(-4, Math.min(4, Number(event.target.value))))} className="mt-1 w-full rounded border border-slate-300 px-2 py-1 font-mono text-slate-900" />
        </label>))}</div>
      </fieldset>
      <fieldset className="rounded-xl border border-emerald-200 bg-white p-3">
        <legend className="px-1 text-sm font-semibold">B · {rank}×4 trainable factors</legend>
        <div className="grid grid-cols-4 gap-2">{factors.B.flatMap((row, rowIndex) => row.map((value, columnIndex) => <label key={`${rowIndex}-${columnIndex}`} className="text-[11px] text-slate-600">B{rowIndex + 1},{columnIndex + 1}
          <input aria-label={`B ${rowIndex + 1},${columnIndex + 1}`} type="number" min="-4" max="4" step="0.1" value={value} onChange={(event) => updateFactor("B", rowIndex, columnIndex, Math.max(-4, Math.min(4, Number(event.target.value))))} className="mt-1 w-full rounded border border-slate-300 px-2 py-1 font-mono text-slate-900" />
        </label>))}</div>
      </fieldset>
    </div>
    <div className="grid gap-4 xl:grid-cols-3">
      <VectorTable label="Frozen base W₁" values={update.baseWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
      <VectorTable label={`Low-rank update ΔW · rank ${update.rank}`} values={update.deltaWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
      <VectorTable label="Effective W₁ = W₁ + ΔW" values={update.effectiveWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
    </div>
    <div className="overflow-x-auto rounded-xl border border-emerald-200 bg-white p-4">
      <table className="w-full min-w-[28rem] text-left text-xs"><caption className="mb-2 text-left font-semibold">Same prompt · {baseline.prompt} · actual next-token output distribution</caption><thead><tr><th scope="col" className="p-2">Token</th><th scope="col" className="p-2">Base probability</th><th scope="col" className="p-2">With adapter</th><th scope="col" className="p-2">Difference</th></tr></thead><tbody>{names.map((token, index) => {
        const before = baseline.probabilities[index];
        const after = adapted.probabilities[index];
        return <tr key={token} className="border-t border-emerald-100"><th scope="row" className="p-2 font-medium">{token}</th><td className="p-2 font-mono">{(before * 100).toFixed(2)}%</td><td className="p-2 font-mono">{(after * 100).toFixed(2)}%</td><td className="p-2 font-mono">{((after - before) * 100).toFixed(2)} pp</td></tr>;
      })}</tbody></table>
      <p className="mt-3 text-xs text-slate-600">Both distributions are recomputed locally with identical prompt, tokenization, attention and remaining fixture weights. This is a forward-pass comparison only; the A/B values are user-edited, not optimizer-trained, and no held-out quality or generalization claim is made.</p>
    </div>
    <div className="rounded-xl border border-emerald-200 bg-white p-4" aria-labelledby="lora-challenge-heading">
      <h3 id="lora-challenge-heading" className="font-semibold">Prediction check · zero scaling</h3>
      <p className="mt-1 text-sm leading-6 text-slate-700">Use the challenge preset (α = 0). Before checking, predict whether the adapter’s next-token probabilities match the frozen base. The answer is graded from the two computed distributions above.</p>
      <div className="mt-3 flex flex-wrap gap-2">
        <button type="button" aria-pressed={prediction === "same"} onClick={() => { setPrediction("same"); setCheckedPrediction(false); }} className={`rounded-md border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800 ${prediction === "same" ? "border-emerald-800 bg-emerald-800 text-white" : "border-emerald-300 text-emerald-950 hover:bg-emerald-50"}`}>They should match</button>
        <button type="button" aria-pressed={prediction === "changed"} onClick={() => { setPrediction("changed"); setCheckedPrediction(false); }} className={`rounded-md border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800 ${prediction === "changed" ? "border-emerald-800 bg-emerald-800 text-white" : "border-emerald-300 text-emerald-950 hover:bg-emerald-50"}`}>They should differ</button>
        <button type="button" disabled={prediction === null} onClick={() => setCheckedPrediction(true)} className="rounded-md bg-emerald-800 px-3 py-2 text-sm font-semibold text-white hover:bg-emerald-900 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800">Check prediction</button>
      </div>
      {checkedPrediction && <p role="status" className="mt-3 text-sm leading-6 text-slate-700">
        {alpha === 0 ? (
          <>{prediction === (probabilityComparison.same ? "same" : "changed") ? "Correct." : "Not quite."} With α = 0, ΔW = 0 regardless of A and B. The computed maximum probability difference is {probabilityComparison.maxAbsDifference.toExponential(2)} ({probabilityComparison.same ? "within the 1e-12 equality tolerance" : "outside the equality tolerance"}).</>
        ) : (
          <>The current α is {alpha.toFixed(1)}, so this is not the zero-scale case. Set α to 0 with the challenge preset, then compare again. The current computed maximum probability difference is {probabilityComparison.maxAbsDifference.toExponential(2)}.</>
        )}
      </p>}
    </div>
  </section>;
}

export function TransformerMicroscope() {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [result, setResult] = useState<TinyTransformerResult>(() => runTinyTransformer(DEFAULT_PROMPT));
  const [error, setError] = useState("");
  const [head, setHead] = useState(0);
  const [queryIndex, setQueryIndex] = useState(result.tokens.length - 1);
  const names = useMemo(() => result.tokens.map((token, index) => `${token.text} · ${token.id}${index === 0 ? " (position 0)" : ` (position ${index})`}`), [result.tokens]);

  function run() {
    setError("");
    try {
      const next = runTinyTransformer(prompt);
      setResult(next);
      setHead(0);
      setQueryIndex(next.tokens.length - 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not run the teaching model.");
    }
  }

  const attention = result.heads[head];

  return <main className="min-h-screen bg-[#f7f8fa] px-4 py-8 text-slate-900 sm:px-8">
    <div className="mx-auto max-w-6xl space-y-6">
      <header className="space-y-3">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-indigo-700">LLM-02 · Forward pass microscope</p>
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Follow each token through attention</h1>
        <p className="max-w-3xl text-slate-600">This lab computes one small causal transformer block from explicit fixed matrices. Every table below comes from that forward pass; it is a teaching fixture, not an inspection of a pretrained model.</p>
      </header>

      <section className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <label htmlFor="prompt" className="mb-2 block text-sm font-semibold">Prompt tokens</label>
          <div className="flex flex-col gap-3 sm:flex-row">
            <input id="prompt" value={prompt} maxLength={MAX_PROMPT_CHARS} onChange={(event) => setPrompt(event.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-200" aria-describedby="prompt-hint" />
            <button type="button" onClick={run} className="rounded-lg bg-indigo-700 px-5 py-2 text-sm font-semibold text-white hover:bg-indigo-800">Run forward pass</button>
          </div>
          <p id="prompt-hint" className="mt-2 text-xs text-slate-500">Tiny vocabulary: the, cat, sat, on, mat, period. Unknown words map to [UNK]. Up to 7 text tokens; token IDs and source offsets are shown below.</p>
          {error && <p role="alert" className="mt-3 rounded-lg bg-rose-50 p-3 text-sm text-rose-800">{error}</p>}
          <div className="mt-4 flex flex-wrap gap-2" aria-label="Tokenized input">
            {result.tokens.map((token, index) => <span key={`${token.start}-${index}`} className="rounded-md bg-indigo-50 px-2 py-1 font-mono text-xs text-indigo-900">{token.text} <span className="text-indigo-600">id {token.id}</span>{index > 0 && <span className="text-slate-500"> [{token.start}:{token.end}]</span>}</span>)}
          </div>
        </div>
        <aside className="rounded-2xl border border-indigo-100 bg-indigo-50 p-5 text-sm">
          <h2 className="font-semibold">Model and limits</h2>
          <dl className="mt-3 space-y-2 text-slate-700"><div><dt className="inline font-medium">Shape:</dt> <dd className="inline">d=4, 2 heads, 1 block</dd></div><div><dt className="inline font-medium">Context:</dt> <dd className="inline">≤8 positions, including BOS</dd></div><div><dt className="inline font-medium">Compute:</dt> <dd className="inline">local JavaScript, no network</dd></div></dl>
          <p className="mt-3 border-t border-indigo-200 pt-3 text-xs leading-relaxed">{MODEL_PROVENANCE}</p>
        </aside>
      </section>

      <section aria-labelledby="represent-heading" className="space-y-3">
        <div><h2 id="represent-heading" className="text-xl font-semibold">1. Token + position representation</h2><p className="text-sm text-slate-600">For position p and dimension i: even i uses sin(p / 10000^(i/d)); odd i uses cos(p / 10000^((i−1)/d)). Add this vector to the fixture’s token embedding.</p></div>
        <VectorTable label="Input representation X = token embedding + sinusoidal position" values={result.input} names={names} />
      </section>

      <section aria-labelledby="qkv-heading" className="space-y-3">
        <div><h2 id="qkv-heading" className="text-xl font-semibold">2. Project queries, keys, and values</h2><p className="text-sm text-slate-600">Q=XWq, K=XWk, V=XWv. The four dimensions split into two 2D heads. These are actual products of the fixed matrices in the fixture.</p></div>
        <div className="grid gap-3 xl:grid-cols-3"><VectorTable label="Q · query vectors" values={result.queries} names={names} /><VectorTable label="K · key vectors" values={result.keys} names={names} /><VectorTable label="V · value vectors" values={result.values} names={names} /></div>
      </section>

      <section aria-labelledby="attention-heading" className="space-y-3">
        <div><h2 id="attention-heading" className="text-xl font-semibold">3. Causal attention</h2><p className="text-sm text-slate-600">Score(q,k)=q·k/√2. Future positions are masked before softmax, so those cells cannot receive probability. Each row is a distribution over allowed keys.</p></div>
        <div className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-200 bg-white p-4">
          <label className="text-sm">Head<select value={head} onChange={(event) => setHead(Number(event.target.value))} className="mt-1 block rounded-md border border-slate-300 px-3 py-2"><option value={0}>Head 0</option><option value={1}>Head 1</option></select></label>
          <label className="text-sm">Query row<select value={queryIndex} onChange={(event) => setQueryIndex(Number(event.target.value))} className="mt-1 block rounded-md border border-slate-300 px-3 py-2">{result.tokens.map((token, index) => <option key={index} value={index}>{index}: {token.text}</option>)}</select></label>
          <p className="text-xs text-slate-500">Attention weights are computations, not explanations of why a model answered.</p>
        </div>
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-4">
          <table className="w-full min-w-[30rem] text-center text-xs"><caption className="mb-3 text-left font-semibold">Head {head} · scores and softmax weights</caption><thead><tr><th scope="col" className="p-2">Query ↓ / Key →</th>{result.tokens.map((token, index) => <th scope="col" key={index} className="p-2">{index}: {token.text}</th>)}</tr></thead>
            <tbody>{attention.scores.map((row, rowIndex) => <tr key={rowIndex} className={rowIndex === queryIndex ? "bg-indigo-50" : "border-t border-slate-100"}><th scope="row" className="p-2">{rowIndex}: {result.tokens[rowIndex].text}</th>{row.map((score, colIndex) => {
              const weight = attention.weights[rowIndex][colIndex];
              return <td key={colIndex} aria-label={score === null ? `query ${rowIndex}, key ${colIndex}: masked future token` : `query ${rowIndex}, key ${colIndex}: score ${format(score)}, weight ${format(weight)}`} className={`p-2 font-mono ${score === null ? "text-slate-400" : "text-slate-900"}`} style={score === null ? undefined : { backgroundColor: `rgba(79, 70, 229, ${Math.min(0.76, weight * 0.76)})` }}>{score === null ? "masked" : `${format(score)} / ${format(weight)}`}</td>;
            })}</tr>)}</tbody></table>
        </div>
        <VectorTable label={`Head ${head} weighted V values · Σ attention(query,key) × V(key)`} values={attention.weightedValues} names={names} />
        <VectorTable label="Concatenate both heads" values={result.concatenatedValues} names={names} />
        <VectorTable label="Attention output projection · concat × Wₒ" values={result.attentionOutput} names={names} />
      </section>

      <section aria-labelledby="block-heading" className="space-y-3">
        <div><h2 id="block-heading" className="text-xl font-semibold">4. Residuals, normalization, and MLP</h2><p className="text-sm text-slate-600">Post-attention residual + layer normalization, then a 4→4 ReLU MLP, residual + layer normalization. LayerNorm uses population variance and ε=10⁻⁵.</p></div>
        <div className="grid gap-3 xl:grid-cols-3"><VectorTable label="After attention residual + LayerNorm" values={result.afterAttention} names={names} /><VectorTable label="MLP pre-activation · XW₁" values={result.mlpPreActivation} names={names} /><VectorTable label="MLP ReLU output" values={result.mlpActivation} names={names} /></div>
        <VectorTable label="Block output · residual + LayerNorm" values={result.output} names={names} />
      </section>

      <section aria-labelledby="logits-heading" className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5">
        <div><h2 id="logits-heading" className="text-xl font-semibold">5. Next-token distribution</h2><p className="text-sm text-slate-600">Project the final position through the fixture’s unembedding matrix and apply softmax. This is one computed distribution; this slice does not implement token sampling or a pretrained language model.</p></div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{outputVocabulary().map((token, index) => <div key={token} className="rounded-lg border border-slate-200 p-3"><div className="flex justify-between font-mono text-sm"><span>{token}</span><span>{format(result.probabilities[index] * 100)}%</span></div><div className="mt-2 h-2 rounded bg-slate-100"><div className="h-2 rounded bg-indigo-600" style={{ width: `${result.probabilities[index] * 100}%` }} /></div><p className="mt-1 text-xs text-slate-500">logit {format(result.logits[index])}</p></div>)}</div>
        <p className="text-xs text-slate-500">Probability sum: {format(result.probabilities.reduce((sum, value) => sum + value, 0))}. All outputs are recomputed locally from the fixed fixture.</p>
      </section>
      <LoraAdapterInspector prompt={result.prompt} />
    </div>
  </main>;
}
