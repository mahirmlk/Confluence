"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { MAX_PROMPT_CHARS, MODEL_PROVENANCE, outputVocabulary, type TinyTransformerResult } from "@confluence/transformer-core/tiny-transformer";
import { createDefaultLoraFactors, type LoraFactors, type LoraUpdate } from "@confluence/transformer-core/lora-adapter";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { TRANSFORMER_EXPERIMENT_CONTENT_VERSION } from "@confluence/transformer-core/experiment";
import { EmbeddingExplorerSection } from "./EmbeddingExplorerSection";
import { PretrainedEmbeddingSection } from "./PretrainedEmbeddingSection";
import { SftDpoSection } from "./SftDpoSection";

const DEFAULT_PROMPT = "the cat sat";
const POSITIONAL_TEX = "\\mathrm{PE}(p,i)=\\begin{cases}\\sin\\left(p/10000^{i/d}\\right) & i\\ \\mathrm{even}\\\\ \\cos\\left(p/10000^{(i-1)/d}\\right) & i\\ \\mathrm{odd}\\end{cases}";
const ATTENTION_TEX = "s_{ij}=\\dfrac{q_i\\cdot k_j}{\\sqrt{d_k}},\\qquad \\alpha_{ij}=\\dfrac{\\exp(s_{ij})}{\\sum_{k\\le i}\\exp(s_{ik})}";
const LORA_TEX = "\\Delta W=\\dfrac{\\alpha}{r}AB";
const format = (value: number) => value.toFixed(3);
type TransformerRequest = { prompt: string; factors: LoraFactors };
type TransformerWorkerResult = {
  base: TinyTransformerResult;
  adapted: TinyTransformerResult;
  update: LoraUpdate;
  comparison: { same: boolean; maxAbsDifference: number; tolerance: number };
};
type TransformerStatus = "idle" | "running" | "complete" | "error" | "canceled";

function VectorTable({ label, values, names }: { label: string; values: number[][]; names: string[] }) {
  return <div className="overflow-x-auto rounded-lg border border-slate-200">
    <table className="min-w-full text-left text-xs">
      <caption className="px-3 py-2 text-left font-semibold text-slate-700">{label}</caption>
      <thead><tr><th scope="col" className="px-3 py-2">Token</th>{values[0]?.map((_, index) => <th scope="col" key={index} className="px-3 py-2">d{index}</th>)}</tr></thead>
      <tbody>{values.map((row, index) => <tr key={index} className="border-t border-slate-100"><th scope="row" className="px-3 py-2 font-medium">{names[index]}</th>{row.map((value, dimension) => <td key={dimension} className="px-3 py-2 font-mono tabular-nums">{format(value)}</td>)}</tr>)}</tbody>
    </table>
  </div>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value) && Object.getPrototypeOf(value) === Object.prototype;
}

function hasKeys(value: Record<string, unknown>, keys: string[]): boolean {
  return Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function isDenseArray(value: unknown, length: number): value is unknown[] {
  return Array.isArray(value) && value.length === length && Object.getPrototypeOf(value) === Array.prototype
    && Object.keys(value).length === length && Object.keys(value).every((key, index) => key === String(index));
}

function finiteMatrix(value: unknown, rows: number, columns: number): value is number[][] {
  return isDenseArray(value, rows)
    && value.every((row) => isDenseArray(row, columns)
      && row.every((item) => typeof item === "number" && Number.isFinite(item) && Math.abs(item) <= 1_000_000));
}

function validateForwardPass(value: unknown, prompt: string): value is TinyTransformerResult {
  const normalizedPrompt = prompt.trim();
  const keys = ["prompt", "tokens", "input", "queries", "keys", "values", "heads", "concatenatedValues", "attentionOutput", "afterAttention", "mlpPreActivation", "mlpActivation", "mlpInputWeights", "output", "logits", "probabilities"];
  if (!isRecord(value) || !hasKeys(value, keys) || value.prompt !== normalizedPrompt || !Array.isArray(value.tokens)
    || value.tokens.length < 2 || value.tokens.length > 8) return false;
  if (!isDenseArray(value.tokens, value.tokens.length)) return false;
  const length = value.tokens.length;
  const tokenIds: Record<string, number> = { "[UNK]": 1, the: 2, cat: 3, sat: 4, on: 5, mat: 6, ".": 7 };
  const expectedTokens: Array<{ text: string; id: number; start: number; end: number }> = [{ text: "[BOS]", id: 0, start: 0, end: 0 }];
  for (const match of normalizedPrompt.matchAll(/\S+/gu)) {
    const sourceWord = match[0];
    const text = sourceWord.toLowerCase();
    const start = match.index ?? 0;
    const end = start + sourceWord.length;
    if (text.endsWith(".") && text.length > 1) {
      const base = text.slice(0, -1);
      const baseEnd = end - 1;
      expectedTokens.push({ text: base, id: tokenIds[base] ?? 1, start, end: baseEnd });
      expectedTokens.push({ text: ".", id: tokenIds["."], start: baseEnd, end });
    } else {
      expectedTokens.push({ text, id: tokenIds[text] ?? 1, start, end });
    }
  }
  if (expectedTokens.length !== length) return false;
  let previousEnd = 0;
  for (const [index, token] of value.tokens.entries()) {
    if (!isRecord(token) || !hasKeys(token, ["text", "id", "start", "end"]) || typeof token.text !== "string"
      || typeof token.id !== "number" || !Number.isInteger(token.id) || token.id < 0 || token.id > 7
      || typeof token.start !== "number" || typeof token.end !== "number" || !Number.isInteger(token.start) || !Number.isInteger(token.end)
      || token.start < 0 || token.end < token.start || token.end > normalizedPrompt.length) return false;
    const expected = expectedTokens[index];
    if (token.text !== expected.text || token.id !== expected.id || token.start !== expected.start || token.end !== expected.end) return false;
    if (index === 0) {
      if (token.text !== "[BOS]" || token.id !== 0 || token.start !== 0 || token.end !== 0) return false;
      continue;
    }
    const sourceText = normalizedPrompt.slice(token.start, token.end).toLowerCase();
    if (token.start < previousEnd || token.end <= token.start || sourceText !== token.text
      || (token.id !== (tokenIds[token.text] ?? 1))) return false;
    previousEnd = token.end;
  }
  const matrices = ["input", "queries", "keys", "values", "concatenatedValues", "attentionOutput", "afterAttention", "mlpPreActivation", "mlpActivation", "mlpInputWeights", "output"];
  for (const key of matrices) if (!finiteMatrix(value[key], length, 4)) return false;
  if (!isDenseArray(value.heads, 2) || !isDenseArray(value.logits, 6)
    || !value.logits.every((item) => typeof item === "number" && Number.isFinite(item))
    || !isDenseArray(value.probabilities, 6)
    || !value.probabilities.every((item) => typeof item === "number" && Number.isFinite(item) && item >= 0 && item <= 1)) return false;
  const probabilities = value.probabilities as number[];
  if (Math.abs(probabilities.reduce((sum, item) => sum + item, 0) - 1) > 1e-10) return false;
  for (const head of value.heads) {
    if (!isRecord(head) || !hasKeys(head, ["scores", "weights", "weightedValues"]) || !isDenseArray(head.scores, length)
      || !isDenseArray(head.weights, length) || !finiteMatrix(head.weightedValues, length, 2)) return false;
    const scoresByRow = head.scores as unknown[];
    const weightsByRow = head.weights as unknown[];
    for (let rowIndex = 0; rowIndex < length; rowIndex += 1) {
      const scores = scoresByRow[rowIndex];
      const weights = weightsByRow[rowIndex];
      if (!isDenseArray(scores, length) || !isDenseArray(weights, length)) return false;
      let rowTotal = 0;
      for (let column = 0; column < length; column += 1) {
        const score = scores[column];
        const weight = weights[column];
        const masked = column > rowIndex;
        if ((masked ? score !== null : typeof score !== "number" || !Number.isFinite(score) || Math.abs(score) > 1_000_000)
          || typeof weight !== "number" || !Number.isFinite(weight) || weight < 0 || weight > 1
          || (masked && weight !== 0)) return false;
        rowTotal += weight;
      }
      if (Math.abs(rowTotal - 1) > 1e-10) return false;
    }
  }
  return true;
}

function validateTransformerResult(value: unknown, request: TransformerRequest): value is TransformerWorkerResult {
  if (!isRecord(value) || !hasKeys(value, ["base", "adapted", "update", "comparison"])) return false;
  const baseValue = value.base;
  const adaptedValue = value.adapted;
  if (!validateForwardPass(baseValue, request.prompt) || !validateForwardPass(adaptedValue, request.prompt)) return false;
  const base = baseValue as TinyTransformerResult;
  const adapted = adaptedValue as TinyTransformerResult;
  const sharedFields = ["input", "queries", "keys", "values", "heads", "concatenatedValues", "attentionOutput", "afterAttention"];
  if (sharedFields.some((key) => JSON.stringify((base as unknown as Record<string, unknown>)[key]) !== JSON.stringify((adapted as unknown as Record<string, unknown>)[key]))) return false;
  const rank = request.factors.B.length;
  const update = value.update;
  if (!isRecord(update)) return false;
  const baseWeights = update.baseWeights;
  const deltaWeights = update.deltaWeights;
  const effectiveWeights = update.effectiveWeights;
  if (!hasKeys(update, ["rank", "scaling", "baseWeights", "deltaWeights", "effectiveWeights", "baseParameterCount", "trainableParameterCount", "trainableFraction"])
    || update.rank !== rank || update.scaling !== request.factors.alpha / rank
    || typeof update.baseParameterCount !== "number" || !Number.isInteger(update.baseParameterCount)
    || typeof update.trainableParameterCount !== "number" || !Number.isInteger(update.trainableParameterCount)
    || typeof update.trainableFraction !== "number" || !Number.isFinite(update.trainableFraction)
    || !finiteMatrix(baseWeights, 4, 4) || !finiteMatrix(deltaWeights, 4, 4) || !finiteMatrix(effectiveWeights, 4, 4)
    || JSON.stringify(baseWeights) !== JSON.stringify(base.mlpInputWeights)
    || JSON.stringify(effectiveWeights) !== JSON.stringify(adapted.mlpInputWeights)
    || update.baseParameterCount !== 16 || update.trainableParameterCount !== 8 * rank
    || update.trainableFraction !== update.trainableParameterCount / update.baseParameterCount) return false;
  for (let row = 0; row < 4; row += 1) for (let column = 0; column < 4; column += 1) {
    if (Math.abs(baseWeights[row][column] + deltaWeights[row][column] - effectiveWeights[row][column]) > 1e-12) return false;
  }
  const comparison = value.comparison;
  if (!isRecord(comparison) || !hasKeys(comparison, ["same", "maxAbsDifference", "tolerance"])
    || typeof comparison.same !== "boolean" || typeof comparison.tolerance !== "number" || comparison.tolerance !== 1e-12
    || typeof comparison.maxAbsDifference !== "number" || !Number.isFinite(comparison.maxAbsDifference) || comparison.maxAbsDifference < 0) return false;
  const measuredDifference = Math.max(...base.probabilities.map((probability, index) => Math.abs(probability - adapted.probabilities[index])));
  return comparison.maxAbsDifference === measuredDifference && comparison.same === (measuredDifference <= comparison.tolerance);
}

function LoraAdapterInspector({ prompt, baseline, adapted, update, comparison, isCurrent, rank, alpha, factors, setRank, setAlpha, setFactors }: {
  prompt: string;
  baseline: TinyTransformerResult | null;
  adapted: TinyTransformerResult | null;
  update: LoraUpdate | null;
  comparison: TransformerWorkerResult["comparison"] | null;
  isCurrent: boolean;
  rank: number;
  alpha: number;
  factors: LoraFactors;
  setRank: (rank: number) => void;
  setAlpha: (alpha: number) => void;
  setFactors: (factors: LoraFactors) => void;
}) {
  const [prediction, setPrediction] = useState<"same" | "changed" | null>(null);
  const [checkedPrediction, setCheckedPrediction] = useState(false);
  const loraHtml = useMemo(() => katex.renderToString(LORA_TEX, { throwOnError: false }), []);
  useEffect(() => {
    setPrediction(null);
    setCheckedPrediction(false);
  }, [prompt, rank, alpha, factors]);
  const names = outputVocabulary();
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
    setFactors({
      ...factors,
      [factor]: factors[factor].map((values, rowIndex) => values.map((item, columnIndex) =>
        rowIndex === row && columnIndex === column ? value : item,
      )),
    });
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
      <p className="mt-2 max-w-4xl text-sm leading-6 text-slate-700">The frozen fixture matrix W₁ is combined with <span role="math" aria-label="LoRA low-rank update" dangerouslySetInnerHTML={{ __html: loraHtml }} />, where A is 4×r and B is r×4. Change factors and rerun the same forward pass to see the measured logits. This is an interactive mechanics lesson over hand-authored, untrained weights; it does not fine-tune a language model or measure model quality.</p>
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
      <div className="rounded-lg border border-emerald-200 bg-white px-3 py-2 text-sm">{update ? <><p>Frozen W₁ parameters: <strong>{update.baseParameterCount}</strong></p><p>Trainable A/B values: <strong>{update.trainableParameterCount}</strong> ({(update.trainableFraction * 100).toFixed(0)}% of this tiny matrix)</p><p>Applied scale α/r: <strong>{update.scaling.toFixed(3)}</strong></p></> : <p role="status">Adapter metrics appear after worker validation.</p>}</div>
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
    {update && <div className="grid gap-4 xl:grid-cols-3">
      <VectorTable label="Frozen base W₁" values={update.baseWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
      <VectorTable label={`Low-rank update ΔW · rank ${update.rank}`} values={update.deltaWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
      <VectorTable label="Effective W₁ = W₁ + ΔW" values={update.effectiveWeights} names={["input 0", "input 1", "input 2", "input 3"]} />
    </div>}
    {baseline && adapted && comparison ? <>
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
        <button type="button" disabled={!isCurrent} aria-pressed={prediction === "same"} onClick={() => { setPrediction("same"); setCheckedPrediction(false); }} className={`rounded-md border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800 disabled:cursor-not-allowed disabled:opacity-50 ${prediction === "same" ? "border-emerald-800 bg-emerald-800 text-white" : "border-emerald-300 text-emerald-950 hover:bg-emerald-50"}`}>They should match</button>
        <button type="button" disabled={!isCurrent} aria-pressed={prediction === "changed"} onClick={() => { setPrediction("changed"); setCheckedPrediction(false); }} className={`rounded-md border px-3 py-2 text-sm focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800 disabled:cursor-not-allowed disabled:opacity-50 ${prediction === "changed" ? "border-emerald-800 bg-emerald-800 text-white" : "border-emerald-300 text-emerald-950 hover:bg-emerald-50"}`}>They should differ</button>
        <button type="button" disabled={!isCurrent || prediction === null} onClick={() => setCheckedPrediction(true)} className="rounded-md bg-emerald-800 px-3 py-2 text-sm font-semibold text-white hover:bg-emerald-900 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-800">Check prediction</button>
      </div>
      {!isCurrent && <p className="mt-2 text-xs text-amber-800">Run the current prompt and adapter settings before trying this challenge.</p>}
      {checkedPrediction && <p role="status" className="mt-3 text-sm leading-6 text-slate-700">
        {alpha === 0 && comparison ? (
          <>{prediction === (comparison.same ? "same" : "changed") ? "Correct." : "Not quite."} With α = 0, ΔW = 0 regardless of A and B. The computed maximum probability difference is {comparison.maxAbsDifference.toExponential(2)} ({comparison.same ? "within the 1e-12 equality tolerance" : "outside the equality tolerance"}).</>
        ) : (
          <>The current α is {alpha.toFixed(1)}, so this is not the zero-scale case. Set α to 0 with the challenge preset, then compare again. The current computed maximum probability difference is {comparison?.maxAbsDifference.toExponential(2) ?? "pending"}.</>
        )}
      </p>}
    </div>
    </> : <p className="rounded-lg border border-emerald-200 bg-white p-4 text-sm text-slate-600">The bounded local worker is computing the base and adapted forward passes for “{prompt}”.</p>}
  </section>;
}

export function TransformerMicroscope() {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [rank, setRank] = useState(1);
  const [alpha, setAlpha] = useState(1);
  const [factors, setFactors] = useState<LoraFactors>(() => createDefaultLoraFactors(1));
  const [snapshot, setSnapshot] = useState<{
    requestKey: string;
    runId: string;
    completedAt: string;
    provenance: { algorithm: string; engine: string; worker_elapsed_ms?: number };
    result: TransformerWorkerResult;
  } | null>(null);
  const [status, setStatus] = useState<TransformerStatus>("idle");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [progress, setProgress] = useState("Preparing the bounded transformer worker…");
  const [error, setError] = useState("");
  const [head, setHead] = useState(0);
  const [queryIndex, setQueryIndex] = useState(0);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);
  const activeRunRef = useRef<string | null>(null);
  const pendingRunTimerRef = useRef<number | null>(null);
  const generationRef = useRef(0);
  const request = useMemo<TransformerRequest>(() => ({ prompt, factors: { ...factors, alpha } }), [prompt, factors, alpha]);
  const requestKey = useMemo(() => JSON.stringify(request), [request]);
  const result = snapshot?.result ?? null;
  const resultIsCurrent = snapshot?.requestKey === requestKey;
  const base = result?.base ?? null;
  const names = useMemo(() => (base?.tokens ?? []).map((token, index) => `${token.text} · ${token.id}${index === 0 ? " (position 0)" : ` (position ${index})`}`), [base?.tokens]);
  const attention = base?.heads[head] ?? null;
  const [topPrediction, setTopPrediction] = useState<string | null>(null);
  const [topPredictionChecked, setTopPredictionChecked] = useState(false);
  const [activeToken, setActiveToken] = useState<number | null>(null);
  const toggleToken = (index: number) => setActiveToken((current) => (current === index ? null : index));
  const equationHtml = useMemo(() => ({
    positional: katex.renderToString(POSITIONAL_TEX, { throwOnError: false }),
    attention: katex.renderToString(ATTENTION_TEX, { throwOnError: false }),
  }), []);
  const topTokenIndex = base ? base.probabilities.indexOf(Math.max(...base.probabilities)) : -1;
  const topToken = base && topTokenIndex >= 0 ? outputVocabulary()[topTokenIndex] : null;
  const exportPython = () => {
    if (!attention || !base || !resultIsCurrent || !topToken) return;
    const scores = attention.scores[queryIndex];
    const weights = attention.weights[queryIndex];
    const fmt = (value: number | null) => (value === null ? "None" : value.toFixed(6));
    const lines = [
      "# Recompute the selected causal-attention row in plain Python and compare with the lesson.",
      "import math",
      "",
      `# Head ${head}, query row ${queryIndex}; masked future scores are None.`,
      `scores = [${scores.map(fmt).join(", ")}]`,
      `lesson_weights = [${weights.map((value) => value.toFixed(6)).join(", ")}]`,
      "allowed = [(j, s) for j, s in enumerate(scores) if s is not None]",
      "top = max(s for _, s in allowed)",
      "exps = {j: math.exp(s - top) for j, s in allowed}",
      "total = sum(exps.values())",
      "weights = [exps.get(j, 0.0) / total for j in range(len(scores))]",
      "print(f\"max |recomputed - lesson| = {max(abs(a - b) for a, b in zip(weights, lesson_weights)):.2e}\")",
      `probabilities = [${base.probabilities.map((value) => value.toFixed(6)).join(", ")}]`,
      `vocabulary = [${outputVocabulary().map((token) => `"${token}"`).join(", ")}]`,
      `print(f"top-1 next token = {vocabulary[probabilities.indexOf(max(probabilities))]} (lesson measured: ${topToken})")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "transformer-attention-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  const run = useCallback(() => {
    if (pendingRunTimerRef.current !== null) {
      window.clearTimeout(pendingRunTimerRef.current);
      pendingRunTimerRef.current = null;
    }
    const generation = ++generationRef.current;
    setError("");
    setStatus("running");
    setProgress("Starting the local transformer worker…");
    if (!coordinatorRef.current) coordinatorRef.current = new JavaScriptRunCoordinator({
      "transformer-microscope": () => new Worker(new URL("./transformer.worker.ts", import.meta.url), { type: "module", name: "confluence-transformer-microscope" }),
    });
    const coordinator = coordinatorRef.current;
    if (activeRunRef.current) void coordinator.cancel(activeRunRef.current);
    const runHandle = coordinator.start<TransformerWorkerResult>("transformer-microscope", request, (event: ExperimentEvent) => {
      if (generation !== generationRef.current) return;
      if (event.type === "queued" || event.type === "progress") setProgress(event.message);
      else if (event.type === "started") setProgress("Computing base and adapted causal forward passes locally…");
    }, (estimate) => {
      if (generation === generationRef.current) setComputeEstimate(estimate);
    });
    activeRunRef.current = runHandle.runId;
    void runHandle.promise.then(({ result: computed, provenance, completedAt }) => {
      if (generation !== generationRef.current) return;
      if (!validateTransformerResult(computed, request)) throw new Error("The transformer worker returned tensors outside the validated output contract.");
      if (provenance.engine !== "JavaScript Web Worker" || provenance.algorithm !== "transformer-microscope") throw new Error("The transformer run provenance does not match the fixed local worker.");
      setSnapshot({ requestKey, runId: runHandle.runId, completedAt, provenance, result: computed });
      setStatus("complete");
      setProgress("Validated transformer forward pass completed locally.");
      setQueryIndex(computed.base.tokens.length - 1);
    }).catch((cause: unknown) => {
      if (generation !== generationRef.current) return;
      if (cause instanceof DOMException && cause.name === "AbortError") {
        setStatus("canceled");
        setProgress("Transformer run canceled.");
      } else {
        setStatus("error");
        setProgress("The bounded transformer worker could not complete this request.");
        setError(cause instanceof Error ? cause.message : "The transformer forward pass could not run.");
      }
    }).finally(() => {
      if (activeRunRef.current === runHandle.runId) activeRunRef.current = null;
    });
  }, [request, requestKey]);

  const cancelRun = useCallback(() => {
    if (pendingRunTimerRef.current !== null) {
      window.clearTimeout(pendingRunTimerRef.current);
      pendingRunTimerRef.current = null;
    }
    const runId = activeRunRef.current;
    generationRef.current += 1;
    if (!runId) {
      setStatus("canceled");
      setProgress("Transformer run canceled before it started.");
      return;
    }
    activeRunRef.current = null;
    void coordinatorRef.current?.cancel(runId);
    setStatus("canceled");
    setProgress("Transformer run canceled.");
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (pendingRunTimerRef.current === timer) pendingRunTimerRef.current = null;
      run();
    }, 180);
    pendingRunTimerRef.current = timer;
    return () => {
      window.clearTimeout(timer);
      if (pendingRunTimerRef.current === timer) pendingRunTimerRef.current = null;
      if (activeRunRef.current) {
        generationRef.current += 1;
        const runId = activeRunRef.current;
        activeRunRef.current = null;
        void coordinatorRef.current?.cancel(runId);
      }
    };
  }, [run]);

  return <main className="min-h-screen bg-[#f7f8fa] px-4 py-8 text-slate-900 sm:px-8">
    <div className="mx-auto max-w-6xl space-y-6">
      <header className="space-y-3">
        <p className="text-xs font-semibold uppercase tracking-[0.18em] text-indigo-700">LLM-02 · Forward pass microscope</p>
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Follow each token through attention</h1>
        <p className="max-w-3xl text-slate-600">This lab computes one small causal transformer block from explicit fixed matrices. Every table below comes from that forward pass; it is a teaching fixture, not an inspection of a pretrained model.</p>
      </header>

      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold">Predict before you run</h2>
        <p className="mt-1 text-sm leading-6 text-slate-600">
          After the final position, the block projects to a logit for each of the six output tokens and applies softmax. Predict which token gets the highest measured probability for the current prompt and adapter settings — then check against the computed distribution in section 5. Changing the prompt resets your prediction.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Top next-token prediction">
          {outputVocabulary().map((token) => (
            <button key={token} type="button" aria-pressed={topPrediction === token} onClick={() => { setTopPrediction(token); setTopPredictionChecked(false); }} className={`rounded-md border border-slate-300 px-3 py-1.5 font-mono text-xs font-medium hover:bg-slate-50 ${topPrediction === token ? "bg-indigo-50" : ""}`}>{token}</button>
          ))}
          <button type="button" onClick={() => setTopPredictionChecked(true)} disabled={!topPrediction || !base || !resultIsCurrent} className="rounded-md bg-indigo-700 px-3 py-1.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {topPredictionChecked && base && topToken && (
          <p role="status" className="mt-2 text-sm text-slate-700">{topPrediction === topToken
            ? `Correct: the measured top token is ${topToken} at ${(base.probabilities[topTokenIndex] * 100).toFixed(1)}% (logit ${format(base.logits[topTokenIndex])}).`
            : `Not this time: the measured top token is ${topToken} at ${(base.probabilities[topTokenIndex] * 100).toFixed(1)}%. Trace section 3: which earlier tokens could the final position actually attend to?`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-slate-600 sm:grid-cols-3">
          <li><strong className="text-slate-900">1. Embed and project</strong> — token + positional vectors become Q, K, V per head (sections 1–2).</li>
          <li><strong className="text-slate-900">2. Attend causally</strong> — scaled scores, future masked, softmax rows, weighted values (section 3).</li>
          <li><strong className="text-slate-900">3. Predict and adapt</strong> — residual/MLP block, next-token distribution, then the LoRA inspector (sections 4–5).</li>
        </ol>
      </section>

      <section className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <label htmlFor="prompt" className="mb-2 block text-sm font-semibold">Prompt tokens</label>
          <div className="flex flex-col gap-3 sm:flex-row">
            <input id="prompt" value={prompt} maxLength={MAX_PROMPT_CHARS} onChange={(event) => { setPrompt(event.target.value); setTopPredictionChecked(false); }} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-3 py-2 font-mono text-sm focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-200" aria-describedby="prompt-hint" />
            <div className="flex gap-2"><button type="button" onClick={run} disabled={status === "running"} className="rounded-lg bg-indigo-700 px-5 py-2 text-sm font-semibold text-white hover:bg-indigo-800 disabled:opacity-50">Run forward pass</button><button type="button" onClick={cancelRun} disabled={status !== "running"} className="rounded-lg border border-indigo-300 px-4 py-2 text-sm disabled:opacity-50">Cancel</button></div>
          </div>
          <p id="prompt-hint" className="mt-2 text-xs text-slate-500">Tiny vocabulary: the, cat, sat, on, mat, period. Unknown words map to [UNK]. Up to 7 text tokens; token IDs and source offsets are shown below.</p>
          {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
          <p className="mt-2 text-xs text-slate-600" role="status" aria-live="polite">{progress}</p>
          {error && <p role="alert" className="mt-3 rounded-lg bg-rose-50 p-3 text-sm text-rose-800">{error}</p>}
          {snapshot && <p className="mt-2 text-[11px] text-slate-500">Run {snapshot.runId} · {snapshot.provenance.engine} · {snapshot.provenance.worker_elapsed_ms ?? "unreported"} ms worker time · {snapshot.completedAt}</p>}
          {result && !resultIsCurrent && <p className="mt-2 rounded bg-amber-50 p-2 text-xs text-amber-900">Displayed tensors are from the last validated run and do not represent the current prompt or adapter configuration.</p>}
          {snapshot && resultIsCurrent && status === "complete" && <div className="mt-3 flex flex-wrap items-center justify-end gap-3">
            <p className="w-full text-xs leading-5 text-slate-500 sm:text-right">Saving stores this prompt, adapter factors, and computed tensors only in this browser&apos;s local workspace. Nothing is uploaded.</p>
            <button type="button" onClick={exportPython} disabled={!attention} className="rounded border border-slate-300 px-2.5 py-1.5 text-xs hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50">Export Python</button>
            <SaveGuestLabArtifactButton title="Transformer microscope" buildEnvelope={() => createRunArtifactEnvelope({
              run_id: snapshot.runId,
              module_id: "transformer-microscope",
              execution_mode: "live-local",
              created_at: snapshot.completedAt,
              engine_id: "JavaScriptEngine",
              provenance: snapshot.provenance,
              config_field: "config",
              payload: {
                config: { contentVersion: TRANSFORMER_EXPERIMENT_CONTENT_VERSION, ...request },
                result: snapshot.result as unknown as Record<string, unknown>,
              },
            })} />
          </div>}
          {!result && status === "running" && <p className="mt-3 text-sm text-slate-600">The first validated tensors will appear when the local worker finishes.</p>}
          <div className="mt-4 flex flex-wrap gap-2" aria-label="Tokenized input">
            {base?.tokens.map((token, index) => <span key={`${token.start}-${index}`} className="rounded-md bg-indigo-50 px-2 py-1 font-mono text-xs text-indigo-900">{token.text} <span className="text-indigo-600">id {token.id}</span>{index > 0 && <span className="text-slate-500"> [{token.start}:{token.end}]</span>}</span>)}
          </div>
        </div>
        <aside className="rounded-2xl border border-indigo-100 bg-indigo-50 p-5 text-sm">
          <h2 className="font-semibold">Model and limits</h2>
          <dl className="mt-3 space-y-2 text-slate-700"><div><dt className="inline font-medium">Shape:</dt> <dd className="inline">d=4, 2 heads, 1 block</dd></div><div><dt className="inline font-medium">Context:</dt> <dd className="inline">≤8 positions, including BOS</dd></div><div><dt className="inline font-medium">Compute:</dt> <dd className="inline">local JavaScript, no network</dd></div></dl>
          <p className="mt-3 border-t border-indigo-200 pt-3 text-xs leading-relaxed">{MODEL_PROVENANCE}</p>
        </aside>
      </section>

      {base && attention && result && <>
      <section aria-labelledby="represent-heading" className="space-y-3">
        <div><h2 id="represent-heading" className="text-xl font-semibold">1. Token + position representation</h2><p className="text-sm text-slate-600">For position p and dimension i: <span role="math" aria-label="sinusoidal positional encoding" dangerouslySetInnerHTML={{ __html: equationHtml.positional }} />. Add this vector to the fixture’s token embedding.</p></div>
        <VectorTable label="Input representation X = token embedding + sinusoidal position" values={base.input} names={names} />
      </section>

      <section aria-labelledby="qkv-heading" className="space-y-3">
        <div><h2 id="qkv-heading" className="text-xl font-semibold">2. Project queries, keys, and values</h2><p className="text-sm text-slate-600">Q=XWq, K=XWk, V=XWv. The four dimensions split into two 2D heads. These are actual products of the fixed matrices in the fixture.</p></div>
        <div className="grid gap-3 xl:grid-cols-3"><VectorTable label="Q · query vectors" values={base.queries} names={names} /><VectorTable label="K · key vectors" values={base.keys} names={names} /><VectorTable label="V · value vectors" values={base.values} names={names} /></div>
      </section>

      <section aria-labelledby="attention-heading" className="space-y-3">
        <div><h2 id="attention-heading" className="text-xl font-semibold">3. Causal attention</h2><p className="text-sm text-slate-600"><span role="math" aria-label="scaled dot-product attention" dangerouslySetInnerHTML={{ __html: equationHtml.attention }} /> Future positions are masked before softmax (the sum runs only over k ≤ i), so those cells cannot receive probability. Each row is a distribution over allowed keys.</p></div>
        <div className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-200 bg-white p-4">
          <label className="text-sm">Head<select value={head} onChange={(event) => setHead(Number(event.target.value))} className="mt-1 block rounded-md border border-slate-300 px-3 py-2"><option value={0}>Head 0</option><option value={1}>Head 1</option></select></label>
          <label className="text-sm">Query row<select value={queryIndex} onChange={(event) => setQueryIndex(Number(event.target.value))} className="mt-1 block rounded-md border border-slate-300 px-3 py-2">{base.tokens.map((token, index) => <option key={index} value={index}>{index}: {token.text}</option>)}</select></label>
          <p className="text-xs text-slate-500">Attention weights are computations, not explanations of why a model answered.</p>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-600" role="group" aria-label="Highlight a key column">
          <span className="font-medium">Highlight key column:</span>
          {base.tokens.map((token, index) => (
            <button key={index} type="button" aria-pressed={activeToken === index} onClick={() => toggleToken(index)} className={`rounded px-1.5 py-0.5 font-mono hover:bg-slate-100 ${activeToken === index ? "bg-indigo-100" : ""}`}>{index}: {token.text}</button>
          ))}
        </div>
        <details className="rounded-lg border border-slate-200 bg-white p-3">
          <summary className="cursor-pointer text-xs font-semibold">Derivation (expandable): why scores are scaled, and why masking precedes softmax</summary>
          <p className="mt-2 text-xs leading-5 text-slate-600">
            If the components of q and k are independent with unit variance, their dot product over d_k dimensions has variance d_k — so unscaled scores grow like √d_k and push softmax into its saturated corners, where gradients nearly vanish. Dividing by √d_k restores unit variance and keeps the softmax in its responsive range; here d_k = 2, hence the √2. The causal mask is applied before softmax by restricting the denominator sum to allowed keys k ≤ i: masked cells contribute exp(−∞) = 0 exactly (they display as “masked”, not as small probabilities), and each row still normalizes to 1 over the tokens it may see. That restriction is also what makes the forward pass causal — position i&apos;s representation cannot depend on any later token, which you can verify by changing a later prompt word and watching earlier rows stay fixed.
          </p>
        </details>
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-4">
          <table className="w-full min-w-[30rem] text-center text-xs"><caption className="mb-3 text-left font-semibold">Head {head} · scores and softmax weights</caption><thead><tr><th scope="col" className="p-2">Query ↓ / Key →</th>{base.tokens.map((token, index) => <th scope="col" key={index} className={`p-2 ${activeToken === index ? "bg-indigo-100" : ""}`}>{index}: {token.text}</th>)}</tr></thead>
            <tbody>{attention.scores.map((row, rowIndex) => <tr key={rowIndex} className={rowIndex === queryIndex ? "bg-indigo-50" : "border-t border-slate-100"}><th scope="row" className="p-2">{rowIndex}: {base.tokens[rowIndex].text}</th>{row.map((score, colIndex) => {
              const weight = attention.weights[rowIndex][colIndex];
              return <td key={colIndex} aria-label={score === null ? `query ${rowIndex}, key ${colIndex}: masked future token` : `query ${rowIndex}, key ${colIndex}: score ${format(score)}, weight ${format(weight)}`} className={`p-2 font-mono ${score === null ? "text-slate-400" : "text-slate-900"}`} style={{ ...(score === null ? {} : { backgroundColor: `rgba(79, 70, 229, ${Math.min(0.76, weight * 0.76)})` }), ...(activeToken !== null && colIndex !== activeToken ? { opacity: 0.35 } : {}) }}>{score === null ? "masked" : `${format(score)} / ${format(weight)}`}</td>;
            })}</tr>)}</tbody></table>
        </div>
        <VectorTable label={`Head ${head} weighted V values · Σ attention(query,key) × V(key)`} values={attention.weightedValues} names={names} />
        <VectorTable label="Concatenate both heads" values={base.concatenatedValues} names={names} />
        <VectorTable label="Attention output projection · concat × Wₒ" values={base.attentionOutput} names={names} />
      </section>

      <section aria-labelledby="block-heading" className="space-y-3">
        <div><h2 id="block-heading" className="text-xl font-semibold">4. Residuals, normalization, and MLP</h2><p className="text-sm text-slate-600">Post-attention residual + layer normalization, then a 4→4 ReLU MLP, residual + layer normalization. LayerNorm uses population variance and ε=10⁻⁵.</p></div>
        <div className="grid gap-3 xl:grid-cols-3"><VectorTable label="After attention residual + LayerNorm" values={base.afterAttention} names={names} /><VectorTable label="MLP pre-activation · XW₁" values={base.mlpPreActivation} names={names} /><VectorTable label="MLP ReLU output" values={base.mlpActivation} names={names} /></div>
        <VectorTable label="Block output · residual + LayerNorm" values={base.output} names={names} />
      </section>

      <section aria-labelledby="logits-heading" className="space-y-3 rounded-2xl border border-slate-200 bg-white p-5">
        <div><h2 id="logits-heading" className="text-xl font-semibold">5. Next-token distribution</h2><p className="text-sm text-slate-600">Project the final position through the fixture’s unembedding matrix and apply softmax. This is one computed distribution; this slice does not implement token sampling or a pretrained language model.</p></div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">{outputVocabulary().map((token, index) => <div key={token} className="rounded-lg border border-slate-200 p-3"><div className="flex justify-between font-mono text-sm"><span>{token}</span><span>{format(base.probabilities[index] * 100)}%</span></div><div className="mt-2 h-2 rounded bg-slate-100"><div className="h-2 rounded bg-indigo-600" style={{ width: `${base.probabilities[index] * 100}%` }} /></div><p className="mt-1 text-xs text-slate-500">logit {format(base.logits[index])}</p></div>)}</div>
        <p className="text-xs text-slate-500">Probability sum: {format(base.probabilities.reduce((sum, value) => sum + value, 0))}. All outputs are recomputed locally from the fixed fixture.</p>
      </section>
      <LoraAdapterInspector prompt={base.prompt} baseline={result.base} adapted={result.adapted} update={result.update} comparison={result.comparison} isCurrent={resultIsCurrent} rank={rank} alpha={alpha} factors={factors} setRank={(nextRank) => { setRank(nextRank); setAlpha(nextRank); setFactors(createDefaultLoraFactors(nextRank)); }} setAlpha={setAlpha} setFactors={setFactors} />
      </>}
      {!result && <section className="rounded-xl border border-indigo-100 bg-white p-5 text-sm text-slate-600">Waiting for the first bounded local forward pass. No tensors are displayed until a worker result passes validation.</section>}
      <EmbeddingExplorerSection />
      <PretrainedEmbeddingSection />
      <SftDpoSection />
      <p className="text-xs leading-5 text-slate-500">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX positional/attention/LoRA formulas, top-token prediction, step strip, expandable scaling/masking derivation, key-column highlighting, Python recompute export) · live computation uses only the current browser page. Experiment content ID {TRANSFORMER_EXPERIMENT_CONTENT_VERSION} is recorded in saved runs.</p>
      <nav className="border-t border-slate-200 pt-5" aria-label="Next concept">
        <h2 className="text-sm font-semibold">Next concept</h2>
        <p className="mt-1 text-sm leading-6 text-slate-600">
          <a href="/labs/text-generation" className="font-medium text-slate-900 underline underline-offset-2">Next: sampling from the distribution</a>
          {" — "}this microscope computes one next-token distribution; the sampling lesson shows how greedy and seeded sampling turn probabilities into generated text.
        </p>
      </nav>
    </div>
  </main>;
}
