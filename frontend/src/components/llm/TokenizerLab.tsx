"use client";

import { useEffect, useMemo, useState } from "react";
import {
  buildContextVectors,
  compareContextVectors,
  learnBpe,
  MAX_INPUT_BYTES,
  MAX_MERGES,
  nearestContextTokens,
  rotateWithPosition,
  sinusoidalPosition,
  tokenize,
  TOKENIZER_CORPUS,
} from "@/lib/llm/tokenizer-core.mjs";
import type { BpeModel, TokenRecord } from "@/lib/llm/tokenizer-core.mjs";

const CONTENT_VERSION = "p3-llm01-01";
const BASE_VECTOR = [0.8, -0.2, 0.1, 0.9, -0.4, 0.6, 0.5, -0.7];
const INITIAL_TRACE_PREVIEW = 96;
const COLORS = ["bg-sky-300/70 dark:bg-sky-700/70", "bg-violet-300/70 dark:bg-violet-700/70", "bg-amber-300/70 dark:bg-amber-700/70", "bg-emerald-300/70 dark:bg-emerald-700/70", "bg-rose-300/70 dark:bg-rose-700/70"];
const PRESETS = [
  { name: "Corpus phrase", corpus: TOKENIZER_CORPUS, input: "Tokens are pieces of words.", merges: 16 },
  { name: "Repeated bytes", corpus: "banana bandana banana", input: "banana", merges: 8 },
  { name: "Unicode bytes", corpus: "café 🌐 café 🌐", input: "café 🌐", merges: 8 },
];

function hex(bytes: number[]) {
  return bytes.map((byte) => byte.toString(16).padStart(2, "0")).join(" ");
}

function tokenLabel(id: number, model: BpeModel) {
  const bytes = model.vocabBytes.get(id) ?? [];
  const decoded = new TextDecoder("utf-8", { fatal: false }).decode(Uint8Array.from(bytes));
  const safeText = decoded.replace(/\s/gu, (character) => character === " " ? "␠" : character === "\n" ? "↵" : "⇥");
  return safeText.length ? safeText : "(empty)";
}

function sourceCodePoints(text: string) {
  const result: Array<{ character: string; start: number; end: number }> = [];
  let offset = 0;
  for (const character of text) {
    result.push({ character, start: offset, end: offset + character.length });
    offset += character.length;
  }
  return result;
}

function tokenSourceView(text: string, tokens: TokenRecord[], model: BpeModel) {
  return sourceCodePoints(text).map(({ character, start, end }) => {
    const covered = tokens.filter((token) => token.start < end && token.end > start);
    const ids = [...new Set(covered.map((token) => token.id))];
    const styles = ids.length ? COLORS[(ids[0] ?? 0) % COLORS.length] : "";
    const title = covered.length
      ? `UTF-16 [${start}, ${end}); byte tokens ${covered.map((token) => token.id).join(", ")}`
      : `UTF-16 [${start}, ${end}); not tokenized`;
    const byteInfo = covered.map((token) => `ID ${token.id}: ${hex(token.bytes)}`).join("; ");
    return <span key={`${start}-${end}`} title={`${title}${byteInfo ? ` · ${byteInfo}` : ""}`} className={`rounded-sm px-0.5 ${styles} ${ids.length > 1 ? "border-b-2 border-dotted border-foreground/60" : ""}`}>{character}</span>;
  });
}

function safeRun(corpus: string, input: string, mergeCount: number) {
  try {
    const model = learnBpe(corpus, mergeCount);
    const tokens = tokenize(input, model);
    const corpusTokens = tokenize(corpus, model);
    return { model, tokens, corpusTokens, error: "" };
  } catch (error) {
    return {
      model: null,
      tokens: [] as TokenRecord[],
      corpusTokens: [] as TokenRecord[],
      error: error instanceof Error ? error.message : "The bounded tokenizer could not run.",
    };
  }
}

function downloadArtifact(value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "confluence-tokenizer-experiment.json";
  anchor.click();
  URL.revokeObjectURL(url);
}

export function TokenizerLab() {
  const [corpus, setCorpus] = useState(TOKENIZER_CORPUS);
  const [input, setInput] = useState("Tokens are pieces of words.");
  const [mergeCount, setMergeCount] = useState(16);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [position, setPosition] = useState(3);
  const [traceIndex, setTraceIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [prediction, setPrediction] = useState<boolean | null>(null);
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);
  const result = useMemo(() => safeRun(corpus, input, mergeCount), [corpus, input, mergeCount]);
  const model = result.model;
  const tokens = result.tokens;
  const corpusTokens = result.corpusTokens;
  const traceLength = model?.steps.length ?? 0;
  const displayedStep = traceIndex > 0 ? model?.steps[traceIndex - 1] ?? null : null;
  const initialByteTokens = useMemo(() => {
    try {
      return tokenize(corpus, learnBpe(corpus, 0));
    } catch {
      return [];
    }
  }, [corpus]);
  const tokenVectors = useMemo(() => buildContextVectors(corpusTokens, 2), [corpusTokens]);
  const selectableIds = [...new Set(tokens.map((token) => token.id))];
  const effectiveSelectedId = selectedId !== null && selectableIds.includes(selectedId) ? selectedId : selectableIds[0] ?? null;
  const selectedVector = effectiveSelectedId === null ? null : tokenVectors.get(effectiveSelectedId) ?? null;
  const neighbors = effectiveSelectedId === null ? [] : nearestContextTokens(tokenVectors, effectiveSelectedId, 5);
  const byteLength = new TextEncoder().encode(input).length;
  const shorterThanBytes = tokens.length < byteLength;
  const sineValues = sinusoidalPosition(position, 8);
  const rotaryValues = rotateWithPosition(BASE_VECTOR, position);
  const sineMax = Math.max(1, ...sineValues.map(Math.abs));

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setPrefersReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!playing || prefersReducedMotion || traceLength === 0) return;
    const timer = window.setInterval(() => {
      setTraceIndex((current) => Math.min(traceLength, current + 1));
    }, 900);
    return () => window.clearInterval(timer);
  }, [playing, prefersReducedMotion, traceLength]);

  useEffect(() => {
    if (playing && traceIndex >= traceLength) setPlaying(false);
  }, [playing, traceIndex, traceLength]);

  useEffect(() => {
    setTraceIndex((current) => Math.min(current, traceLength));
  }, [traceLength]);

  useEffect(() => {
    if (!playing) return;
    const pauseWhenHidden = () => {
      if (document.visibilityState === "hidden") setPlaying(false);
    };
    document.addEventListener("visibilitychange", pauseWhenHidden);
    return () => document.removeEventListener("visibilitychange", pauseWhenHidden);
  }, [playing]);

  const setPreset = (name: string) => {
    const preset = PRESETS.find((item) => item.name === name);
    if (!preset) return;
    setCorpus(preset.corpus);
    setInput(preset.input);
    setMergeCount(preset.merges);
    setTraceIndex(0);
    setPlaying(false);
    setSelectedId(null);
    setPrediction(null);
  };

  const reset = () => {
    setCorpus(TOKENIZER_CORPUS);
    setInput("Tokens are pieces of words.");
    setMergeCount(16);
    setTraceIndex(0);
    setPlaying(false);
    setSelectedId(null);
    setPosition(3);
    setPrediction(null);
  };

  const exportRun = () => {
    if (!model) return;
    downloadArtifact({
      contentVersion: CONTENT_VERSION,
      mode: "deterministic local simulation",
      tokenizer: "Confluence authored byte-level BPE teaching implementation",
      corpus: { text: corpus, provenance: "Authored local teaching fixture; no pretrained vocabulary, external dataset, or model weights." },
      input,
      mergeCount,
      corpusBytes: model.corpusBytes,
      merges: model.merges,
      tokens: tokens.map(({ id, bytes, byteStart, byteEnd, start, end, byteText, isWholeUtf8 }) => ({ id, bytes, byteStart, byteEnd, utf16Start: start, utf16End: end, byteText, isWholeUtf8 })),
      position: { position, sinusoidal: sineValues, illustrativeRotaryInput: BASE_VECTOR, rotaryOutput: rotaryValues },
      limitations: ["Toy BPE merges are learned only from the displayed corpus and are not a pretrained tokenizer.", "Context vectors are tiny-corpus radius-two count vectors, not trained semantic embeddings.", "The rotary input is a hand-set query vector for formula demonstration, not a model activation."],
    });
  };

  return (
    <div className="mx-auto w-full max-w-[1240px] px-5 pb-24 pt-28 md:px-8 md:pt-32">
      <header className="max-w-4xl">
        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 text-[11px] font-medium text-muted-foreground">
          <span className="h-1.5 w-1.5 rounded-full bg-sky-500" aria-hidden="true" />
          DETERMINISTIC SIMULATION · LOCAL · NO MODEL DOWNLOAD
        </div>
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Language models / tokenizer and position</p>
        <h1 className="font-display text-4xl font-semibold tracking-[-0.055em] text-foreground md:text-6xl">Text becomes a sequence of evidence.</h1>
        <p className="mt-6 max-w-3xl text-base leading-7 text-muted-foreground md:text-lg md:leading-8">Learn byte-pair merges from a small corpus, inspect the real token IDs and byte spans, then compare corpus co-occurrence counts and positional transforms. Each panel uses the same bounded, deterministic browser computation.</p>
      </header>

      <section className="mt-8 rounded-xl border border-amber-700/30 bg-amber-500/10 p-4 text-sm leading-6 text-foreground" aria-label="Tokenizer limitations">
        <strong>This is a teaching tokenizer, not a pretrained model tokenizer.</strong> The authored corpus learns a tiny merge table from scratch. Its context vectors are local co-occurrence counts, not semantic embeddings. The position panel uses a hand-set query vector to demonstrate the published rotation formula; it is not a measured model activation.
      </section>

      <section aria-labelledby="tokenizer-experiment" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 01 · byte-level BPE</p><h2 id="tokenizer-experiment" className="mt-1 text-xl font-semibold text-foreground">Learn merges, then inspect tokenization</h2></div>
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((preset) => <button key={preset.name} type="button" onClick={() => setPreset(preset.name)} className="rounded-md border border-border px-3 py-2 text-xs text-foreground hover:bg-muted">{preset.name}</button>)}
            <button type="button" onClick={reset} className="rounded-md border border-border px-3 py-2 text-xs text-foreground hover:bg-muted">Reset</button>
          </div>
        </div>
        <p className="mt-3 max-w-3xl text-sm leading-6 text-muted-foreground">Byte-pair encoding starts with UTF-8 bytes and repeatedly replaces the most frequent adjacent pair. Ties break by ascending pair IDs. More merges can reduce token count when the learned byte sequences occur in the input.</p>

        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <div>
            <label htmlFor="bpe-corpus" className="block text-sm font-medium text-foreground">Training corpus · UTF-8 bytes {new TextEncoder().encode(corpus).length}/2,048</label>
            <textarea id="bpe-corpus" value={corpus} onChange={(event) => { setCorpus(event.target.value); setTraceIndex(0); setPlaying(false); setPrediction(null); }} maxLength={2048} rows={6} className="mt-2 w-full rounded-lg border border-border bg-background p-3 font-mono text-xs leading-5 text-foreground" aria-describedby="corpus-provenance" />
            <p id="corpus-provenance" className="mt-2 text-xs leading-5 text-muted-foreground">Provenance: Confluence-authored teaching fixture (content {CONTENT_VERSION}); no external corpus, model vocabulary, or weights. Limit: 2,048 UTF-8 bytes.</p>
          </div>
          <div>
            <label htmlFor="tokenizer-input" className="block text-sm font-medium text-foreground">Text to encode · UTF-8 bytes {byteLength}/{MAX_INPUT_BYTES}</label>
            <textarea id="tokenizer-input" value={input} onChange={(event) => { setInput(event.target.value); setPrediction(null); }} maxLength={MAX_INPUT_BYTES} rows={3} className="mt-2 w-full rounded-lg border border-border bg-background p-3 font-mono text-sm leading-6 text-foreground" aria-describedby="input-hint" />
            <p id="input-hint" className="mt-2 text-xs leading-5 text-muted-foreground">The browser highlights each source code point once. If several byte tokens cover one Unicode character, its highlight indicates all overlapping token IDs; inspect the token table for each byte.</p>
            <div className="mt-4 flex items-center gap-4">
              <label htmlFor="merge-count" className="text-sm font-medium text-foreground">Learned merges: {mergeCount}</label>
              <input id="merge-count" type="range" min="0" max={MAX_MERGES} value={mergeCount} onChange={(event) => { setMergeCount(Number(event.target.value)); setTraceIndex(0); setPlaying(false); setPrediction(null); }} className="min-w-0 flex-1" />
              <span className="font-mono text-xs text-muted-foreground">0–{MAX_MERGES}</span>
            </div>
          </div>
        </div>

        {result.error && <p className="mt-4 rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-sm text-foreground" role="alert">{result.error}</p>}
        {model && <>
          <div className="mt-6 rounded-xl border border-border bg-background p-4">
            <div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="font-medium text-foreground">Source text with computed token coverage</h3><p className="mt-1 text-xs text-muted-foreground">Hover a source code point for UTF-16 offsets and overlapping token IDs.</p></div><div className="font-mono text-xs text-muted-foreground">{tokens.length} tokens · {byteLength} UTF-8 bytes</div></div>
            <p className="mt-4 break-words font-mono text-sm leading-8 text-foreground" aria-label="Input text highlighted by computed token coverage">{tokenSourceView(input, tokens, model)}</p>
            <div className="mt-3 flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground"><span>Color = first byte-token group covering a source code point</span><span className="border-b-2 border-dotted border-foreground/60">multiple byte tokens overlap</span></div>
          </div>

          <div className="mt-4 grid gap-4 md:grid-cols-3">
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Vocabulary</div><div className="mt-2 font-mono text-2xl text-foreground">{256 + model.merges.length}</div><p className="mt-1 text-xs text-muted-foreground">256 byte IDs + {model.merges.length} learned merge IDs. No special tokens in this fixture.</p></div>
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Mean bytes / token</div><div className="mt-2 font-mono text-2xl text-foreground">{tokens.length ? (byteLength / tokens.length).toFixed(2) : "—"}</div><p className="mt-1 text-xs text-muted-foreground">Computed from current input. This is not a general compression or model-quality score.</p></div>
            <div className="rounded-xl border border-border bg-background p-4"><div className="text-[11px] uppercase tracking-wider text-muted-foreground">Input bound</div><div className="mt-2 font-mono text-2xl text-foreground">{Math.max(0, MAX_INPUT_BYTES - byteLength)}</div><p className="mt-1 text-xs text-muted-foreground">UTF-8 bytes remaining before the 512-byte tokenizer limit.</p></div>
          </div>

          <div className="mt-5 overflow-x-auto rounded-xl border border-border">
            <table className="w-full min-w-[760px] border-collapse text-left text-xs">
              <caption className="sr-only">Actual byte-level tokens, IDs, vocabulary strings, byte spans and UTF-16 source spans</caption>
              <thead className="bg-muted/50 text-muted-foreground"><tr><th className="p-3">#</th><th className="p-3">Token ID</th><th className="p-3">Decoded bytes / vocabulary entry</th><th className="p-3">UTF-8 bytes</th><th className="p-3">Byte span</th><th className="p-3">UTF-16 source span</th><th className="p-3">UTF-8 status</th></tr></thead>
              <tbody>{tokens.map((token, index) => <tr key={`${index}-${token.id}-${token.start}`} className="border-t border-border align-top"><td className="p-3 font-mono text-muted-foreground">{index + 1}</td><td className="p-3"><button type="button" onClick={() => setSelectedId(token.id)} className="rounded border border-border px-2 py-1 font-mono text-foreground" aria-pressed={effectiveSelectedId === token.id}>ID {token.id}</button></td><td className="p-3 font-mono text-foreground">{JSON.stringify(tokenLabel(token.id, model))}</td><td className="p-3 font-mono text-muted-foreground">{hex(token.bytes)}</td><td className="p-3 font-mono text-muted-foreground">[{token.byteStart}, {token.byteEnd})</td><td className="p-3 font-mono text-muted-foreground">[{token.start}, {token.end})</td><td className="p-3 text-muted-foreground">{token.isWholeUtf8 ? "complete code point bytes" : "partial UTF-8 sequence"}</td></tr>)}</tbody>
            </table>
          </div>
          <div className="mt-4 flex justify-end"><button type="button" disabled={!tokens.length} onClick={exportRun} className="rounded-md border border-border px-3 py-2 text-xs text-foreground disabled:opacity-50">Export this run as JSON</button></div>
        </>}
      </section>

      {model && <section aria-labelledby="merge-timeline" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4"><div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 02 · BPE mechanics</p><h2 id="merge-timeline" className="mt-1 text-xl font-semibold text-foreground">Step through actual merge evidence</h2></div><div className="flex flex-wrap gap-2"><button type="button" onClick={() => { setPlaying(false); setTraceIndex((current) => Math.max(0, current - 1)); }} disabled={traceIndex === 0} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">Previous</button><button type="button" onClick={() => { if (prefersReducedMotion) { setTraceIndex((current) => Math.min(traceLength, current + 1)); return; } setPlaying((current) => !current); }} disabled={traceLength === 0} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">{prefersReducedMotion ? "Next merge" : playing ? "Pause" : "Play"}</button><button type="button" onClick={() => { setPlaying(false); setTraceIndex((current) => Math.min(traceLength, current + 1)); }} disabled={traceIndex >= traceLength} className="rounded-md border border-border px-3 py-2 text-xs disabled:opacity-40">Next</button></div></div>
        {prefersReducedMotion && <p className="mt-3 text-xs text-muted-foreground">Reduced motion is enabled; use Next merge to advance the computed sequence.</p>}
        <label htmlFor="merge-step" className="mt-5 block text-sm font-medium text-foreground">Merge step {traceIndex}/{traceLength}</label>
        <input id="merge-step" type="range" min="0" max={traceLength} value={Math.min(traceIndex, traceLength)} onChange={(event) => { setPlaying(false); setTraceIndex(Number(event.target.value)); }} className="mt-2 w-full" />
        {displayedStep ? <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_18rem]"><div className="rounded-xl border border-border bg-background p-4"><p className="text-xs text-muted-foreground">Step {displayedStep.rank} merges pair ({displayedStep.merge.left}, {displayedStep.merge.right}) into token ID {displayedStep.merge.id}; observed {displayedStep.merge.count} times in the current corpus.</p><div className="mt-4 grid gap-4 sm:grid-cols-2"><div><h3 className="text-xs font-medium text-muted-foreground">Before</h3><p className="mt-2 break-all font-mono text-xs leading-7">{displayedStep.before.map((token, index) => <span key={`${token.start}-${token.end}-${index}`} className="mr-1 inline-flex rounded border border-border px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}</p></div><div><h3 className="text-xs font-medium text-muted-foreground">After</h3><p className="mt-2 break-all font-mono text-xs leading-7">{displayedStep.after.map((token, index) => <span key={`${token.start}-${token.end}-${index}`} className="mr-1 inline-flex rounded border border-sky-500/60 bg-sky-500/10 px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}</p></div></div></div><div className="rounded-xl border border-border bg-background p-4"><h3 className="text-xs font-medium text-muted-foreground">Most frequent adjacent pairs before merge</h3><ol className="mt-2 space-y-2">{displayedStep.topPairs.map((pair, index) => <li key={`${pair.left}-${pair.right}`} className="flex justify-between gap-2 font-mono text-xs"><span>{index + 1}. ({pair.left}, {pair.right})</span><span>{pair.count}</span></li>)}</ol><p className="mt-3 text-[11px] leading-5 text-muted-foreground">Ties use ascending pair IDs, making the sequence deterministic.</p></div></div> : <div className="mt-4 rounded-lg border border-border bg-background p-4"><p className="text-sm text-muted-foreground">Initial state: {initialByteTokens.length} original byte tokens. The current merge limit produced {traceLength} learned steps.</p><p className="mt-3 break-all font-mono text-xs leading-7">{initialByteTokens.slice(0, INITIAL_TRACE_PREVIEW).map((token, index) => <span key={`${token.byteStart}-${index}`} className="mr-1 inline-flex rounded border border-border px-1.5 py-0.5">{tokenLabel(token.id, model)}<sup className="ml-1 text-[9px] text-muted-foreground">{token.id}</sup></span>)}{initialByteTokens.length > INITIAL_TRACE_PREVIEW && <span className="text-muted-foreground">… {initialByteTokens.length - INITIAL_TRACE_PREVIEW} more byte tokens</span>}</p></div>}
        <p className="mt-3 text-xs leading-5 text-muted-foreground">The timeline replays the selected model's stored pair counts and before/after byte-token sequence. It is a transparent toy algorithm run, not a pretrained tokenizer's private merge history.</p>
      </section>}

      {model && <section aria-labelledby="context-vectors" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 03 · co-occurrence vectors</p><h2 id="context-vectors" className="mt-1 text-xl font-semibold text-foreground">Inspect local context statistics</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Vectors count token IDs within two positions of each occurrence in the displayed corpus. They are sparse frequency vectors, not trainable embeddings or semantic representations.</p></div>
        <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(12rem,0.55fr)_minmax(0,1fr)]">
          <div className="rounded-xl border border-border bg-background p-4"><label htmlFor="context-token" className="block text-sm font-medium text-foreground">Selected input token</label><select id="context-token" value={effectiveSelectedId ?? ""} onChange={(event) => setSelectedId(Number(event.target.value))} className="mt-2 w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-foreground">{selectableIds.map((id) => <option key={id} value={id}>ID {id} · {JSON.stringify(tokenLabel(id, model))}</option>)}</select><p className="mt-2 text-xs text-muted-foreground">Click a token ID in the table to select it here.</p></div>
          {selectedVector ? <div className="rounded-xl border border-border bg-background p-4"><h3 className="text-sm font-medium text-foreground">Nearest observed context vectors</h3>{neighbors.length ? <div className="mt-3 space-y-2">{neighbors.map((neighbor) => { const vector = tokenVectors.get(neighbor.id)!; const metrics = compareContextVectors(selectedVector, vector); return <div key={neighbor.id} className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2 text-xs"><span className="font-mono text-foreground">ID {neighbor.id} · {JSON.stringify(tokenLabel(neighbor.id, model))}</span><span className="font-mono text-muted-foreground">cos {metrics.cosine.toFixed(3)} · dot {metrics.dot.toFixed(2)} · L2 {metrics.euclidean.toFixed(2)} · norms {metrics.leftNorm.toFixed(2)}/{metrics.rightNorm.toFixed(2)}</span></div>; })}</div> : <p className="mt-3 text-xs text-muted-foreground">This token has no observed context vector in the current corpus.</p>}</div> : <div className="rounded-xl border border-border bg-background p-4 text-sm text-muted-foreground">No token is selected. Enter text above to inspect IDs.</div>}
        </div>
        <details className="mt-4 rounded-lg border border-border bg-background p-4"><summary className="cursor-pointer text-sm font-medium text-foreground">What the similarity numbers mean</summary><p className="mt-2 text-xs leading-5 text-muted-foreground">Cosine compares direction, dot product combines direction and magnitude, and Euclidean distance measures absolute count differences. All are computed from a tiny corpus and can change when the corpus or merge count changes; none establishes semantic similarity.</p></details>
      </section>}

      <section aria-labelledby="position-panel" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div><p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 04 · position information</p><h2 id="position-panel" className="mt-1 text-xl font-semibold text-foreground">Change position, inspect the transform</h2><p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Position encodings add order information. Compare the exact sinusoidal formula and a rotary pair transform on a fixed, hand-set 8D query vector.</p></div>
        <div className="mt-4 grid gap-5 lg:grid-cols-[minmax(14rem,0.55fr)_minmax(0,1fr)]">
          <div className="rounded-xl border border-border bg-background p-4"><label htmlFor="position-value" className="block text-sm font-medium text-foreground">Position index: {position}</label><input id="position-value" type="range" min="0" max="24" value={position} onChange={(event) => setPosition(Number(event.target.value))} className="mt-3 w-full" /><p className="mt-3 text-xs leading-5 text-muted-foreground">Sinusoidal encoding pairs use sin(position / 10000^(2i/d)) and cos(position / 10000^(2i/d)).</p><p className="mt-2 text-xs leading-5 text-muted-foreground">The RoPE row rotates each 2D pair of the fixed vector by position × 10000^(-2i/d).</p></div>
          <div className="overflow-x-auto rounded-xl border border-border bg-background"><table className="w-full min-w-[650px] text-left text-xs"><caption className="sr-only">Computed sinusoidal position values and rotary transformed vector entries</caption><thead className="bg-muted/50 text-muted-foreground"><tr><th className="p-3">Dimension</th><th className="p-3">Sinusoidal value</th><th className="p-3">Input pair</th><th className="p-3">RoPE output</th><th className="p-3">Sine bar</th></tr></thead><tbody>{sineValues.map((value, index) => <tr key={index} className="border-t border-border"><td className="p-3 font-mono">{index}</td><td className="p-3 font-mono">{value.toFixed(6)}</td><td className="p-3 font-mono">{BASE_VECTOR[index].toFixed(2)}</td><td className="p-3 font-mono">{rotaryValues[index].toFixed(6)}</td><td className="p-3"><div className="h-3 w-full rounded bg-muted"><div className="h-3 rounded bg-sky-500" style={{ width: `${Math.abs(value / sineMax) * 100}%`, opacity: value >= 0 ? 0.8 : 0.4 }} title={`sinusoidal component ${value.toFixed(6)}; sign shown by opacity`} /></div></td></tr>)}</tbody></table></div>
        </div>
        <p className="mt-3 text-xs text-muted-foreground">Input vector provenance: explicitly authored teaching values, not an embedding or model activation. The transform math is live; the example does not claim a model-specific position implementation.</p>
      </section>

      <section aria-labelledby="prediction-challenge" className="mt-8 rounded-xl border border-border bg-card p-5 md:p-7">
        <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Try it · computed challenge</p><h2 id="prediction-challenge" className="mt-1 text-xl font-semibold text-foreground">Will the current input use fewer tokens than UTF-8 bytes?</h2><p className="mt-2 text-sm text-muted-foreground">Predict first, then compare against the tokenizer result above ({tokens.length} tokens for {byteLength} bytes).</p>
        <div className="mt-4 flex flex-wrap gap-2"><button type="button" onClick={() => setPrediction(true)} disabled={!model || !input} aria-pressed={prediction === true} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-40">Yes, fewer tokens</button><button type="button" onClick={() => setPrediction(false)} disabled={!model || !input} aria-pressed={prediction === false} className="rounded-md border border-border px-4 py-2 text-sm disabled:opacity-40">No, at least as many</button>{prediction !== null && <p className="self-center text-sm text-foreground" role="status">{prediction === shorterThanBytes ? "Correct prediction." : "Not this time."} The computed result is {shorterThanBytes ? "fewer" : "at least as many"} tokens than bytes.</p>}</div>
      </section>

      <section className="mt-8 rounded-xl border border-border bg-background p-5 text-xs leading-6 text-muted-foreground">
        <h2 className="text-sm font-medium text-foreground">Method, provenance and sources</h2>
        <p className="mt-2">Content version {CONTENT_VERSION} · reviewed 2026-11-29 · tokenizer runtime: browser JavaScript · no network/model download · max input 512 UTF-8 bytes · max learned merges {MAX_MERGES} · fixed corpus at most 2,048 UTF-8 bytes.</p>
        <ul className="mt-2 list-disc space-y-1 pl-5"><li>Sennrich, Haddow &amp; Birch (2016), <a className="underline" href="https://aclanthology.org/P16-1162/" target="_blank" rel="noreferrer">Neural Machine Translation of Rare Words with Subword Units</a>.</li><li>Vaswani et al. (2017), <a className="underline" href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noreferrer">Attention Is All You Need</a>, sinusoidal position functions.</li><li>Su et al. (2021), <a className="underline" href="https://arxiv.org/abs/2104.09864" target="_blank" rel="noreferrer">RoFormer: Enhanced Transformer with Rotary Position Embedding</a>.</li><li><a className="underline" href="https://developer.mozilla.org/en-US/docs/Web/API/TextEncoder" target="_blank" rel="noreferrer">MDN TextEncoder</a> documents the browser UTF-8 encoder used for byte evidence.</li></ul>
      </section>
    </div>
  );
}
