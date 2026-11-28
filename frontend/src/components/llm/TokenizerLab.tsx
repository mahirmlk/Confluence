"use client";

import { useMemo, useState } from "react";
import {
  buildContextVectors,
  learnBpe,
  MAX_INPUT_BYTES,
  MAX_MERGES,
  nearestContextTokens,
  rotateWithPosition,
  sinusoidalPosition,
  tokenize,
  TOKENIZER_CORPUS,
} from "@/lib/llm/tokenizer-core.mjs";

const INITIAL_TEXT = "A model reads text as tokens.";
const EXAMPLE_QUERY = [1, 0, 0.5, 0.5, -0.5, 0.25, 0.75, -1];

function formatTokenPiece(id: number, bytesById: Map<number, number[]>) {
  const bytes = bytesById.get(id) ?? [id];
  try {
    return JSON.stringify(new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(bytes)));
  } catch {
    return bytes.map((byte) => `0x${byte.toString(16).padStart(2, "0")}`).join(" ");
  }
}

function renderSource(text: string, tokens: ReturnType<typeof tokenize>) {
  let offset = 0;
  return Array.from(text).map((character, index) => {
    const start = offset;
    const end = start + character.length;
    offset = end;
    const overlap = tokens.filter((token) => token.start < end && token.end > start).length;
    return (
      <span
        key={`${index}-${start}`}
        className={overlap ? "rounded-sm bg-amber-200/80 px-px text-black dark:bg-amber-300/80" : ""}
        aria-label={overlap > 1 ? `${character}: split into ${overlap} byte tokens` : undefined}
        title={overlap > 1 ? `${overlap} byte tokens share this Unicode code point` : undefined}
      >
        {character}
      </span>
    );
  });
}

function NumberTable({ values, label }: { values: number[]; label: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-left font-mono text-xs">
        <caption className="sr-only">{label}</caption>
        <thead>
          <tr className="border-b border-border text-muted-foreground">
            {values.map((_, index) => <th key={index} scope="col" className="px-2 py-2">d{index}</th>)}
          </tr>
        </thead>
        <tbody>
          <tr>
            {values.map((value, index) => <td key={index} className="px-2 py-2 tabular-nums">{value.toFixed(4)}</td>)}
          </tr>
        </tbody>
      </table>
    </div>
  );
}

export function TokenizerLab() {
  const [text, setText] = useState(INITIAL_TEXT);
  const [mergeStep, setMergeStep] = useState(16);
  const [position, setPosition] = useState(3);
  const [selectedToken, setSelectedToken] = useState<number | null>(null);
  const [queryVector, setQueryVector] = useState(EXAMPLE_QUERY);
  const [inputError, setInputError] = useState("");

  const model = useMemo(() => learnBpe(TOKENIZER_CORPUS, mergeStep), [mergeStep]);
  const result = useMemo(() => {
    try {
      return { tokens: tokenize(text, model), error: "" };
    } catch (error) {
      return { tokens: [], error: error instanceof Error ? error.message : "Unable to tokenize this input." };
    }
  }, [model, text]);
  const corpusTokens = useMemo(() => tokenize(TOKENIZER_CORPUS, model), [model]);
  const contextVectors = useMemo(() => buildContextVectors(corpusTokens, 2), [corpusTokens]);
  const activeToken = selectedToken ?? result.tokens[0]?.id ?? null;
  const neighbors = activeToken === null ? [] : nearestContextTokens(contextVectors, activeToken, 5);
  const sinusoidal = sinusoidalPosition(position, 8);
  const rotated = rotateWithPosition(queryVector, position);
  const tokenBytes = result.tokens.reduce((sum, token) => sum + token.bytes.length, 0);
  const tokenEfficiency = tokenBytes === 0 ? 0 : 1 - (result.tokens.length / tokenBytes);

  function changeText(value: string) {
    setText(value);
    try {
      const byteCount = new TextEncoder().encode(value).length;
      setInputError(byteCount > MAX_INPUT_BYTES ? `UTF-8 byte limit exceeded (${byteCount}/${MAX_INPUT_BYTES}).` : "");
    } catch {
      setInputError("Input could not be encoded as UTF-8.");
    }
  }

  return (
    <div className="mx-auto w-full max-w-6xl px-5 pb-20 pt-28 md:px-8">
      <header className="max-w-3xl">
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-muted-foreground">LLM internals · LLM-01</p>
        <h1 className="mt-4 text-4xl font-semibold tracking-tight md:text-6xl">From bytes to position</h1>
        <p className="mt-5 max-w-2xl text-base leading-7 text-muted-foreground md:text-lg">
          Train a tiny byte-pair vocabulary on a fixed teaching corpus, inspect real token IDs and source spans,
          then calculate context-count similarities and positional transforms. No pretrained model or remote service is loaded.
        </p>
      </header>

      <section aria-labelledby="tokenizer-heading" className="mt-12 border-t border-border pt-8">
        <div className="grid gap-8 lg:grid-cols-[0.8fr_1.2fr]">
          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">01 / Tokenizer</p>
            <h2 id="tokenizer-heading" className="mt-2 text-2xl font-semibold">Watch byte pairs merge</h2>
            <p className="mt-3 max-w-xl leading-6 text-muted-foreground">
              BPE begins with UTF-8 bytes, repeatedly merges the most frequent adjacent vocabulary pair, and assigns a new ID.
              Ties use the smaller pair of numeric IDs. This compact teaching tokenizer has no pretrained vocabulary or production tokenizer rules.
            </p>
            <label htmlFor="bpe-step" className="mt-6 block text-sm font-medium">Merge steps: {model.merges.length} / {MAX_MERGES}</label>
            <input id="bpe-step" type="range" min="0" max={MAX_MERGES} value={mergeStep} onChange={(event) => setMergeStep(Number(event.target.value))} className="mt-2 w-full accent-amber-600" />
            <div className="mt-2 flex justify-between font-mono text-xs text-muted-foreground"><span>UTF-8 bytes</span><span>teaching vocabulary</span></div>
            <div className="mt-5 rounded border border-border bg-surface p-4">
              <p className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">Next observed merges</p>
              <ol className="mt-3 space-y-2 text-sm">
                {model.merges.slice(Math.max(0, model.merges.length - 6)).map((merge, index) => (
                  <li key={merge.id} className="flex items-center justify-between gap-3">
                    <span>#{merge.id}: <code>{formatTokenPiece(merge.left, model.vocabBytes)} + {formatTokenPiece(merge.right, model.vocabBytes)}</code></span>
                    <span className="shrink-0 font-mono text-xs text-muted-foreground">count {merge.count}</span>
                    <span className="sr-only">merge step {Math.max(0, model.merges.length - 6) + index + 1}</span>
                  </li>
                ))}
                {model.merges.length === 0 && <li className="text-muted-foreground">No merges yet. The base vocabulary is the 256 byte values.</li>}
              </ol>
            </div>
            <p className="mt-4 text-xs leading-5 text-muted-foreground">Training corpus is embedded in this page and documented with the implementation. Input cap: {MAX_INPUT_BYTES} UTF-8 bytes.</p>
          </div>

          <div className="min-w-0">
            <label htmlFor="tokenizer-input" className="text-sm font-medium">Text to encode</label>
            <textarea id="tokenizer-input" value={text} onChange={(event) => changeText(event.target.value)} maxLength={512} rows={3} className="mt-2 w-full resize-y rounded border border-border bg-background p-3 font-mono text-sm leading-6 outline-none focus-visible:ring-2 focus-visible:ring-ring" aria-describedby="tokenizer-input-hint tokenizer-error" />
            <div className="mt-2 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground"><span id="tokenizer-input-hint">UTF-16 source offsets match browser selection APIs.</span><span>{new TextEncoder().encode(text).length} / {MAX_INPUT_BYTES} bytes</span></div>
            {inputError && <p id="tokenizer-error" role="alert" className="mt-2 text-sm text-red-700 dark:text-red-300">{inputError}</p>}
            {result.error && <p role="alert" className="mt-2 text-sm text-red-700 dark:text-red-300">{result.error}</p>}
            <div className="mt-5 rounded border border-border bg-surface p-4">
              <p className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">Source highlighting · {result.tokens.length} tokens · compression {Math.round(tokenEfficiency * 100)}%</p>
              <p className="mt-3 whitespace-pre-wrap break-words font-mono text-sm leading-7" aria-label="Input text with token-covered source characters highlighted">{renderSource(text, result.tokens)}</p>
              <p className="mt-2 text-xs leading-5 text-muted-foreground">Compression is 1 − token count / input byte count. A byte-level vocabulary cannot compress below one token per byte. Multiple byte tokens can share one displayed Unicode character span.</p>
            </div>
            <div className="mt-4 max-h-[25rem] overflow-auto rounded border border-border">
              <table className="w-full border-collapse text-left text-sm">
                <caption className="sr-only">Token IDs, bytes, and source offsets</caption>
                <thead className="sticky top-0 bg-surface text-xs text-muted-foreground"><tr><th scope="col" className="p-2">Token</th><th scope="col" className="p-2">ID</th><th scope="col" className="p-2">UTF-8 bytes</th><th scope="col" className="p-2">UTF-16 span</th></tr></thead>
                <tbody>
                  {result.tokens.slice(0, 100).map((token, index) => (
                    <tr key={`${token.byteStart}-${token.id}-${index}`} className={`border-t border-border ${activeToken === token.id ? "bg-amber-100/70 dark:bg-amber-950/30" : ""}`}>
                      <td className="p-2"><button type="button" onClick={() => setSelectedToken(token.id)} className="rounded px-1 font-mono hover:bg-black/5 focus-visible:ring-2 focus-visible:ring-ring" aria-label={`Select token ${token.id}, ${formatTokenPiece(token.id, model.vocabBytes)}`}>{formatTokenPiece(token.id, model.vocabBytes)}</button></td>
                      <td className="p-2 font-mono tabular-nums">{token.id}</td>
                      <td className="p-2 font-mono text-xs">[{token.bytes.map((byte) => byte.toString(16).padStart(2, "0")).join(" ")}]</td>
                      <td className="p-2 font-mono text-xs tabular-nums">[{token.start}, {token.end})</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {result.tokens.length > 100 && <p className="p-2 text-xs text-muted-foreground">First 100 entries shown. Full input remains within the 512-byte limit.</p>}
            </div>
          </div>
        </div>
      </section>

      <section aria-labelledby="embedding-heading" className="mt-14 border-t border-border pt-8">
        <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">02 / Context vectors</p>
        <h2 id="embedding-heading" className="mt-2 text-2xl font-semibold">Similarity from observed neighbors</h2>
        <div className="mt-6 grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(15rem,0.65fr)]">
          <div className="rounded border border-border bg-surface p-5">
            <p className="text-sm leading-6">Each vocabulary token gets a sparse vector of neighbor-token counts within a two-token window of the fixed corpus. The table reports cosine similarity between these count vectors.</p>
            <p className="mt-3 text-xs leading-5 text-muted-foreground">These are corpus-derived teaching vectors, not pretrained semantic embeddings. Co-occurrence can reflect local context, not a verified meaning or causal relation.</p>
            <div className="mt-5 overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <caption className="sr-only">Nearest observed context-count vectors</caption>
                <thead><tr className="border-b border-border text-xs text-muted-foreground"><th scope="col" className="py-2">Token</th><th scope="col" className="py-2">ID</th><th scope="col" className="py-2 text-right">Cosine</th></tr></thead>
                <tbody>
                  {neighbors.map((neighbor) => (
                    <tr key={neighbor.id} className="border-b border-border/70"><td className="py-2 font-mono">{formatTokenPiece(neighbor.id, model.vocabBytes)}</td><td className="py-2 font-mono">{neighbor.id}</td><td className="py-2 text-right font-mono tabular-nums">{neighbor.cosine.toFixed(4)}</td></tr>
                  ))}
                  {neighbors.length === 0 && <tr><td colSpan={3} className="py-4 text-muted-foreground">Select a token that occurs in the teaching corpus to compare its context counts.</td></tr>}
                </tbody>
              </table>
            </div>
          </div>
          <aside className="rounded border border-border p-5">
            <p className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">Selected token</p>
            <p className="mt-2 break-all text-2xl font-semibold">{activeToken === null ? "—" : formatTokenPiece(activeToken, model.vocabBytes)}</p>
            <p className="mt-1 font-mono text-sm text-muted-foreground">ID {activeToken ?? "—"} · context window ±2 tokens</p>
            {activeToken !== null && contextVectors.has(activeToken) && <p className="mt-4 font-mono text-xs">Nonzero context dimensions: {contextVectors.get(activeToken)?.size}</p>}
            <p className="mt-5 text-xs leading-5 text-muted-foreground">A cosine score compares vector direction. It is undefined for a zero vector; the implementation returns 0 by convention for this display.</p>
          </aside>
        </div>
      </section>

      <section aria-labelledby="position-heading" className="mt-14 border-t border-border pt-8">
        <p className="font-mono text-xs uppercase tracking-widest text-muted-foreground">03 / Position</p>
        <h2 id="position-heading" className="mt-2 text-2xl font-semibold">Same token, different position</h2>
        <p className="mt-3 max-w-3xl leading-6 text-muted-foreground">A token ID alone does not encode sequence order. These calculations compare an eight-dimensional sinusoidal position vector with rotary transformation of an explicit example query vector.</p>
        <label htmlFor="position" className="mt-5 block text-sm font-medium">Position index: {position}</label>
        <input id="position" type="range" min="0" max="31" value={position} onChange={(event) => setPosition(Number(event.target.value))} className="mt-2 w-full max-w-xl accent-amber-600" />
        <div className="mt-6 grid gap-5 lg:grid-cols-2">
          <div className="rounded border border-border bg-surface p-5">
            <h3 className="font-semibold">Sinusoidal additive encoding</h3>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">For dimension pair index i, angle θ = position / 10000^(2i / d). Even dimensions use sin(θ), odd dimensions use cos(θ).</p>
            <div className="mt-4"><NumberTable values={sinusoidal} label="Sinusoidal position vector" /></div>
            <p className="mt-3 text-xs text-muted-foreground">A learned position table would contain trainable row vectors. This page does not load a model or claim learned weights.</p>
          </div>
          <div className="rounded border border-border bg-surface p-5">
            <h3 className="font-semibold">Rotary transform (RoPE)</h3>
            <p className="mt-2 text-sm leading-6 text-muted-foreground">Rotate each adjacent query pair by an angle determined by position and pair frequency. This is a real transform of the displayed vector, not a model attention trace.</p>
            <div className="mt-4"><NumberTable values={queryVector} label="Example input query vector" /></div>
            <label htmlFor="query-d0" className="mt-4 block text-sm">Edit query dimension d0</label>
            <input id="query-d0" type="number" step="0.1" min="-10" max="10" value={queryVector[0]} onChange={(event) => setQueryVector((current) => [Number(event.target.value) || 0, ...current.slice(1)])} className="mt-1 w-32 rounded border border-border bg-background px-2 py-1 font-mono" />
            <div className="mt-4"><NumberTable values={rotated} label="Query vector after rotary transformation" /></div>
            <p className="mt-3 text-xs text-muted-foreground">Each pair rotation preserves its Euclidean norm; the test suite checks this invariant.</p>
          </div>
        </div>
        <div className="mt-5 rounded border border-border p-5">
          <h3 className="font-semibold">What this slice does not claim</h3>
          <p className="mt-2 text-sm leading-6 text-muted-foreground">The BPE merges are trained only on the tiny bundled corpus. The context vectors are count-based. No pretrained tokenizer parity, semantic embedding model, learned positional table, token truncation policy, or inference runtime is included yet.</p>
        </div>
      </section>
    </div>
  );
}
