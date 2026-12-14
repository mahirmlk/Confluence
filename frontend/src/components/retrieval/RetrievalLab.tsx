"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { assembleContext, buildChunkIndex, countByteTokens, evaluateRetrieval, getIndexStats, retrieveMultiQuery, searchBM25, traverseCuratedGraph } from "@confluence/retrieval-core/core";
import { corpus, guidedQueries } from "@confluence/retrieval-core/corpus";
import { JavaScriptRunCoordinator } from "@confluence/compute-core/javascript-run-coordinator";
import type { ExperimentEvent } from "@confluence/schemas/worker-contract";
import { ComputeEstimateNote } from "@/components/compute/ComputeEstimateNote";
import type { ComputeEstimate } from "@confluence/compute-core/experiment-engine";
import { SaveGuestLabArtifactButton } from "@/components/workspace/SaveGuestLabArtifactButton";
import { createRunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";
import { runRetrievalArtifactExperiment, RETRIEVAL_EXPERIMENT_VERSION } from "@confluence/retrieval-core/experiment";
import { RerankAnswerSection } from "./RerankAnswerSection";

type RetrievalComputation = {
  index: ReturnType<typeof buildChunkIndex>;
  stats: ReturnType<typeof getIndexStats>;
  search: ReturnType<typeof searchBM25>;
  evaluation: ReturnType<typeof evaluateRetrieval> | null;
  multiQuery: ReturnType<typeof retrieveMultiQuery>;
  graph: ReturnType<typeof traverseCuratedGraph>;
};
const EMPTY_SEARCH: ReturnType<typeof searchBM25> = { queryTerms: [], candidates: 0, results: [] };
const EMPTY_MULTI_QUERY: ReturnType<typeof retrieveMultiQuery> = { variants: [], results: [] };
const EMPTY_GRAPH: ReturnType<typeof traverseCuratedGraph> = { seeds: [], nodes: [], edges: [] };
const EMPTY_STATS = getIndexStats([], corpus);

const DEFAULTS = { queryId: "split-evidence", chunkSize: 420, overlap: 64, topK: 5, topic: "all", k1: 1.2, b: 0.75 };
const BM25_TEX = "\\mathrm{score}(q,d)=\\sum_t \\mathrm{IDF}(t)\\,\\frac{\\mathrm{tf}(t,d)(k_1+1)}{\\mathrm{tf}(t,d)+k_1\\left(1-b+b\\,|d|/\\mathrm{avgdl}\\right)}";
const IDF_TEX = "\\mathrm{IDF}(t)=\\ln\\left(1+\\frac{N-\\mathrm{df}+0.5}{\\mathrm{df}+0.5}\\right)";
const RRF_TEX = "\\mathrm{score}_{\\mathrm{RRF}}(d)=\\sum_i\\frac{1}{k_{\\mathrm{RRF}}+\\mathrm{rank}_i(d)}";

function formatNumber(value: number, digits = 3) {
  return value.toFixed(digits);
}

function SourceExcerpt({ text, start, end, terms, showTerms = true, showChunk = true }: { text: string; start: number; end: number; terms: string[]; showTerms?: boolean; showChunk?: boolean }) {
  const from = Math.max(0, start - 100);
  const to = Math.min(text.length, end + 120);
  const windowText = text.slice(from, to);
  const alternatives = [...new Set(terms)].filter(Boolean).map((term) => term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const matchRanges = alternatives.length === 0 ? [] : [...windowText.matchAll(new RegExp(alternatives.join("|"), "giu"))]
    .filter((match) => match.index !== undefined)
    .map((match) => [match.index, match.index + match[0].length] as const);
  const chunkStart = Math.max(0, start - from);
  const chunkEnd = Math.min(windowText.length, end - from);
  const boundaries = [...new Set([0, windowText.length, chunkStart, chunkEnd, ...matchRanges.flatMap(([a, b]) => [a, b])])].sort((a, b) => a - b);
  return <>{from > 0 ? "…" : ""}{boundaries.slice(0, -1).map((a, index) => {
    const b = boundaries[index + 1];
    const piece = windowText.slice(a, b);
    const isQueryTerm = showTerms && matchRanges.some(([matchStart, matchEnd]) => a >= matchStart && b <= matchEnd);
    const isChunk = showChunk && a >= chunkStart && b <= chunkEnd;
    if (isQueryTerm) return <mark key={`${a}-${b}`} className="rounded bg-amber-200/80 px-0.5 text-stone-900 dark:bg-amber-300/80">{piece}</mark>;
    return <span key={`${a}-${b}`} className={isChunk ? "rounded-sm bg-sky-100/80 dark:bg-sky-900/35" : undefined}>{piece}</span>;
  })}{to < text.length ? "…" : ""}</>;
}

function Metric({ label, value, hint }: { label: string; value: number | null; hint: string }) {
  return (
    <div className="rounded-xl border border-border bg-background p-4">
      <div className="text-[11px] uppercase tracking-[0.12em] text-muted-foreground">{label}</div>
      <div className="mt-2 font-mono text-2xl tabular-nums text-foreground">{value === null ? "—" : formatNumber(value)}</div>
      <p className="mt-2 text-xs leading-5 text-muted-foreground">{hint}</p>
    </div>
  );
}

export function RetrievalLab() {
  const [queryId, setQueryId] = useState(DEFAULTS.queryId);
  const [customQuery, setCustomQuery] = useState("");
  const [chunkSize, setChunkSize] = useState(DEFAULTS.chunkSize);
  const [overlap, setOverlap] = useState(DEFAULTS.overlap);
  const [topK, setTopK] = useState(DEFAULTS.topK);
  const [topic, setTopic] = useState(DEFAULTS.topic);
  const [k1, setK1] = useState(DEFAULTS.k1);
  const [b, setB] = useState(DEFAULTS.b);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [contextBudget, setContextBudget] = useState(1200);
  const [manualChoices, setManualChoices] = useState<Record<string, "include" | "exclude">>({});
  const [graphDepth, setGraphDepth] = useState(2);
  const [prediction, setPrediction] = useState<"high" | "mid" | "low" | null>(null);
  const [predictionChecked, setPredictionChecked] = useState(false);
  const [showTerms, setShowTerms] = useState(true);
  const [showChunk, setShowChunk] = useState(true);
  const [computation, setComputation] = useState<RetrievalComputation | null>(null);
  const [computeStatus, setComputeStatus] = useState("Starting the bounded local retrieval worker…");
  const [computeError, setComputeError] = useState("");
  const [computeEstimate, setComputeEstimate] = useState<ComputeEstimate | null>(null);
  const [artifactRun, setArtifactRun] = useState<{ requestKey: string; runId: string; completedAt: string; provenance: Record<string, unknown> } | null>(null);
  const coordinatorRef = useRef<JavaScriptRunCoordinator | null>(null);

  const activeGuidedQuery = guidedQueries.find((item) => item.id === queryId) ?? null;
  const query = activeGuidedQuery?.query ?? customQuery;
  const index = computation?.index ?? [];
  const stats = computation?.stats ?? EMPTY_STATS;
  const search = computation?.search ?? EMPTY_SEARCH;
  const evaluation = computation?.evaluation ?? null;
  const selected = search.results.find((result) => result.chunk.id === selectedChunkId) ?? search.results[0] ?? null;
  const selectedSource = selected ? corpus.find((document) => document.id === selected.chunk.documentId) ?? null : null;
  const multiQuery = computation?.multiQuery ?? EMPTY_MULTI_QUERY;
  const graph = computation?.graph ?? EMPTY_GRAPH;
  const contextCandidates = useMemo(() => {
    const lexical = multiQuery.results.map((result) => ({ ...result, score: result.fusionScore, id: result.chunk.id, method: "multi-query BM25 / RRF" }));
    const graphResults = graph.edges.map((edge) => {
      const document = corpus.find((item) => item.id === edge.documentId)!;
      const chunk = { id: `graph:${edge.id}`, documentId: edge.documentId, title: document.title, topic: document.topic, source: document.source, contentVersion: document.contentVersion, start: edge.start, end: edge.end, text: edge.quote, length: edge.quote.split(/\s+/u).length };
      return { chunk, score: 0, contributions: [], fusionScore: 0, matchedQueries: [], id: chunk.id, method: "curated graph" };
    });
    return [...lexical, ...graphResults];
  }, [multiQuery, graph]);
  const { includedIds, excludedIds } = useMemo(() => ({
    includedIds: Object.entries(manualChoices).filter(([, choice]) => choice === "include").map(([id]) => id),
    excludedIds: Object.entries(manualChoices).filter(([, choice]) => choice === "exclude").map(([id]) => id),
  }), [manualChoices]);
  const contextA = useMemo(() => assembleContext(contextCandidates, { budget: contextBudget, includedIds, excludedIds, order: "rank", query, compress: true }), [contextCandidates, contextBudget, includedIds, excludedIds, query]);
  const contextB = useMemo(() => assembleContext(contextCandidates, { budget: contextBudget, includedIds, excludedIds, order: "source", query, compress: true }), [contextCandidates, contextBudget, includedIds, excludedIds, query]);
  const workerConfig = useMemo(() => ({ operation: "retrieve" as const, queryId, customQuery, chunkSize, overlap, topK, topic, k1, b, graphDepth }), [queryId, customQuery, chunkSize, overlap, topK, topic, k1, b, graphDepth]);
  const requestKey = useMemo(() => JSON.stringify(workerConfig), [workerConfig]);
  useEffect(() => { setPredictionChecked(false); }, [requestKey]);
  const equationHtml = useMemo(() => ({
    bm25: katex.renderToString(BM25_TEX, { throwOnError: false }),
    idf: katex.renderToString(IDF_TEX, { throwOnError: false }),
    rrf: katex.renderToString(RRF_TEX, { throwOnError: false }),
  }), []);
  const actualPrecisionBand: "high" | "mid" | "low" | null = !evaluation ? null
    : evaluation.precisionAtK >= 0.8 ? "high" : evaluation.precisionAtK >= 0.4 ? "mid" : "low";
  const exportPython = () => {
    if (!computation || !selected) return;
    const avgdl = index.length ? index.reduce((total, chunk) => total + chunk.length, 0) / index.length : 0;
    const lines = [
      "# Recompute the selected chunk's BM25 score in plain Python and compare with the lesson.",
      "import math",
      "",
      `k1, b = ${k1}, ${b}`,
      `chunk_tokens, avgdl = ${selected.chunk.length}, ${avgdl.toFixed(6)}`,
      "# term, tf, df, idf, lesson contribution — as displayed for the selected chunk",
      `terms = [${selected.contributions.map((item: { term: string; termFrequency: number; documentFrequency: number; inverseFrequency: number; score: number }) => `("${item.term}", ${item.termFrequency}, ${item.documentFrequency}, ${item.inverseFrequency.toFixed(6)}, ${item.score.toFixed(6)})`).join(", ")}]`,
      "total = 0.0",
      "for term, tf, df, idf, shown in terms:",
      "    recomputed = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_tokens / avgdl))",
      "    total += recomputed",
      `    print(f"{term}: recomputed={recomputed:.4f} lesson={shown:.4f}")`,
      `print(f"BM25 score recomputed={total:.4f} lesson computed: ${selected.score.toFixed(4)}")`,
      "",
    ];
    const url = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/x-python;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "retrieval-bm25-recompute.py";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  };

  useEffect(() => {
    let current = true;
    const coordinator = coordinatorRef.current ?? (coordinatorRef.current = new JavaScriptRunCoordinator({
      retrieval: () => new Worker(new URL("./retrieval.worker.ts", import.meta.url), { type: "module", name: "confluence-retrieval" }),
    }));
    setComputation(null);
    setArtifactRun(null);
    setComputeError("");
    setComputeEstimate(null);
    setComputeStatus("Applying the latest controls to the local retrieval run…");
    let activeRunId: string | null = null;
    const timer = window.setTimeout(() => {
      if (!current) return;
      const run = coordinator.start<RetrievalComputation>("retrieval", workerConfig, (event: ExperimentEvent) => {
        if (!current) return;
        if (event.type === "queued") setComputeStatus(event.message);
        if (event.type === "started") setComputeStatus("Chunking, BM25 scoring, evaluation, query fusion, and graph traversal are running in a dedicated local worker.");
      }, (estimate) => {
        if (current) setComputeEstimate(estimate);
      });
      activeRunId = run.runId;
      void run.promise.then(({ result, provenance, completedAt }) => {
        if (!current) return;
        setComputation(result);
        setArtifactRun({ requestKey, runId: run.runId, completedAt, provenance });
        setComputeStatus(`Computed by the local worker${provenance.worker_elapsed_ms !== undefined ? ` in ${provenance.worker_elapsed_ms} ms` : ""}. Device-specific estimates are not measured.`);
      }).catch((error: unknown) => {
        if (!current || (error instanceof DOMException && error.name === "AbortError")) return;
        setComputeError(error instanceof Error ? error.message : "The local retrieval run failed safely.");
        setComputeStatus("Local retrieval computation failed.");
      });
    }, 120);
    return () => {
      current = false;
      window.clearTimeout(timer);
      if (activeRunId) void coordinator.cancel(activeRunId);
    };
  }, [workerConfig, requestKey]);

  const activeManualChoices = useMemo(() => Object.fromEntries(
    Object.entries(manualChoices).filter(([id]) => contextCandidates.some((candidate) => candidate.id === id)),
  ), [manualChoices, contextCandidates]);
  const artifactConfig = {
    contentVersion: RETRIEVAL_EXPERIMENT_VERSION,
    ...workerConfig,
    contextBudget,
    manualChoices: activeManualChoices,
    selectedChunkId: selected?.chunk.id ?? null,
  };

  const reset = () => {
    setQueryId(DEFAULTS.queryId);
    setCustomQuery("");
    setChunkSize(DEFAULTS.chunkSize);
    setOverlap(DEFAULTS.overlap);
    setTopK(DEFAULTS.topK);
    setTopic(DEFAULTS.topic);
    setK1(DEFAULTS.k1);
    setB(DEFAULTS.b);
    setSelectedChunkId(null);
    setContextBudget(1200);
    setManualChoices({});
    setGraphDepth(2);
  };

  return (
    <div className="mx-auto w-full max-w-[1240px] px-5 pb-24 pt-28 md:px-8 md:pt-32">
      <header className="max-w-3xl">
        <div className="mb-5 inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1.5 text-[11px] font-medium text-muted-foreground">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" aria-hidden="true" />
          LIVE · LOCAL RETRIEVAL · NO GENERATION
        </div>
        <p className="mb-3 text-xs font-semibold uppercase tracking-[0.18em] text-muted-foreground">Retrieval lab / sparse search</p>
        <h1 className="font-display text-4xl font-semibold tracking-[-0.055em] text-foreground md:text-6xl">Follow the evidence<br className="hidden md:block" /> back to its source.</h1>
        <p className="mt-6 max-w-2xl text-base leading-7 text-muted-foreground md:text-lg md:leading-8">
          Change chunk boundaries, inspect exact BM25 term scores, and check whether the ranked sources contain the evidence the query needs. Every score below comes from the local corpus and the displayed formula.
        </p>
        <p className="mt-4 text-sm text-muted-foreground">Search runs in this browser. This demonstration sends neither its query nor its corpus to the application API. It does not call a language model or generate answers.</p>
      </header>

      <section className="mt-8 rounded-2xl border border-border bg-card p-5 shadow-sm md:p-6" aria-labelledby="predict-title">
        <h2 id="predict-title" className="font-semibold text-foreground">Predict before you tune</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          For the guided query currently selected, predict the precision of the top-k list: what share of the ranked sources will be labeled relevant? The check grades against the measured Precision@k in Stage 2. Changing any control resets your prediction. Custom queries are unscored and cannot be graded.
        </p>
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Precision prediction">
          {([["high", "at least 80% relevant"], ["mid", "40–80% relevant"], ["low", "under 40% relevant"]] as const).map(([option, label]) => (
            <button key={option} type="button" aria-pressed={prediction === option} onClick={() => { setPrediction(option); setPredictionChecked(false); }} className={`rounded-full border border-border px-3 py-1.5 text-xs font-medium hover:bg-accent ${prediction === option ? "bg-accent" : ""}`}>{label}</button>
          ))}
          <button type="button" onClick={() => setPredictionChecked(true)} disabled={!prediction || !evaluation} className="rounded-full bg-foreground px-4 py-1.5 text-xs font-semibold text-background disabled:cursor-not-allowed disabled:opacity-50">Check prediction</button>
        </div>
        {predictionChecked && evaluation && actualPrecisionBand && (
          <p role="status" className="mt-2 text-sm text-foreground">{prediction === actualPrecisionBand
            ? `Correct: measured Precision@${topK} is ${formatNumber(evaluation.precisionAtK)} (${evaluation.relevantRetrieved} of ${topK} positions relevant).`
            : `Not this time: measured Precision@${topK} is ${formatNumber(evaluation.precisionAtK)} (${evaluation.relevantRetrieved} of ${topK}). Inspect the per-term contributions in Stage 1 — a high-idf term matched in the wrong chunk moves the whole band.`}</p>
        )}
        <ol className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-3">
          <li><strong className="text-foreground">1. Chunk and rank</strong> — fixed windows are indexed and BM25 ranks one chunk per source (Stage 1).</li>
          <li><strong className="text-foreground">2. Evaluate and cite</strong> — fixed labels score the ranking; open the source at its exact offsets (Stages 2–3).</li>
          <li><strong className="text-foreground">3. Assemble context</strong> — query variants, RRF fusion, graph edges, and budget packing (Stage 4).</li>
        </ol>
      </section>

      <section aria-labelledby="experiment-title" className="mt-12 overflow-hidden rounded-2xl border border-border bg-card shadow-sm">
        <div className="flex flex-col gap-3 border-b border-border px-5 py-5 md:flex-row md:items-end md:justify-between md:px-7">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Experiment 01 · indexed corpus</p>
            <h2 id="experiment-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">A small lexical retrieval pipeline</h2>
          </div>
          <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
            <span className="rounded-full border border-border px-3 py-1.5">{corpus.length} original sample sections</span>
            <span className="rounded-full border border-border px-3 py-1.5">{index.length} indexed chunks</span>
            <span className="rounded-full border border-border px-3 py-1.5">{formatNumber(stats.duplicationPercent, 1)}% overlap text</span>
          </div>
        </div>

        <div className="grid gap-0 xl:grid-cols-[minmax(0,1.35fr)_minmax(340px,0.85fr)]">
          <div className="space-y-7 p-5 md:p-7">
            <div>
              <label htmlFor="retrieval-query" className="mb-2 block text-sm font-medium text-foreground">Query</label>
              <select
                id="retrieval-query"
                value={queryId}
                onChange={(event) => setQueryId(event.target.value)}
                className="h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                {guidedQueries.map((item) => <option key={item.id} value={item.id}>{item.label}</option>)}
                <option value="custom">Write a query · unscored</option>
              </select>
              {queryId === "custom" && (
                <input
                  aria-label="Write a custom retrieval query"
                  value={customQuery}
                  onChange={(event) => setCustomQuery(event.target.value.slice(0, 240))}
                  maxLength={240}
                  placeholder="Try a query using your own words…"
                  className="mt-2 h-11 w-full rounded-lg border border-border bg-background px-3 text-sm text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
                />
              )}
            </div>

            <div className="grid gap-5 sm:grid-cols-2">
              <label className="block text-sm font-medium text-foreground" htmlFor="chunk-size">
                Chunk size <span className="font-mono text-muted-foreground">{chunkSize} chars</span>
                <input id="chunk-size" type="range" min="240" max="760" step="20" value={chunkSize} onChange={(event) => {
                  const next = Number(event.target.value);
                  setChunkSize(next);
                  setOverlap((current) => Math.min(current, Math.max(0, next - 1)));
                  setSelectedChunkId(null);
                }} className="mt-3 block w-full accent-foreground" />
                <span className="mt-1 block text-xs font-normal text-muted-foreground">Fixed windows, split at whitespace when possible.</span>
              </label>
              <label className="block text-sm font-medium text-foreground" htmlFor="chunk-overlap">
                Boundary overlap <span className="font-mono text-muted-foreground">{overlap} chars</span>
                <input id="chunk-overlap" type="range" min="0" max={Math.min(180, chunkSize - 1)} step="8" value={overlap} onChange={(event) => {
                  setOverlap(Number(event.target.value));
                  setSelectedChunkId(null);
                }} className="mt-3 block w-full accent-foreground" />
                <span className="mt-1 block text-xs font-normal text-muted-foreground">Overlap can preserve nearby words and duplicate indexed text.</span>
              </label>
              <label className="block text-sm font-medium text-foreground" htmlFor="retrieval-k">
                Results <span className="font-mono text-muted-foreground">top {topK}</span>
                <input id="retrieval-k" type="range" min="1" max="5" step="1" value={topK} onChange={(event) => setTopK(Number(event.target.value))} className="mt-3 block w-full accent-foreground" />
                <span className="mt-1 block text-xs font-normal text-muted-foreground">One best matching chunk per source section.</span>
              </label>
              <label className="block text-sm font-medium text-foreground" htmlFor="topic-filter">
                Candidate filter
                <select id="topic-filter" value={topic} onChange={(event) => setTopic(event.target.value)} className="mt-2 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm font-normal text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring">
                  <option value="all">All topics</option>
                  {[...new Set(corpus.map((document) => document.topic))].sort().map((value) => <option key={value} value={value}>{value}</option>)}
                </select>
              </label>
            </div>

            <details className="group rounded-xl border border-border bg-background px-4 py-3">
              <summary className="cursor-pointer list-none text-sm font-medium text-foreground marker:hidden">BM25 scoring parameters <span className="ml-1 text-xs text-muted-foreground">k₁ {formatNumber(k1, 1)} · b {formatNumber(b, 2)}</span></summary>
              <div className="mt-4 grid gap-4 sm:grid-cols-2">
                <label htmlFor="bm25-k1" className="text-sm text-foreground">k₁ term saturation <span className="font-mono text-muted-foreground">{formatNumber(k1, 1)}</span>
                  <input id="bm25-k1" type="range" min="0.2" max="3" step="0.1" value={k1} onChange={(event) => setK1(Number(event.target.value))} className="mt-2 block w-full accent-foreground" />
                </label>
                <label htmlFor="bm25-b" className="text-sm text-foreground">b length normalization <span className="font-mono text-muted-foreground">{formatNumber(b, 2)}</span>
                  <input id="bm25-b" type="range" min="0" max="1" step="0.05" value={b} onChange={(event) => setB(Number(event.target.value))} className="mt-2 block w-full accent-foreground" />
                </label>
              </div>
            </details>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-5">
              <div aria-live="polite" aria-atomic="true" className="min-w-0 text-xs text-muted-foreground">
                <p>{computeStatus}</p>
                {computeError && <p role="alert" className="mt-1 text-red-600 dark:text-red-400">{computeError}</p>}
              </div>
              <button type="button" onClick={reset} className="min-h-10 rounded-full border border-border px-4 text-sm font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Reset experiment</button>
            </div>
            {artifactRun?.requestKey === requestKey && computation && <div className="flex flex-wrap items-center justify-end gap-3">
              <p className="w-full text-xs leading-5 text-muted-foreground sm:text-right">Saving stores this query, ranking, source evidence, context budget and evidence choices only in this browser’s local workspace. Nothing is uploaded.</p>
              <button type="button" onClick={exportPython} disabled={!selected} className="rounded-full border border-border px-4 py-2 text-xs font-medium text-foreground hover:bg-accent disabled:cursor-not-allowed disabled:opacity-50">Export Python</button>
              <SaveGuestLabArtifactButton title="Retrieval and context engineering" buildEnvelope={() => createRunArtifactEnvelope({
                run_id: artifactRun.runId,
                module_id: "retrieval",
                execution_mode: "live-local",
                created_at: artifactRun.completedAt,
                engine_id: "JavaScriptEngine",
                provenance: artifactRun.provenance,
                config_field: "config",
                payload: {
                  config: artifactConfig,
                  result: runRetrievalArtifactExperiment(artifactConfig) as unknown as Record<string, unknown>,
                },
              })} />
              <span className="basis-full text-right text-[11px] text-muted-foreground">Run {artifactRun.runId} · local corpus fixture · no model or provider</span>
            </div>}
            {computeEstimate && <div className="mt-3"><ComputeEstimateNote estimate={computeEstimate} /></div>}
          </div>

          <aside className="border-t border-border bg-background/60 p-5 md:p-7 xl:border-l xl:border-t-0" aria-labelledby="lesson-title">
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">How to read this run</p>
            <h3 id="lesson-title" className="mt-2 text-lg font-semibold tracking-tight text-foreground">Retrieval ranks evidence; it does not write an answer.</h3>
            <p className="mt-3 text-sm leading-6 text-muted-foreground">Fixed character windows are re-indexed on each change. BM25 scores query-term overlap and length-normalized frequency. Results show the best-scoring chunk from each source section, so one source cannot fill the list with duplicate chunks.</p>
            <div className="mt-5 rounded-xl border border-border bg-card p-4">
              <p className="overflow-x-auto text-sm leading-7 text-foreground"><span role="math" aria-label="BM25 score" dangerouslySetInnerHTML={{ __html: equationHtml.bm25 }} /></p>
              <p className="mt-2 overflow-x-auto text-sm leading-7 text-foreground"><span role="math" aria-label="inverse document frequency" dangerouslySetInnerHTML={{ __html: equationHtml.idf }} /></p>
              <p className="mt-3 text-xs leading-5 text-muted-foreground">Here |d| and avgdl count normalized lexical tokens. N is the filtered chunk count; df is the number of candidate chunks containing the term.</p>
              <details className="mt-3 rounded-lg border border-border p-3">
                <summary className="cursor-pointer text-xs font-semibold text-foreground">Derivation (expandable): saturation, length normalization, and the IDF log-odds</summary>
                <p className="mt-2 text-xs leading-5 text-muted-foreground">
                  The tf factor tf(k₁+1)/(tf+K) is concave and bounded: the first occurrence of a term in a chunk carries most of the signal, and later repetitions saturate instead of dominating — k₁ sets where the half-saturation point sits (K grows with chunk length, see below). Length normalization interpolates with b: at b=0 every chunk is judged on raw tf, at b=1 the denominator scales fully by |d|/avgdl so long chunks must repeat a term just to stand still; the lesson default b=0.75 sits between. IDF here is the Robertson–Walker log-odds weight ln(1+(N−df+0.5)/(df+0.5)): a term in half the corpus carries its log-odds near zero because its presence barely discriminates, while a rare term&apos;s presence is strong evidence — the +0.5 terms are smoothing so df=0 or df=N never produce infinities. That is why the Stage 1 term chips differ so much: the same tf earns far more score for a rare term than for a common one.
                </p>
              </details>
            </div>
            <div className="mt-4 grid gap-2 text-xs leading-5 text-muted-foreground sm:grid-cols-2 xl:grid-cols-1 2xl:grid-cols-2">
              <p><strong className="text-foreground">Precision@k</strong> — relevant sources / k positions.</p>
              <p><strong className="text-foreground">Recall@k</strong> — labeled sources found / all labeled sources.</p>
              <p><strong className="text-foreground">MRR</strong> — reciprocal rank of the first relevant source.</p>
              <p><strong className="text-foreground">nDCG@k</strong> — top-weighted relevance / ideal ordering.</p>
            </div>
          </aside>
        </div>
      </section>

      <div className="mt-8 grid gap-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(350px,0.7fr)]">
        <section aria-labelledby="ranking-title" className="rounded-2xl border border-border bg-card p-5 md:p-7">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Stage 1 · BM25</p>
              <h2 id="ranking-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">Ranked source sections</h2>
            </div>
            <p className="text-xs text-muted-foreground">{search.candidates} candidate chunks · {search.results.length} matching sources</p>
          </div>
          {!computation ? (
            <p className="mt-6 rounded-xl border border-dashed border-border p-5 text-sm text-muted-foreground">{computeStatus}</p>
          ) : query.trim() === "" ? (
            <p className="mt-6 rounded-xl border border-dashed border-border p-5 text-sm text-muted-foreground">Enter a query to search the local corpus.</p>
          ) : search.results.length === 0 ? (
            <p className="mt-6 rounded-xl border border-dashed border-border p-5 text-sm text-muted-foreground">No candidate chunks contain a query term. Try a guided query or a different topic filter.</p>
          ) : (
            <ol className="mt-5 space-y-3">
              {search.results.map((result, position) => (
                <li key={result.chunk.id}>
                  <button type="button" onClick={() => setSelectedChunkId(result.chunk.id)} aria-pressed={selected?.chunk.id === result.chunk.id} className={`w-full rounded-xl border p-4 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${selected?.chunk.id === result.chunk.id ? "border-foreground/40 bg-accent/70" : "border-border bg-background hover:bg-accent/50"}`}>
                    <div className="flex items-start gap-3">
                      <span className="grid h-7 w-7 shrink-0 place-items-center rounded-full bg-foreground text-xs font-semibold text-background" aria-label={`Rank ${position + 1}`}>{position + 1}</span>
                      <span className="min-w-0 flex-1">
                        <span className="flex flex-wrap items-baseline justify-between gap-2">
                          <span className="font-medium text-foreground">{result.chunk.title}</span>
                          <span className="font-mono text-sm tabular-nums text-foreground">{formatNumber(result.score, 4)} <span className="text-[10px] text-muted-foreground">BM25</span></span>
                        </span>
                        <span className="mt-1 block text-xs text-muted-foreground">{result.chunk.topic} · characters {result.chunk.start}–{result.chunk.end} · {result.chunk.length} tokens in chunk</span>
                        <span className="mt-3 block text-sm leading-6 text-muted-foreground">{result.chunk.text}</span>
                        <span className="mt-3 flex flex-wrap gap-1.5">
                          {result.contributions.map((item: { term: string; score: number }) => (
                            <span key={item.term} className="rounded-md bg-secondary px-2 py-1 font-mono text-[11px] text-secondary-foreground">{item.term}: +{formatNumber(item.score, 4)}</span>
                          ))}
                        </span>
                      </span>
                    </div>
                  </button>
                </li>
              ))}
            </ol>
          )}
          <p className="mt-4 text-xs leading-5 text-muted-foreground">Scores are raw BM25 values, not probabilities. They are comparable only under the same query, candidate set, chunking and k₁/b settings.</p>
        </section>

        <div className="space-y-6">
          <section aria-labelledby="evaluation-title" className="rounded-2xl border border-border bg-card p-5 md:p-7">
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Stage 2 · labeled fixture</p>
            <h2 id="evaluation-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">Retrieval evaluation</h2>
            {evaluation && activeGuidedQuery ? (
              <>
                <p className="mt-3 text-sm leading-6 text-muted-foreground">Expected evidence for “{activeGuidedQuery.label}”: {activeGuidedQuery.expectedEvidence}. The same source-level labels are used when you change chunking, ranking parameters, k, or filters.</p>
                <div className="mt-4 grid grid-cols-2 gap-3">
                  <Metric label={`Precision@${topK}`} value={evaluation.precisionAtK} hint={`${evaluation.relevantRetrieved} relevant source(s) in ${topK} ranked positions.`} />
                  <Metric label={`Recall@${topK}`} value={evaluation.recallAtK} hint={`${evaluation.relevantRetrieved} of ${evaluation.relevantTotal} labeled sources found.`} />
                  <Metric label="MRR" value={evaluation.reciprocalRank} hint="Reciprocal rank of the first relevant source." />
                  <Metric label={`nDCG@${topK}`} value={evaluation.ndcgAtK} hint="Binary relevance with logarithmic rank discount." />
                </div>
              </>
            ) : (
              <p className="mt-3 rounded-xl border border-dashed border-border p-4 text-sm leading-6 text-muted-foreground">This custom query has no ground-truth labels. Retrieval still runs, but evaluation metrics are intentionally not reported.</p>
            )}
          </section>

          <section aria-labelledby="source-title" className="rounded-2xl border border-border bg-card p-5 md:p-7">
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Stage 3 · source inspection</p>
            <h2 id="source-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">Open the cited passage</h2>
            {selected && selectedSource ? (
              <div className="mt-4 rounded-xl border border-border bg-background p-4">
                <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground" role="group" aria-label="Excerpt highlighting">
                  <button type="button" aria-pressed={showTerms} onClick={() => setShowTerms((current) => !current)} className={`inline-flex items-center rounded px-1 ${showTerms ? "bg-amber-200/70 text-stone-900" : ""}`}>query terms</button>
                  <button type="button" aria-pressed={showChunk} onClick={() => setShowChunk((current) => !current)} className={`inline-flex items-center rounded px-1 ${showChunk ? "bg-sky-100 text-foreground dark:bg-sky-900/35" : ""}`}>chunk span</button>
                </div>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h3 className="font-medium text-foreground">{selectedSource.title}</h3>
                    <p className="mt-1 text-xs text-muted-foreground">{selectedSource.source} · content {selectedSource.contentVersion}</p>
                  </div>
                  <span className="rounded-md border border-border px-2 py-1 font-mono text-[10px] text-muted-foreground">[{selected.chunk.start}, {selected.chunk.end})</span>
                </div>
                <p className="mt-4 text-sm leading-7 text-foreground/85"><SourceExcerpt text={selectedSource.content} start={selected.chunk.start} end={selected.chunk.end} terms={selected.contributions.map((item: { term: string }) => item.term)} showTerms={showTerms} showChunk={showChunk} /></p>
                <p className="mt-3 text-xs leading-5 text-muted-foreground">Offsets use JavaScript string positions (UTF-16 code units) and point into this version of the original source text.</p>
              </div>
            ) : (
              <p className="mt-4 rounded-xl border border-dashed border-border p-4 text-sm text-muted-foreground">A source excerpt appears here after a result ranks above zero.</p>
            )}
          </section>
        </div>
      </div>

      <section aria-labelledby="context-engineering-title" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Stage 4 · deterministic context engineering</p>
            <h2 id="context-engineering-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">Assemble evidence within a budget</h2>
            <p className="mt-2 max-w-3xl text-sm leading-6 text-muted-foreground">Visible lexical query variants feed BM25; exact duplicate source spans are removed, relevant sentences are selected extractively, then evidence is packed. Counts use a declared UTF-8 byte demo tokenizer, not a language-model tokenizer. No answer is generated.</p>
          </div>
          <label htmlFor="context-budget" className="w-full max-w-xs text-sm font-medium text-foreground">Context budget <span className="font-mono">{contextBudget} byte-tokens</span>
            <input id="context-budget" type="range" min="128" max="4096" step="128" value={contextBudget} onChange={(event) => setContextBudget(Number(event.target.value))} className="mt-2 block w-full accent-foreground" />
          </label>
        </div>

        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-border bg-background p-4">
            <h3 className="font-medium text-foreground">Query decomposition and retrieval</h3>
            <ol className="mt-3 space-y-2 text-xs leading-5 text-muted-foreground">{multiQuery.variants.map((variant, i) => <li key={`${variant.query}-${i}`}><span className="font-mono text-foreground">Q{i + 1}</span> {variant.reason}: “{variant.query}”</li>)}</ol>
            <p className="mt-3 text-xs leading-5 text-muted-foreground">Reciprocal rank fusion combines lexical rankings: <span role="math" aria-label="reciprocal rank fusion" dangerouslySetInnerHTML={{ __html: equationHtml.rrf }} />. It is a rank score, not a relevance probability.</p>
          </div>
          <div className="rounded-xl border border-border bg-background p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div><h3 className="font-medium text-foreground">Curated source-backed graph</h3><p className="mt-1 text-xs text-muted-foreground">Human-authored teaching edges; every edge quote is checked against its cited source.</p></div>
              <label className="text-xs text-muted-foreground">Traversal depth <select aria-label="Graph traversal depth" value={graphDepth} onChange={(event) => setGraphDepth(Number(event.target.value))} className="ml-1 rounded border border-border bg-background px-2 py-1 text-foreground"><option value={1}>1</option><option value={2}>2</option><option value={3}>3</option></select></label>
            </div>
            {graph.edges.length ? <ul className="mt-3 space-y-2">{graph.edges.map((edge) => <li key={`${edge.id}-${edge.depth}`} className="text-xs leading-5 text-muted-foreground"><span className="font-medium text-foreground">{edge.subject} → {edge.object}</span> · {edge.predicate} · depth {edge.depth}<blockquote className="mt-1 border-l-2 border-border pl-2">“{edge.quote}” — {corpus.find((doc) => doc.id === edge.documentId)?.title} [{edge.start}, {edge.end})</blockquote></li>)}</ul> : <p className="mt-3 text-xs text-muted-foreground">No curated graph node matches this query; graph retrieval adds no evidence.</p>}
            <p className="mt-3 text-xs text-muted-foreground">Edges are curated statements, not automatically extracted facts. The graph is tiny, incomplete and cannot establish truth beyond its cited passage.</p>
          </div>
        </div>

        <div className="mt-5 rounded-xl border border-border bg-background p-4">
          <h3 className="font-medium text-foreground">Evidence selection</h3>
          <p className="mt-1 text-xs text-muted-foreground">Choose automatic, include first, or exclude for each candidate. Includes remain subject to the hard budget. Extractive compression keeps original sentence spans.</p>
          <ul className="mt-3 grid gap-2 md:grid-cols-2">{contextCandidates.map((candidate) => <li key={candidate.id} className="flex items-center gap-2 rounded-lg border border-border p-2 text-xs">
            <label className="sr-only" htmlFor={`candidate-${candidate.id}`}>Evidence selection for {candidate.chunk.title}</label>
            <select id={`candidate-${candidate.id}`} aria-label={`Evidence selection for ${candidate.chunk.title}`} value={manualChoices[candidate.id] ?? "auto"} onChange={(event) => setManualChoices((current) => { const next = { ...current }; if (event.target.value === "auto") delete next[candidate.id]; else next[candidate.id] = event.target.value as "include" | "exclude"; return next; })} className="rounded border border-border bg-background px-2 py-1 text-foreground"><option value="auto">Automatic</option><option value="include">Include first</option><option value="exclude">Exclude</option></select>
            <span className="min-w-0 flex-1"><span className="font-medium text-foreground">{candidate.chunk.title}</span><span className="ml-2 text-muted-foreground">{candidate.method} · {countByteTokens(candidate.chunk.text)} byte-tokens</span></span>
          </li>)}</ul>
        </div>

        <div className="mt-5 grid gap-4 lg:grid-cols-2">
          {[{ label: "Context A · fused rank order", context: contextA }, { label: "Context B · source order", context: contextB }].map(({ label, context }) => <div key={label} className="rounded-xl border border-border bg-background p-4">
            <div className="flex items-center justify-between gap-2"><h3 className="font-medium text-foreground">{label}</h3><span className="font-mono text-xs text-muted-foreground">{context.used}/{context.budget}</span></div>
            <p className="mt-1 text-xs text-muted-foreground">{context.selected.length} passages · {context.excluded.length} excluded · {context.truncated.length} truncated · {context.tokenizer}</p>
            <ol className="mt-3 space-y-3">{context.selected.map((item) => <li key={item.id} className="rounded-lg border border-border p-3"><div className="flex justify-between gap-2 text-xs"><span className="font-medium text-foreground">{item.candidate.chunk.title}{item.wasTruncated ? " · truncated to fit" : ""}</span><span className="font-mono text-muted-foreground">{item.tokens} bytes · source {item.evidenceSpans.map((span) => `[${span.start}, ${span.end})`).join(", ")}</span></div><p className="mt-2 text-xs leading-5 text-muted-foreground">{item.text}</p></li>)}</ol>
            <details className="mt-3"><summary className="cursor-pointer text-xs font-medium text-foreground">Excluded evidence ({context.excluded.length}) and truncations ({context.truncated.length})</summary><ul className="mt-2 space-y-2">{context.excluded.map((item) => <li key={item.id} className="text-xs leading-5 text-muted-foreground">{item.candidate.chunk.title}: {item.reason} · source [{item.candidate.chunk.start}, {item.candidate.chunk.end})</li>)}{context.truncated.map((item) => <li key={`truncated-${item.id}`} className="text-xs leading-5 text-muted-foreground">{item.candidate.chunk.title}: {item.reason} · kept source {item.evidenceSpans.map((span) => `[${span.start}, ${span.end})`).join(", ")}</li>)}</ul></details>
          </div>)}
        </div>
      </section>

      <section aria-labelledby="corpus-title" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Data lineage · fixed local fixture</p>
            <h2 id="corpus-title" className="mt-1 text-xl font-semibold tracking-tight text-foreground">Source corpus</h2>
          </div>
          <span className="text-xs text-muted-foreground">Original teaching text · {stats.sourceCharacters.toLocaleString()} source characters · no uploads</span>
        </div>
        <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {corpus.map((document) => {
            const documentChunks = index.filter((chunk) => chunk.documentId === document.id);
            return (
              <details key={document.id} className="group rounded-xl border border-border bg-background p-4">
                <summary className="cursor-pointer list-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
                  <span className="flex items-center justify-between gap-3">
                    <span className="font-medium text-foreground">{document.title}</span>
                    <span className="rounded-full border border-border px-2 py-1 text-[10px] text-muted-foreground">{document.topic}</span>
                  </span>
                  <span className="mt-2 block text-xs text-muted-foreground">{documentChunks.length} chunks · {document.content.length} characters</span>
                </summary>
                <p className="mt-4 border-t border-border pt-4 text-sm leading-6 text-muted-foreground">{document.content}</p>
              </details>
            );
          })}
        </div>
      </section>

      <section aria-labelledby="try-title" className="mt-8 grid gap-4 rounded-2xl border border-border bg-accent/40 p-5 md:grid-cols-[1fr_auto] md:items-center md:p-7">
        <div>
          <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Try it</p>
          <h2 id="try-title" className="mt-1 text-lg font-semibold text-foreground">Can overlap rescue a boundary phrase?</h2>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">Choose “Chunk overlap”, set overlap to zero, then increase it. Watch the indexed chunk count and source spans change; the query labels remain fixed while the actual ranking is recomputed.</p>
        </div>
        <button type="button" onClick={() => {
          setQueryId("overlap");
          setChunkSize(240);
          setOverlap(0);
          setTopic("all");
          setSelectedChunkId(null);
        }} className="min-h-11 rounded-full bg-foreground px-5 text-sm font-medium text-background transition-opacity hover:opacity-80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2">Load boundary preset</button>
      </section>

      <section aria-labelledby="your-docs-title" className="mt-8 rounded-2xl border border-border bg-card p-5 md:p-7">
        <p className="text-[11px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">Your own documents</p>
        <h2 id="your-docs-title" className="mt-1 text-lg font-semibold text-foreground">Try ingestion: chunk and search files you supply</h2>
        <p className="mt-2 max-w-2xl text-sm leading-6 text-muted-foreground">The corpus above is a fixed teaching fixture. On the ingestion page you can add your own .txt/.md files (read locally, never uploaded), watch them chunk and rank, and delete them with immediate index invalidation.</p>
        <p className="mt-3">
          <Link href="/labs/retrieval/ingestion" className="inline-block rounded-full bg-foreground px-5 py-2.5 text-sm font-medium text-background transition-opacity hover:opacity-80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">Open document ingestion →</Link>
        </p>
      </section>

      <RerankAnswerSection />

      <p className="mt-8 text-xs leading-5 text-muted-foreground">Content v1.1.0 · reviewed 13 Dec 2026 (VIS-01 pass: KaTeX BM25/IDF/RRF formulas, precision-band prediction, step strip, expandable BM25 derivation, excerpt highlighting toggles, Python recompute export) · live computation uses only the current browser page. Experiment version {RETRIEVAL_EXPERIMENT_VERSION} is recorded in saved runs.</p>
      <nav className="mt-5 border-t border-border pt-5" aria-label="Next concept">
        <h2 className="text-sm font-semibold text-foreground">Next concept</h2>
        <p className="mt-1 text-sm leading-6 text-muted-foreground">
          <Link href="/labs/retrieval/ingestion" className="font-medium text-foreground underline underline-offset-2">Next: ingest your own documents</Link>
          {" — "}the fixed fixture above becomes your own files: chunk, index, and search documents you supply, entirely in this browser.
        </p>
      </nav>
      <p className="mt-8 text-center text-xs leading-5 text-muted-foreground">Method: fixed character windows with exact source offsets · BM25 (Robertson–Walker form above) · deterministic lexical reranker + extractive cited answers (section above) · binary source-level relevance fixture · no neural embeddings/cross-encoder, generative answers, uploads, or provider calls in this lab.</p>
    </div>
  );
}
